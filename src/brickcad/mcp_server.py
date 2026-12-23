"""MCP server: the brickcad session as tools for a coding agent. Output stays small (a few KB)."""
from __future__ import annotations

import json
import math
import os
import sys
import threading
from pathlib import Path

import numpy as np
try:
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:                                   # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server

from .catalog import Catalog
from .session import Session, preview_seats, render

# (warnings on stderr have their own start: a Technic builder filtering out brickcad's progress lines,
# "brickcad: ...", nearly lost the one that a 12L axle never came in its colour - round 37)
WARN_ = "warning (brickcad): "

INSTRUCTIONS = """brickcad: a LEGO CAD for agents. Units are LDraw units (LDU): 1 stud = 20 LDU, a plate is 8
high, a brick 24; -Y is up.
Workflow: parts_search / part_info (connectors, orientation) -> add_part for the first part -> for every
other part seats(...) to see where it can join (preview=True draws them numbered; align=, to=, to_all=,
near= narrow it down) and attach(... same arguments, seat=k) to place it; read the verdict each edit
returns (joined parts, collisions). check() lists problems with hints; render_model(step=N) shows a step
like a building instruction. open_model + describe_model to work on an existing file. open_studio is the
person's interface to the model - on a desk, photo-real, its building replayed, its mechanisms moving - and it
follows the session live: open it whenever they ask to see the model or the interface, even before the first
part. They edit there by hand too (changes(since=rev) says what they changed; studio_selection() what they
picked). Rough placement: add_part at a guess, snap_part. The model lives in this session until it is saved:
save_model("name.mpd") puts it in the folder you work in (your project's, where the person looks for it) - save
it there as the build goes, after each stage. Printed details - a shop's name, a number, a sign - are stickers:
sticker_faces(id), then sticker(id, text=...). The manual's cover comes from the design properties
(title, logo, intended age, set number, photo, background, photo role, photo filter):
set_design_properties(...), then make_cover() or make_instructions() (the cover is its first page)."""
mcp = _Server("brickcad", instructions=INSTRUCTIONS)
_tool = mcp.tool


# one change to the model at a time: a tool call, or an edit the person makes in the studio - and the studio
# reads the model between them, never half-way through one
_EDIT = threading.RLock()


def _safe(fn):
    """Errors come back as JSON the agent can read, not as exceptions. (And a script run again gets the answers of
    the calls it makes as before from the run before: replay.py.)"""
    import functools
    import inspect as _inspect
    try:
        sig_ = _inspect.signature(fn)
    except (TypeError, ValueError):
        sig_ = None

    @functools.wraps(fn)
    def wrap(*a, **k):
        J_ = _replay.J
        if J_ is not None and J_.active():
            out = J_.call(fn.__name__, inner, a, k)
        else:
            out = inner(*a, **k)
        if isinstance(out, str) and out.startswith('{"never_made_in"'):
            _note_never(out, fn.__name__)
        if isinstance(out, str) and '"not_placed":' in out and not k.get("dry_run"):
            _note_not_placed(out, fn.__name__)
        if isinstance(out, str) and '"moved_from":' in out[:600] and not k.get("dry_run"):
            _note_moved(out, fn.__name__)
        if isinstance(out, str) and out.lstrip().startswith('{"error"') and '"refused:' in out[:240]:
            try:
                d_ = json.loads(out)
            except ValueError:
                d_ = {}
            if isinstance(d_, dict) and str(d_.get("error", "")).startswith("refused:"):
                from . import reproduce as _rep
                _rep.note_refusal(fn.__name__, {kk: d_[kk] for kk in
                                                ("error", "under_them", "a_plate_under", "stud_between_cells",
                                                 "a_hole_on_a_stud") if kk in d_})
        return out

    def inner(*a, **k):
        try:
            with _EDIT:
                if a and fn.__name__ not in _NOT_PLACING:
                    # (the arguments by name, those given in order too: place_many's items are given so - round 34)
                    try:
                        kk_ = dict(sig_.bind_partial(*a, **k).arguments)
                    except Exception:
                        kk_ = k
                else:
                    kk_ = k
                pre_ = _reserve_pre(fn.__name__, kk_)
                out = fn(*a, **k)
                if pre_ is not None and isinstance(out, str):
                    out = _reserve_post(out, pre_, fn.__name__)
        except (KeyError, ValueError, IndexError, TypeError, OSError) as e:
            msg = e.args[0] if isinstance(e, KeyError) and e.args else str(e)
            # (a model's bare name, looked up deep inside and not there - said whole: "block_ss.ldr" alone was
            # taken by the campus's mender for something else; round 36)
            s_ = _S.get("s")
            if isinstance(e, KeyError) and isinstance(msg, str) and msg.lower().endswith((".ldr", ".mpd")) and \
                    s_ is not None and msg not in getattr(s_, "models", {msg: 0}):
                ms_ = list(s_.models)
                msg = (f"no model {msg!r} in this file (its models: {', '.join(ms_[:12])}"
                       f"{', ...' if len(ms_) > 12 else ''})")
            # (the message alone where it was written for the reader: "KeyError: no submodel ..." was taken for a
            # crash by a designer; a TypeError is an argument of the wrong kind more often than not)
            out = json.dumps(dict(error=str(msg) if isinstance(e, (KeyError, ValueError, OSError)) else
                                  _wrong_name(fn.__name__, sig_, str(msg)) or
                                  f"an argument of the wrong kind? {type(e).__name__}: {msg}" if isinstance(e, TypeError)
                                  else f"{type(e).__name__}: {msg}"))
        if isinstance(out, str) and "no part" in out[:400] and out.lstrip().startswith('{"error"'):
            out = _inner_id_hint(out, k.get("model", ""))
        if isinstance(out, str) and '"not_placed":' in out:
            out = _not_placed_first(out)
        if isinstance(out, str) and '"in_the_scene"' in out:
            out = _scene_first(out)
        if isinstance(out, str) and '"moved_from":' in out:
            out = _moved_first(out)
        if isinstance(out, str) and '"never_made_in"' in out and not out.lstrip().startswith('{"never_made_in"'):
            out = _never_made_first(out)
        return out
    return wrap


def _wrong_name(fname: str, sig_, msg: str) -> str | None:
    """An argument by a name the tool does not take: the names it takes, and the nearest (connectors(part_id=...)
    gave a TypeError a train's designer had to read the source for; round 37)."""
    import difflib
    import re as _re_
    m_ = _re_.search(r"unexpected keyword argument '([^']+)'", msg)
    if not m_ or sig_ is None:
        return None
    bad = m_.group(1)
    names = [n for n, p_ in sig_.parameters.items() if p_.kind not in (p_.VAR_POSITIONAL, p_.VAR_KEYWORD)]
    near = difflib.get_close_matches(bad, names, n=1, cutoff=0.5)
    if not near and names and (bad.endswith("_id") or bad in ("part", "pid")):
        near = [names[0]]                    # (an id by another name: the tool's first argument)
    return (f"{fname}() takes no argument {bad!r}" + (f" - did you mean {near[0]}=?" if near else "") +
            f" It takes: {', '.join(names)}")


_NOT_PLACING = {"undo", "redo", "open_model", "new_model", "reserve"}
# calls whose new ids are no parts set down: an actuator taken apart, a submodel made of parts that stood there, a
# sticker on a face - or that say where they reach themselves (bring_in: `reaches_past_its_base`)
_NOT_BOUNDED = {"bring_in", "drive", "turn_joint", "settle", "show_pose", "keep_pose", "make_submodel",
                "flatten_submodel", "sticker", "square_up", "recolour", "plan_steps", "set_step"}


def _reserve_pre(fname: str, k: dict | None = None):
    """Before a call: the ids of the model it works on (`model=`, else the main one) - to tell the parts the call
    puts in: where they reach into an area the main model keeps (reserve), past the plot or the base, into a
    storey's way up (bounds.py). None for calls that put nothing in (the session is not made here: a call that
    needs none makes none)."""
    if fname in _NOT_PLACING:
        return None
    s = _S.get("s")
    if s is None:
        return None
    try:
        mdl = s.models.get(s.main)
        if mdl is None:
            return None
        s._poses(mdl)
        target = s.main
        m_ = (k or {}).get("model")
        if m_:
            try:
                target = s._model_name(m_)
            except Exception:
                target = s.main
        tm = s.models.get(target)
        if tm is None:
            return None
        return s, s.main, s.rev, {r.id for r in tm.refs}, target, fname not in _NOT_BOUNDED, dict(k or {})
    except Exception:
        return None


def _dry_past_the_plot(s, fname: str, kw: dict, d: dict) -> dict | None:
    """A dry run in the main model of a builder's plot (reserve(mine=True)): the cells it would take that lie
    past the plot - by the cells the reply names (`occupies`, a figure's `feet_on`) or place_many's items. A
    stand-in block's dry run outside its plot said nothing, where placing it said `past_the_plot` (round 34)."""
    from .bounds import plot_extent
    ext = plot_extent(s)
    if ext is None:
        return None
    m_ = kw.get("model")
    if m_ and s._model_name(m_) != s.main:
        return None
    spans = []
    # (the cells it would cover - an overhang, a crown - where the reply has them: the cells it stands on are
    # less than it takes; a dry run that put the parts in and took them out again was checked as placed)
    tk_ = d.get("takes") if isinstance(d.get("takes"), dict) and "ids" not in d else None
    for key, v in (("takes", (tk_ or {}).get("cells")), ("covers", d.get("covers")), ("occupies", d.get("occupies")),
                   ("feet_on", d.get("feet_on"))):
        if isinstance(v, list) and len(v) == 2 and all(isinstance(c, list) and len(c) == 2 for c in v):
            spans.append(v)
            break
    if fname == "place_many":
        for it in kw.get("items") or []:
            if isinstance(it, dict) and isinstance(it.get("cell"), list) and len(it["cell"]) == 2:
                t_ = it.get("to") if isinstance(it.get("to"), list) and len(it["to"]) == 2 else it["cell"]
                spans.append([it["cell"], t_])
    rows = []
    for a, b in spans:
        try:
            i0, i1 = sorted((int(a[0]), int(b[0])))
            k0, k1 = sorted((int(a[1]), int(b[1])))
        except (TypeError, ValueError):
            continue
        far = {"-x": ext[0] - 20.0 * i0, "+x": 20.0 * (i1 + 1) - ext[1], "-z": ext[2] - 20.0 * k0,
               "+z": 20.0 * (k1 + 1) - ext[3]}
        far = {sd: round(v / 20.0, 2) for sd, v in far.items() if v > 0.5}
        if far:
            rows.append(dict(cells=[[i0, k0], [i1, k1]], past_studs=far))
    if not rows:
        return None
    w_, h_ = round((ext[1] - ext[0]) / 20.0), round((ext[3] - ext[2]) / 20.0)
    return dict(n=len(rows), cells=rows[:8], what=f"placed, {len(rows)} would reach past the plot ({w_} x {h_} studs) "
                                                  f"- by the cells they would take",
                how="other cells - the plot is reserve(mine=True)'s")


def _dry_into_reserved(s, fname: str, kw: dict, d: dict) -> dict | None:
    """A dry run in the main model: the areas it keeps (reserve) that the room the reply names would reach into -
    the cells it covers and the levels from its foot to its top (`takes`; place_on_grid's `covers`, from its level
    to its `top_level`). A builder wanted the plan's rules checked before placing (round 34)."""
    mdl = s.models.get(s.main)
    areas = getattr(mdl, "reserved", {}) or {}
    if not areas or "ids" in d:
        return None
    m_ = kw.get("model")
    if m_ and s._model_name(m_) != s.main:
        return None
    tk_ = d.get("takes") if isinstance(d.get("takes"), dict) else None
    try:
        if tk_ and tk_.get("cells") and tk_.get("levels"):
            (i0, k0), (i1, k1) = tk_["cells"]
            l0, l1 = (float(v) for v in tk_["levels"])
        elif isinstance(d.get("covers"), list) and d.get("top_level") is not None and kw.get("level") is not None:
            (i0, k0), (i1, k1) = d["covers"]
            l0, l1 = float(kw["level"]), float(d["top_level"])
        else:
            return None
    except (TypeError, ValueError):
        return None
    from .session import _area_reply, STUDS_UNDER
    whys = getattr(mdl, "reserved_why", None) or {}
    hit = {}
    for nm, row in areas.items():
        a0, b0, a1, b1 = row[:4]
        if i1 < a0 or i0 > a1 or k1 < b0 or k0 > b1:
            continue
        if len(row) >= 6:
            L0, L1 = min(row[4], row[5]), max(row[4], row[5])
            # (its top a stud's height into the band at most: the studs of a course whose top is the band's foot)
            if not (l1 > L0 + (STUDS_UNDER + 0.5) / 8.0 and l0 < L1 - 0.5 / 8.0):
                continue
        hit[nm] = _area_reply(row, whys.get(nm))
    if not hit:
        return None
    return dict(areas=hit, what="placed, it would reach into an area kept (reserve) - by the cells and levels it "
                                "would take: other cells or levels, or reserve(name=..., free=True) when it is kept "
                                "no longer")


def _reserve_post(out: str, pre_, fname: str) -> str:
    """After a call that put new parts in: what they do beyond their own place, said as the reply's first keys - a
    designer's script prints a few keys of each reply.
    `past_the_plot` / `past_the_base` and `in_a_storeys_way_up` (bounds.py): what reaches out of the plot kept
    (reserve(mine=True)) or past the base, and what a storey lifting off runs into (round 34).
    `into_reserved`: new parts of the main model that reach into an area it keeps for a block brought in later -
    a site planner checked its plots with list_parts(box=) after each stage, and missed most a way to be told at
    once (round 33's city centre). A block brought in (bring_in) that lies within one area is what the area is
    kept for: `fills_reserved` - and the rules of the plan it breaks (areas kept between levels) are said beside
    it, by its single parts (`parts_in_it`): the merge checks the rules again (round 35)."""
    s0, mname, rev0, ids0, target, bounded = pre_[:6]
    kw_ = pre_[6] if len(pre_) > 6 else {}
    try:
        s = _S.get("s")
        if kw_.get("dry_run") and s is s0 and bounded and out.lstrip().startswith("{") \
                and not out.lstrip().startswith('{"error"'):
            d0 = json.loads(out)
            if isinstance(d0, dict):
                add_ = {}
                if "past_the_plot" not in d0:
                    dp_ = _dry_past_the_plot(s, fname, kw_, d0)
                    if dp_:
                        add_["past_the_plot"] = dp_
                if "into_reserved" not in d0:
                    dr_ = _dry_into_reserved(s, fname, kw_, d0)
                    if dr_:
                        add_["into_reserved"] = dr_
                if add_:
                    return _j({**add_, **d0})
            return out
        if s is not s0 or s.main != mname or s.rev == rev0 or target not in s.models:
            return out
        new_t = [r.id for r in s.models[target].refs if r.id not in ids0]
        if not new_t:
            return out
        if bounded and out.lstrip().startswith("{") and not out.lstrip().startswith('{"error"'):
            try:
                from . import bounds as _bounds
                d0 = json.loads(out)
                if isinstance(d0, dict) and not d0.get("error"):
                    add_ = _bounds.say(s, target, new_t, d0, scene_said="reaches_past_the_base" in d0)
                    if add_:
                        out = _j({**add_, **d0})
            except Exception:
                pass
        if not getattr(s.models[mname], "reserved", None):
            return out
        if target != mname:
            # (parts put in a storey, where they stand in the model: an inn's builder kept the pavement bare up to
            # the canopies, and a tree's crown in a storey reached over it unsaid - round 34)
            from .bounds import in_main as _in_main
            new = sorted(_in_main(s, target, new_t))
        else:
            new = new_t
        hits = s.into_reserved(new, mname)
        if not hits:
            return out
        d = json.loads(out)
        if not isinstance(d, dict):
            return out
        kept = getattr(s.models[mname], "reserved", {})
        whys = getattr(s.models[mname], "reserved_why", None) or {}
        fills = None
        if fname == "bring_in":
            # (the plot it fills: the one area kept for a block - no levels - that it lies within; the areas kept
            # between levels, the plan's rules, are said beside it)
            plots_ = [nm for nm in hits if len(kept[nm]) < 6]
            whole = [nm for nm in plots_ if hits[nm]["within"]]
            if len(whole) == 1 and len(plots_) == 1:
                fills = whole[0]
        from .session import _area_reply
        if fills:
            d["fills_reserved"] = dict(area=fills, **_area_reply(kept[fills]))
            if len(hits) == 1:
                return _j(d)

        def area_(nm, row):
            a = dict(parts=row["parts"][:12], **({"more": len(row["parts"]) - 12} if len(row["parts"]) > 12 else {}),
                     **_area_reply(kept[nm], whys.get(nm)))
            if row.get("single") and row["single"] != row["parts"]:
                # (a block or a storey: which of its parts)
                a["parts_in_it"] = row["single"][:12]
                if len(row["single"]) > 12:
                    a["more_parts_in_it"] = len(row["single"]) - 12
            return a
        areas = {nm: area_(nm, row) for nm, row in hits.items() if nm != fills}
        return _j({"into_reserved": dict(areas=areas, what="new parts reach into an area kept (reserve) - for a block "
                                                             "to be brought in later, or kept clear between the levels "
                                                             "it names (`why`: the rule in the plan's words): undo() "
                                                             "and put them elsewhere - or reserve(name=..., free=True) "
                                                             "when it is kept no longer"),
                   **d})
    except Exception:
        return out


def _scene_first(out: str) -> str:
    """Parts put in a submodel that collide where it stands in the scene: said as the reply's first key
    (`collides_in_the_scene`), wherever the reply had it - under `verdict` too. A designer's script prints a few
    keys of a reply; the submodel's own check finds nothing wrong."""
    try:
        d = json.loads(out)
        if not isinstance(d, dict):
            return out
        sc = d.get("in_the_scene") or (d.get("verdict") or {}).get("in_the_scene") or {}
        if not sc.get("collisions"):
            return out
        return _j({"collides_in_the_scene": dict(says=sc.get("says"), first=sc["collisions"][:3]), **d})
    except Exception:
        return out


_NEVER: dict = {}                 # (part, colour) -> how many replies said it, in this process


def _note_never(out: str, tool: str = ""):
    """A reply that said a part went in in a colour no set had it in: said on stderr at once, the first time
    each part and colour come, and again when the process ends (a script that prints a few keys of each reply
    still shows it - four of a city centre's builders and a town square's designer met such colours only in
    bom() at the end, their scripts having printed `ids` and `collisions`, round 33; a fire station's and a
    seaside bookshop's designers then met them only in the summary at the end, after the build - round 34)."""
    try:
        nm = json.loads(out).get("never_made_in") or {}
        rows = nm.get("parts", []) if isinstance(nm, dict) else []
    except Exception:
        return
    if rows and not _NEVER:
        import atexit
        atexit.register(_never_at_exit)
    new_ = []
    for r in rows:
        key = (str(r.get("part")), str(r.get("colour"))) if isinstance(r, dict) else (str(r), "?")
        if key not in _NEVER:
            new_.append((key, (r.get("comes_in") or [])[:4] if isinstance(r, dict) else []))
        _NEVER[key] = _NEVER.get(key, 0) + 1
    if new_:
        import sys as _sys
        print(WARN_ + (f"{tool}: " if tool else "") + "; ".join(
            f"{p_} in {c_} - no set had it so" + (f" (it came in {', '.join(map(str, ci_))} ...)" if ci_ else "")
            for (p_, c_), ci_ in new_) + " - recolour(ids, color) changes it where it stands", file=_sys.stderr)


_MOVED: list = []                 # (tool, the cell asked, how): parts and figures stood on other cells than asked


def _moved_first(out: str) -> str:
    """A part or figure stood on other cells than those asked (near=): `moved_from` and `moved` as the reply's
    first keys - a bus depot's designer logged a queue's figures' replies cut at 450 characters and did not see
    that one had stood a cell on, and those after it with it (round 35)."""
    try:
        d = json.loads(out)
        if not isinstance(d, dict) or "moved_from" not in d:
            return out
        # (a tree says why in `why_moved`, and how far in `moved_by_studs`: up front with it)
        first_ = {k_: d.pop(k_) for k_ in ("moved_from", "moved", "why_moved", "moved_by_studs") if k_ in d}
        return _j({**first_, **d})
    except Exception:
        return out


def _note_moved(out: str, tool: str = ""):
    """... and said on stderr at once, and again when the process ends."""
    try:
        d = json.loads(out)
        # (a tree's reply says why as `why_moved`: the note at the end said "tree at [12, 12]: None" - round 35)
        mf, mv = d.get("moved_from"), d.get("moved") or d.get("why_moved")
    except Exception:
        return
    if mf is None:
        return
    if not _MOVED:
        import atexit
        atexit.register(_moved_at_exit)
    _MOVED.append((tool, mf, str(mv)[:160]))
    print(f"{WARN_}{tool}: not on the cell asked, {mf} - {str(mv)[:200]} (`moved_from`, `moved`; near=0 keeps "
          f"it there or refuses)", file=sys.stderr)


def _moved_at_exit():
    if not _MOVED:
        return
    print(f"{WARN_}{len(_MOVED)} call{'s' if len(_MOVED) != 1 else ''} stood a part or figure elsewhere than the "
          f"cell asked: " + "; ".join(f"{t_} at {mf_}: {mv_}" for t_, mf_, mv_ in _MOVED[:5])
          + (f"; and {len(_MOVED) - 5} more" if len(_MOVED) > 5 else "") + " (`moved_from` in those replies)",
          file=sys.stderr)


_NOT_PLACED: list = []            # (tool, how many items, the first error): calls that placed only some of their items


def _not_placed_first(out: str) -> str:
    """Items a call could not place, the others placed all the same: `not_placed` and `errors` as the reply's first
    keys."""
    try:
        d = json.loads(out)
        if not isinstance(d, dict) or not d.get("not_placed"):
            return out
        return _j({"not_placed": d.pop("not_placed"), "errors": d.pop("errors", None), **d})
    except Exception:
        return out


def _note_not_placed(out: str, tool: str = ""):
    """Items a call could not place, the others placed all the same: said on stderr at once, and again when the
    process ends - an inn's builder asked for a 2 x 4 tile over 2 x 2 cells in a place_many of a bedroom: the bed
    went without its blanket, the error in the reply's `errors`, unread until the log was searched (round 34)."""
    try:
        d = json.loads(out)
        n = int(d.get("not_placed") or 0)
        errs = d.get("errors") or []
    except Exception:
        return
    if n <= 0:
        return
    if not _NOT_PLACED:
        import atexit
        atexit.register(_not_placed_at_exit)
    e0 = errs[0] if errs else {}
    said = (f"item {e0.get('item')}: {str(e0.get('error'))[:200]}" if isinstance(e0, dict) else str(e0)[:200])
    _NOT_PLACED.append((tool, n, said))
    print(f"{WARN_}{tool}: {n} item{'s' if n != 1 else ''} not placed - the others were: {said}"
          + (f" (and {n - 1} more: the reply's `errors`)" if n > 1 else ""), file=sys.stderr)


def _not_placed_at_exit():
    if not _NOT_PLACED:
        return
    n_ = sum(x[1] for x in _NOT_PLACED)
    print(f"{WARN_}{len(_NOT_PLACED)} call{'s' if len(_NOT_PLACED) != 1 else ''} placed only some of their items - "
          f"{n_} not placed in all: " + "; ".join(f"{t_}: {said_}" for t_, _n, said_ in _NOT_PLACED[:5])
          + (f"; and {len(_NOT_PLACED) - 5} more calls" if len(_NOT_PLACED) > 5 else "")
          + " (`not_placed` and `errors` in those replies)", file=sys.stderr)


def _never_at_exit():
    if not _NEVER:
        return
    import sys as _sys
    keys = sorted(_NEVER, key=lambda k_: -_NEVER[k_])
    said = ", ".join(f"{p_} in {c_}" + (f" ({_NEVER[(p_, c_)]} calls)" if _NEVER[(p_, c_)] > 1 else "") for p_, c_ in keys[:8])
    print(f"{WARN_}parts went in in colours no set had them in - they cannot be bought so: {said}"
          f"{f' and {len(keys) - 8} more' if len(keys) > 8 else ''} (`never_made_in` in those replies: colours(part=...) "
          f"lists what each came in, recolour(ids, color) changes them; bom() lists any still in the model)",
          file=_sys.stderr)


def _never_made_first(out: str) -> str:
    """A part placed (or about to be) in a colour no set had it in: said as the reply's first key, wherever the
    reply had it - under `verdict`, whose `ok` stays true, a garage's designer met six such colours only in bom()
    at the end (round 30), as designers before had in scatter's and minifig's replies."""
    try:
        d = json.loads(out)
        if not isinstance(d, dict):
            return out
        nm = d.get("never_made_in") or (d.get("verdict") or {}).get("never_made_in") \
            or (d.get("would") or {}).get("never_made_in")
        if not nm:
            return out
        d.pop("never_made_in", None)
        return _j({"never_made_in": nm, **d})
    except Exception:
        return out


def _inner_id_hint(out: str, model: str) -> str:
    """An error that names no part 'p222' where p222 is a part of a placed submodel: the dotted id it goes
    by in the model ("p260.p222") added to it - a designer drove a tram's pantograph by its id in tram.ldr."""
    import re as _re
    try:
        d = json.loads(out)
        err = str(d.get("error", ""))
        m_ = _re.search(r"no part \\?['\"]([A-Za-z0-9_]+)\\?['\"]", err)
        if not m_ or " goes by " in err:
            return out
        gone_ = _sess()._now_in_pieces(m_.group(1))
        if gone_:
            # (an id gone with what took it out - an actuator an applied drive took apart, a brick cladding() took
            # out: where it went, from whichever tool asks. A mobile crane's designer drove its actuator by its
            # old id and read "no part 'p208'" from drive(), travel() and physics(drive=); round 33)
            d["error"] = gone_
            return json.dumps(d)
        hint = _sess()._inner_hint(m_.group(1), model or None)
        if not hint:
            return out
        d["error"] = err.rstrip(".") + hint
        return json.dumps(d)
    except Exception:
        return out


def _tool_safe(*a, **k):
    deco = _tool(*a, **k)
    return lambda fn: deco(_safe(fn))


mcp.tool = _tool_safe
_S: dict = {}
_BATCH: list | None = None        # ids placed by place_many's calls, which skip each part's verdict
from . import replay as _replay   # noqa: E402
_replay.attach(sys.modules[__name__])


def _health(s) -> dict:
    """The model's physical state in one line: what check() would object to (parts forced in by add_part,
    move_part or a hand-edited file show up here)."""
    try:
        ck = s.check()
    except Exception as e:
        return dict(error=str(e))
    out = dict(ok=ck["ok"], parts=ck["parts"], pieces=ck["pieces"], collisions=ck["n_collisions"])
    if ck.get("stops_in_holes"):
        out["stops_in_holes"] = len(ck["stops_in_holes"])
    bad = [a for a in ck.get("approximate_joints", []) if a.get("holds") is False]
    if bad:
        out["joints_that_do_not_hold"] = len(bad)
    if ck.get("isolated"):
        out["isolated"] = ck["isolated"][:10]
    if ck.get("compared_with"):
        # (what is new since the file the model is compared with; nothing listed: all of it was there already)
        out["new"] = {k: v for k, v in ck["new"].items() if v}
        out["compared_with"] = ck["compared_with"]
    if not ck["ok"]:
        out["see"] = "check() for the list and hints"
    return out


def _sess() -> Session:
    J_ = _replay.J
    if J_ is not None and J_.on and J_.depth == 0 and threading.current_thread() is threading.main_thread():
        # (a script that reaches into the session itself: brought to where its calls have taken it, and from here
        # on nothing is answered from the run before)
        J_.bring_up()
        J_.on = False
    if "s" not in _S:
        _S["s"] = Session.new("model")
    return _S["s"]


def _out_dir() -> Path:
    d = Path(os.environ.get("BRICKCAD_OUT", "brickcad_out"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _here() -> Path:
    """The folder the agent works in: where its client started this server (Claude Code: the project's folder) -
    where a model saved by name goes. (A client that starts it at / or in a folder it cannot write: the output
    folder, or the home folder.)"""
    d = Path.cwd()
    if d != Path(d.anchor) and os.access(d, os.W_OK):
        return d
    try:
        return _out_dir().resolve()
    except OSError:
        return Path.home()


def _msg(e) -> str:
    """An exception's message as written: a KeyError's str() is its repr - in quotes, and with \\' inside where
    the message quotes an id ("no part with the id \\'p3\\' in t.ldr"; round 33)."""
    m_ = e.args[0] if isinstance(e, KeyError) and e.args else e
    return str(m_).strip("'\"")


def _j(x) -> str:
    return json.dumps(x, separators=(",", ":"), default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def _rot(m):
    return [[round(float(v), 4) for v in row] for row in m[:3, :3]]


def _conn_order(c):
    """List connectors in reading order: by kind, then along x, z, y (holes of a beam in a row);
    LDCad's special groups (crane-arm pegs ...) last."""
    special = "(" in c["what"]
    return (special, c["what"], round(c["at"][0], 1), round(c["at"][2], 1), round(c["at"][1], 1))


_ACT_WORD = {"input": " - THE INPUT of the actuator: an axle in here turns its screw",
             "body": " - the actuator's body: what is in here carries it and lets it swing, it drives nothing",
             "piston": " - the piston's end: joined to what the actuator pushes",
             "inside": " - inside the actuator (its own pieces meet here): nothing else goes in"}


def _act_word(role, what) -> str:
    """What a connector of a one-part actuator is to it - a cross hole grips, a round one is a pivot."""
    if role in ("body", "piston") and what == "axle hole":
        return (" - the actuator's body" if role == "body" else " - the piston's end") + \
            (": a cross hole - the axle in it is fixed to the " + ("body" if role == "body" else "piston") +
             " (in round holes of the frame that axle is a pivot; locked in cross holes it holds the " +
             ("actuator stiff" if role == "body" else "piston's end stiff to what it pushes") + ")")
    if role in ("body", "piston") and what == "pin hole":
        return (" - the actuator's body" if role == "body" else " - the piston's end") + \
            ": a round hole - a pin or an axle in it is a pivot"
    return _ACT_WORD.get(role, "")


def _act_roles(s, name):
    """For an actuator that is one part in the file: ({connector label: what it is to the actuator}, a summary) -
    else ({}, None)."""
    try:
        from . import motion
        r = motion.actuator_roles(s, name)
    except Exception:
        r = None
    if not r:
        return {}, None
    by = {c_: role for role in ("input", "body", "piston", "inside") for c_ in r[role]}
    summ = dict(what="a linear actuator that is one part in the file: turning its input screws the piston out, and "
                     "nothing pushes it back",
                input=r["input"], body=r["body"], piston_end=r["piston"], ldu_per_turn=r["ldu_per_turn"],
                stroke_ldu=r["stroke_ldu"], out_as_drawn_ldu=r["out_now_ldu"],
                how=f"put an axle into {' or '.join(r['input']) or 'its input'} and turn that (a crank, a gear on it): "
                    f"{r['ldu_per_turn']:g} LDU of piston a turn, {r['stroke_ldu'] / max(r['ldu_per_turn'], 1e-9):.0f} turns for "
                    f"the whole stroke. The body's holes ({', '.join(r['body'])}) are what it is mounted by, and drive "
                    f"nothing: its round hole is a pivot; its cross hole grips the axle in it - that axle turning in "
                    f"round holes of the frame lets the actuator swing (as a boom's actuator must), locked in cross "
                    f"holes it holds the actuator stiff. The same at the piston's end ({', '.join(r['piston'])})")
    return by, summ


def _few_first(cs):
    """A key that lists the kinds a part has few of first (its holes, its hinge) and the ones it has by the dozen
    last (a plate's studs and the hollows in them): what a long list is cut off at is then the grid, not the
    holes."""
    import collections as _c
    n_of = _c.Counter(c["what"] for c in cs)
    return lambda c: (n_of[c["what"]] > 12, n_of[c["what"]] if n_of[c["what"]] > 12 else 0) + _conn_order(c)


def _not_centred(s, part, ss, onto, model=None):
    """A part asked onto one other part with the same footprint (a 4 x 4 dome on a 4 x 4 round brick): the seat
    one expects sits centre on centre. Where none of the seats does, say so and by how much the nearest is
    off - the studs and stud holes of the two do not line up that way, and nothing in a list of off-centre
    seats says it (a designer read the dome's connectors to find out). None where a seat is centred, or the
    footprints differ."""
    mname = s.model(model).name if model else s.main
    insts, owners, lo, hi = s._boxes(mname)
    if onto not in owners:
        return None
    k = owners.index(onto)
    hull = s._hull(s._part_name(part))
    if not len(hull) or not np.isfinite(lo[k]).all():
        return None
    tc, ts = (lo[k] + hi[k]) / 2, hi[k] - lo[k]
    best = None
    for n, st in enumerate(ss):
        w = hull @ st.m[:3, :3].T + st.m[:3, 3]
        a, b = w.min(0), w.max(0)
        # (across the way it is put on: the two box directions in which the part and the target overlap most)
        d = (a + b) / 2 - tc
        up = int(np.argmin(np.minimum(b, hi[k]) - np.maximum(a, lo[k])))
        ax = [i for i in range(3) if i != up]
        if any(abs(float((b - a)[i] - ts[i])) > 2.0 for i in ax):
            return None                                  # (not the same footprint: no centre to expect)
        off = [round(float(d[i]), 1) for i in ax]
        if max(abs(x) for x in off) <= 1.0:
            return None
        if best is None or max(abs(x) for x in off) < max(abs(x) for x in best[1]):
            best = (n, off, ["xyz"[i] for i in ax])
    if best is None:
        return None
    return dict(nearest=best[0], off_ldu=dict(zip(best[2], best[1])),
                what=(f"{part} has the footprint of {onto}, but no seat puts it centre on centre: the nearest "
                      f"(seat {best[0]}) is off by {max(abs(x) for x in best[1]):g} LDU. Their studs and stud holes "
                      f"do not line up that way (connectors(part, detail=True) lists where each has them): a plate "
                      f"between the two whose studs fit both, or another part, is the way"))


def _seat_row(k, st, part=None):
    kinds = {}
    for j in st.joints:
        kinds[j["kind"]] = kinds.get(j["kind"], 0) + 1
    row = dict(seat=k, joints=len(st.joints), kinds=kinds, to=sorted({j["to"] for j in st.joints}),
               at=[round(float(v), 2) for v in st.m[:3, 3]], rot=_rot(st.m),
               pairs=[f"{j['from'] + ':' if j.get('from') else ''}c{j['conn']}->{j['to']}:c{j['to_conn']}"
                      for j in st.joints][:8])
    r2 = lambda v: round(float(v), 2)
    if getattr(st, "axis", None) is not None:
        row["axis"] = [round(float(v), 3) for v in st.axis]
    if getattr(st, "free_slide", False):
        row["offset"] = r2(getattr(st, "offset0", 0.0))
        fr = getattr(st, "free_slides", None)
        row["slide"] = [[r2(a), r2(b)] for a, b in fr] if fr else [[r2(st.slide[0]), r2(st.slide[1])]]
    elif len({o for o, _, _ in st.members}) > 1:
        # discrete positions along `axis`: the part's connector centre relative to the target connector's
        row["offsets"] = sorted({r2(o) for o, _, _ in st.members})[:12]
    if getattr(st, "ends", None):
        row["ends"] = st.ends          # world position of each end of the joined shaft (pin end, axle end ...)
    if getattr(st, "ball", None) is not None:
        row["angles"] = "any orientation (ball joint)"
    elif getattr(st, "free_spin", False):
        fs = getattr(st, "free_spins", None)
        row["angles"] = "any" if not fs or fs == [(0.0, 360.0)] else [[r2(a), r2(b)] for a, b in fs]
        if row["angles"] != "any":
            row["angle"] = r2(getattr(st, "angle0", 0.0) or 0.0)      # where in `angles` the pose shown stands
            fo = _folds(part, st)
            if fo:
                row["folds"] = fo
    elif len(st.spins) > 1:
        row["angles"] = st.spins[:12]
    if part is not None and "angles" in row and row["angles"] != "any orientation (ball joint)":
        pts = _angle_points(part, st, row["angles"])
        if pts:
            row["angle_points"] = pts
    if part is not None:
        # which way it would point, before it is attached: the box it would take in the model, and where its own
        # top (its studs' side, LDraw's -y) would face - a claw on an eave's clip hung below the eave, a dish sat
        # bowl up, a bracket's upright went down into a table, each found out only after attaching
        try:
            s_ = _sess()
            nm_ = s_._part_name(str(part))
            fl_ = s_.doc().scope.flat(nm_) if s_.doc().scope.file(nm_) is not None else s_.lib.flat(nm_)
            lo_, hi_ = fl_.bbox()
            C_ = np.array([[x, y, z] for x in (lo_[0], hi_[0]) for y in (lo_[1], hi_[1]) for z in (lo_[2], hi_[2])], float)
            W_ = C_ @ st.m[:3, :3].T + st.m[:3, 3]
            row["box"] = [[round(float(v), 1) + 0.0 for v in W_.min(0)], [round(float(v), 1) + 0.0 for v in W_.max(0)]]
            u_ = st.m[:3, :3] @ np.array([0.0, -1.0, 0.0])
            i_ = int(np.argmax(np.abs(u_)))
            row["its_top_faces"] = ("up" if u_[1] < 0 else "down") if i_ == 1 and abs(u_[1]) > 0.98 else \
                (("+" if u_[i_] > 0 else "-") + "xyz"[i_] if abs(u_[i_]) > 0.98 else [round(float(v), 2) for v in u_])
        except Exception:
            pass
    return row


def _fold_ways(st):
    """A hinge seat's free turn from the pose shown (angle0), each way: [(degrees, sign, end angle), ...], the
    roomier way first (sign +1: the way its angle grows). None where it turns freely or is not a hinge."""
    fs = [(float(a), float(b)) for a, b in (getattr(st, "free_spins", None) or [])]
    if not getattr(st, "free_spin", False) or not fs or fs == [(0.0, 360.0)]:
        return None
    a0 = float(getattr(st, "angle0", 0.0) or 0.0)
    for a, b in fs:
        L = ((b - a) % 360) or 360.0
        p_ = (a0 - a) % 360
        if p_ <= L + 0.05:
            ways = [(round(L - p_, 2), 1, round(b % 360, 2)), (round(p_, 2), -1, round(a % 360, 2))]
            return sorted(ways, key=lambda w: -w[0])
    return None


def _folds(part, st):
    """How far a hinge seat turns from the pose shown, each way, and which way the part's far end goes then -
    the free range in `angles` alone does not say which way a lid lifts or a ladder rises."""
    ways = _fold_ways(st)
    if not ways:
        return None
    w_dir = None
    try:
        s_ = _sess()
        nm_ = s_._part_name(str(part))
        fl_ = s_.doc().scope.flat(nm_) if s_.doc().scope.file(nm_) is not None else s_.lib.flat(nm_)
        lo_, hi_ = fl_.bbox()
        c_ = (np.asarray(lo_, float) + np.asarray(hi_, float)) / 2.0
        k_, P_ = np.asarray(st.axis, float), np.asarray(st.point, float)
        w0 = st.m[:3, :3] @ c_ + st.m[:3, 3]
        r_ = w0 - P_ - k_ * float((w0 - P_) @ k_)
        if np.linalg.norm(r_) > 2.0:
            def w_dir_(sign):
                v = np.cross(k_, r_) * sign                    # (the way the far end starts to move)
                i = int(np.argmax(np.abs(v)))
                return ("up" if v[1] < 0 else "down") if i == 1 else ("+" if v[i] > 0 else "-") + "xz"[i // 2]
            w_dir = w_dir_
    except Exception:
        w_dir = None
    out = []
    for n, (deg, sign, end) in enumerate(ways):
        e = dict(open=deg if n == 0 else -deg, to_angle=end)
        if w_dir and deg > 0:
            e["its_far_end_goes"] = w_dir(sign)
        out.append(e)
    return out


def _far_end_now(part, st):
    """Which way a part on a turning seat points from the seat's axis as the seat shows it: up, down, +x ... -z
    (None: it lies about the axis)."""
    try:
        s_ = _sess()
        nm_ = s_._part_name(str(part))
        fl_ = s_.doc().scope.flat(nm_) if s_.doc().scope.file(nm_) is not None else s_.lib.flat(nm_)
        lo_, hi_ = fl_.bbox()
        c_ = (np.asarray(lo_, float) + np.asarray(hi_, float)) / 2.0
        k_, P_ = np.asarray(st.axis, float), np.asarray(st.point, float)
        w0 = st.m[:3, :3] @ c_ + st.m[:3, 3]
        r_ = w0 - P_ - k_ * float((w0 - P_) @ k_)
        if np.linalg.norm(r_) <= 2.0:
            return None
        i = int(np.argmax(np.abs(r_)))
        return ("up" if r_[1] < 0 else "down") if i == 1 else ("+" if r_[i] > 0 else "-") + "xz"[i // 2]
    except Exception:
        return None


def _angle_points(part, st, angles):
    """Where the part's connector farthest from the joint goes at each listed angle (world): which way a cross
    block's pin hole or a beam's far end points, without attaching each angle to look."""
    try:
        s = _sess()
        rows = s.connectors(part)
    except Exception:
        return None
    if not rows or not st.joints or isinstance(rows[0]["i"], str):
        return None
    ci = st.joints[0].get("conn") if isinstance(st.joints[0], dict) else None
    base = next((r for r in rows if r["i"] == ci), None)
    if base is None:
        return None
    b = np.asarray(base["at"], float)
    far = max(rows, key=lambda r: float(np.linalg.norm(np.asarray(r["at"], float) - b)))
    if np.linalg.norm(np.asarray(far["at"], float) - b) < 5:
        return None
    if angles == "any":
        angles = [0.0, 90.0, 180.0, 270.0]
    elif angles and isinstance(angles[0], list):
        angles = [a for iv in angles for a in iv][:8]
    out = {}
    for a in list(angles)[:8]:
        try:
            M = st.moved(0.0, float(a) - float(getattr(st, "angle0", 0.0) or 0.0)).m
        except Exception:
            return None
        w = M[:3, :3] @ np.asarray(far["at"], float) + M[:3, 3]
        out[str(round(float(a), 1))] = [round(float(v), 1) for v in w]
    return {f"c{far['i']} ({far['what']}) at angle": out}


@mcp.tool()
def new_model(name: str = "model") -> str:
    """Start an empty model (replaces the open one)."""
    _S["s"] = Session.new(name, lib=_S["s"].lib if "s" in _S else None,
                          analyzer=_S["s"].an if "s" in _S else None)
    s = _S["s"]
    d_ = s.models[s.main].display
    # (models= takes it in any case; the file names it as given)
    return _j(dict(model=s.main, **({"in_the_file": d_} if d_ and d_ != s.main else {})))


HUGE_OPEN = 60000          # parts: a scene bigger than this opens unchecked unless check=True is asked (round 36)


@mcp.tool()
def open_model(path: str, made_from: str = "", check: bool | None = None) -> str:
    """Open an LDR/MPD file for editing. Part ids (p1, p2...) are kept across save/open.
    A file comes with faults of its own (an official set's file: a few shallow collisions, a part or two joined
    to nothing): check() and review() tell what was `already_there` apart from what is `new` - by default
    against the file as it was when opened. made_from=<path>: against that file instead - the set a model is
    being rebuilt from, the person's file before your changes - for a model worked on over several sessions
    or scripts, each of which opens its own last save.
    check: the health check that comes with it - by default for a model of up to 60,000 parts; a bigger scene is
    open in seconds without it (`health` says so) and is checked when check(), review() or sturdiness() is asked
    for. check=True checks it whatever its size, check=False opens any model unchecked."""
    old = _S.get("s")
    s = Session.open(path, lib=old.lib if old else None, analyzer=old.an if old else None)
    if made_from:
        try:
            s.refer_to(made_from)
        except Exception as e:
            return _j(dict(error=f"made_from: {e}"))
    _S["s"] = s
    if check is None:
        n_ = s.count_parts() if hasattr(s, "count_parts") else HUGE_OPEN
        check = n_ <= HUGE_OPEN
        why = (f"not checked: a scene of {n_} parts opens without it - check(), review() or sturdiness() check it "
               f"(at 375,000 parts: check() about a hundred seconds, sturdiness() twelve after it, a change half a "
               f"minute to a minute, review() about seven minutes - give such a script the time)")
    else:
        why = "not checked (check=False): check() when it is wanted"
    out = dict(model=s.main, submodels=[m for m in s.models if m != s.main],
               parts={m: len(v.refs) for m, v in s.models.items()},
               health=_health(s) if check else why)
    try:
        off = s.off_its_grid()
        if off is not None:
            out["off_its_grid"] = (
                f"{off[1]} of its {len(s.models[s.main].refs)} parts stand {math.degrees(float(np.linalg.norm(off[0]))):.3g} "
                f"degrees off the grid, all the same way (a model turned to where it rests and saved so): what "
                f"you place by coordinates will not line up with it. square_up() turns the whole model back")
    except Exception:
        pass
    return _j(out)


@mcp.tool()
def reserve(cells: list | None = None, name: str = "", free: bool = False, model: str = "",
            mine: bool = False, levels: list[int] | None = None, why: str = "", plan: str = "") -> str:
    """Keep an area of the scene for a block that is to be brought in later - a site planner's plots, each built by
    a designer of its own in a file of its own (bring_in brings it): from then on every call that puts new parts
    into the model so that they reach into the area says so first (`into_reserved`: the area, the parts), so a lamp
    or a tree set down on a plot is seen at once. bring_in() of a block that lies within one area is not told so -
    it is what the area is kept for (`fills_reserved`). cells=[[i0, k0], [i1, k1]] (place_on_grid's cells) and a
    name; free=True with the name gives the area up; neither: the areas kept, each with how many placed parts or
    submodels already reach into it (`placed_in_it`, the first of them), and the plot (below). Kept in the model's
    file (a comment line to other programs); one undo step.
    levels=[L0, L1]: the area is kept between those levels only - a rule of a plan held at every call: a builder
    whose pavement row is to stay bare up to the canopies keeps it so, reserve([[64, 96], [95, 96]],
    name="pavement", levels=[1, 24]) (from the top of the tiles on the base up to level 24): a tree's crown, a
    figure's hand, a sill reaching over it is said by the call that puts it in (`into_reserved`), in the model's
    storeys too; the air over a street likewise (levels=[24, 99]). levels=[64] alone: from level 64 up - a height
    limit (kept as [64, 999]). The lower level is taken a stud's height up: a course whose top is that level (a
    roof's last course under a height limit, a plate under a pavement kept bare) is not in it by its studs.
    why="...": the rule the area stands for, in the plan's words ("row k 96 stays bare up to the canopies: the
    merge lays the kerb there") - kept with it in the file and said with every part that breaks it. An area holds
    everything in it: a facade line kept as the room in front of it holds the planters and benches on the
    pavement there too.
    A plan's rules handed to its builders: the planner keeps them in the scene's site (each with levels= and
    why=; each block's plot by its name, no levels), and each builder takes them into their own model at the
    start - reserve(plan="site.mpd", name="A"): the area the plan keeps for block A becomes this model's plot (as
    mine=True), and every area the plan keeps between levels that reaches over that plot is kept here too, with its
    words (`rules`; plan= alone: all of them, no plot) - from then on every call says what breaks one
    (`into_reserved`), and review() lists it. They stand where the plan has them: build in the scene's own
    coordinates. The merge checks them again: bring_in of a block says the rules it breaks (`into_reserved`, its
    `parts_in_it`) beside the plot it fills, and review() of the scene lists every part that breaks a rule
    (`must_fix`) and what stands in an area kept for a block that is not of the block brought into it (`look_at`:
    the kerb laid over the plots' first row - give the areas up once the blocks are in).
    mine=True: the cells are the plot this model is built within - a builder's own block (no name): from then on
    every call that puts parts in, in the model or in its submodels, says first what reaches out of it
    (`past_the_plot`: the parts, by how many studs on which side) - a doorman's hand, a plant's leaves, a ledge.
    With no plot kept they are held to the base the scene stands on (`past_the_base`). free=True, mine=True gives
    the plot up; mine=True alone: the plot kept. The main model's (model= is not used)."""
    s = _sess()
    if plan:
        if cells is not None or free or mine or levels is not None:
            return _j(dict(error="plan= takes the plan's rules - and with name=, the plot it keeps for this block - "
                                 "from the planner's file: leave cells=, levels=, free= and mine= out"))
        out = s.plan_rules(plan, name or None)
        out["reserved"] = s.reserved_areas(None)
        out["rev"] = s.rev
        return _j(out)
    if mine:
        # (the main model's: the parts of its submodels are held to it where they stand in it)
        if cells is None and not free:
            p_ = getattr(s.model(None), "plot", None)
            return _j(dict(plot=[[p_[0], p_[1]], [p_[2], p_[3]]] if p_ else None))
        out = s.reserve_area("plot", cells, None, free=free, mine=True)
        out["rev"] = s.rev
        return _j(out)
    if not name and cells is None and not free:
        out = dict(reserved=s.reserved_areas(model or None))
        p_ = getattr(s.model(model or None), "plot", None)
        if p_:
            out["plot"] = [[p_[0], p_[1]], [p_[2], p_[3]]]
        return _j(out)
    out = s.reserve_area(name, cells, model or None, free=free, levels=levels, why=why)
    out["reserved"] = s.reserved_areas(model or None)
    out["rev"] = s.rev
    return _j(out)


@mcp.tool()
def bring_in(path: str, cell: list[int] | None = None, level: int = 0, turn: int = 0, name: str = "",
             model: str = "", step: int = 0) -> str:
    """Bring the model of another file into this one: its main model becomes a submodel here, placed once in
    `model` (the main one left out), with every submodel and sticker it carries - several designers on one
    scene, each building a block in a file of their own, the blocks then brought in at their plots.
    cell=[i, k]: where the least corner of its footprint goes (left out: it stands where it stood in its own
    file); level: where its level 0 goes; turn: 0, 90, 180 or 270 about the vertical (as add_part's
    turn="y90": its +x side to -z). name: the submodel's name (left out: the file's). A name it brings that is
    used here already - a "floor1.ldr" in both - is renamed (`renamed`), and its parts' ids are given anew after
    the ones here, each the same number on (`ids_anew`: `add`, with an example), so what names them (the parts
    its stickers are on, its poses) still does, and a script that kept the file's ids finds each part again:
    p96 of the file is p<96 + add>, in the scene <id>.p<96 + add>. Its strings (a crane's hoist line) are noted
    in `model` too, by the ids there (`strings`): mechanism() and drive() of the scene follow them. Names
    are in lower case, as brickcad keeps every model's ("A_floor1.ldr" is "a_floor1.ldr"): any case finds them -
    lift_off(["A_floor1.ldr"]) as well.
    Reply: `brought` (the submodel), `id` (where it is placed), `footprint` (the cells it takes here), `parts`,
    `submodels`, `stickers`, `collisions` (with what was here: the plot not clear) and `joined` (what of it
    stands on what was here). One undo() takes it back."""
    from .bringin import bring_in as _bi
    s = _sess()
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = _here() / p
    try:
        out = _bi(s, p, cell, level, turn, name, model or None, step)
    except (FileNotFoundError, ValueError, KeyError) as e:
        return _j(dict(error=_msg(e)))
    try:
        v = s.verdict(out["id"], model or None, scene=True)
        out["collisions"] = (v.get("collisions") or [])[:12]
        out["joined"] = v.get("joined") or {}
        if v.get("not_joined_yet"):
            out["not_joined"] = v["not_joined_yet"]
    except Exception as e:
        out["check"] = f"not checked: {e}"
    out["rev"] = s.rev
    return _j(out)


@mcp.tool()
def save_model(path: str) -> str:
    """Write the model (with submodels and steps) as an MPD file; reports where (`saved`, and the same under
    `path`: the full path) and its health (as check() sees it). A name or a relative path is in the folder you work in - your project's."""
    s = _sess()
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = _here() / p
    where = str(Path(s.save(p)).resolve())
    return _j(dict(saved=where, path=where, health=_health(s)))


@mcp.tool()
def parts_search(query: str = "", limit: int = 15, color: str = "", has: list[str] | None = None) -> str:
    """Find parts by words in their LDraw title, e.g. "technic beam 7", "plate 2 x 4", "gear 24". Returns
    {n, parts: [{part, title, category, used, ...}]}, best match first.
    color: only parts that have been made in that colour (name or code), each with the number of sets -
    "slope 2 x 2" with color="Dark_Red" lists the slopes you can really get in dark red. When nothing the
    words name came in that colour the reply says so and lists, under `in_other_colours`, the parts the words
    find with the colours each was made in. A row that matches only some of the words says which it lacks
    (`words_not_matched`).
    has: only parts that offer all of these - the way to look for a part by the job it must do, not by its
    name. Each is a kind of connector ("pin hole", "axle hole", "stud", "stud hole", "pin", "axle", "bar",
    "clip", "hinge", "ball", "ball socket" - the words part_info uses), "gear" / "worm" / "rack", a tooth count
    ("24 teeth"), or how a gear sits on its axle: "free on axle" (a round hole on its own axis - it turns on
    the axle, as an idler or a hollow shaft does) / "fixed on axle" (a cross hole). The query may then be
    empty: parts_search(has=["gear", "free on axle"]) lists every gear that turns freely on an axle, with its
    teeth; parts_search("technic", has=["pin hole", "ball"]) the Technic parts with both. Rows then carry
    `connectors` (kinds and counts) and, for gears, `teeth` and `on_its_axle`."""
    s = _sess()
    if "cat" not in _S:
        _S["cat"] = Catalog(s.lib)
    col = None
    if color:
        try:
            col = s._color(color)
        except Exception as e:
            return _j(dict(error=f"unknown colour {color!r}: {e}"))
    rows = _S["cat"].search(query, limit, colour=col, has=has or None)
    out = dict(n=len(rows), parts=rows)
    if not rows and has:
        out["note"] = ("nothing offers all of " + ", ".join(has) + (" under these words" if query.strip() else "") +
                       ": ask for less, or see part_info of a part you know for the words its connectors go by")
    elif not rows:
        out["note"] = ("nothing matches" + (f" in {s.lib.colours.name(col)}: without color= the search lists the "
                                            f"parts, colours(part=...) the colours each comes in" if col is not None
                                            else ": fewer or other words (titles read like 'Brick 2 x 4', 'Technic Beam 7')"))
    if col is not None and (not rows or all(r.get("words_not_matched") for r in rows)):
        # nothing the words name was made in the colour asked for - often a name taken for another's (LDraw's
        # Trans_Brown is the smoke glass the shops call trans-black; LEGO's own trans-black, LDraw's Trans_Black,
        # came in 2023), or a part that never came in it (then the
        # rows are parts that match only some of the words): the parts the words do find, each with the colours
        # it comes in
        try:
            plain = [r for r in _S["cat"].search(query, 6, colour=None, has=has or None)
                     if not r.get("words_not_matched")][:4] if query.strip() else []
            rows_ = []
            for r in plain:
                made = _S["cat"].colours_of(str(r["part"]))
                top = sorted(made.items(), key=lambda kv: -kv[1])[:6]
                rows_.append(dict(part=r["part"], title=r["title"],
                                  made_in={s.lib.colours.name(c): n for c, n in top}))
            if rows_:
                out["in_other_colours"] = rows_
                import json as _json
                use = _json.loads((Path(__file__).parent / "data" / "colour_use.json").read_text(encoding="utf-8"))
                cn = s.lib.colours.name(col)
                out["note"] = (f"no set has any part in {cn} (code {col}) - a name close to the one meant? "
                               f"colours(query) searches the colour names. " if not use.get(str(col), 0) else
                               f"no part with all of these words was made in {cn}" +
                               (": the rows match only some of the words (`words_not_matched`). " if rows else ". ")) + \
                    "`in_other_colours`: what the words find, with the colours each was made in (number of sets)"
        except Exception:
            pass
    return _j(out)


def _origin_note(lo, hi) -> dict:
    """Where a part's origin (the point `at` places) lies in its own box, when that is not the middle of its
    footprint or not its top: a 2 x 3 slope's origin is over its high row, a 10 x 10 dish's is 16 LDU above
    its rim - parts placed by their box's centre land a stud off."""
    cx, cz = round(float(lo[0] + hi[0]) / 2, 1) + 0.0, round(float(lo[2] + hi[2]) / 2, 1) + 0.0
    bits = []
    if abs(cx) > 1.0 or abs(cz) > 1.0:
        bits.append(f"not over the middle of its footprint: the footprint's middle is at x {cx:g}, z {cz:g} from it")
    if lo[1] < -4.5 and abs(float(lo[1] + hi[1])) > 2.0:
        bits.append(f"{-float(lo[1]):g} LDU below the part's highest point")
    return {"origin": "the point `at` places is " + "; ".join(bits)} if bits else {}


def _levels_note(part) -> dict:
    """Where place_on_grid's levels put a part's origin and its top, unturned - so that add_part and place_on_grid
    can be mixed (what the diner's designer missed most, round 29: "a part's stud plane and top in levels")."""
    try:
        g = _grid(part, "16", [0, 0], 0, 0, 0, "", True, probe=False)
    except Exception:
        return {}
    if not isinstance(g, dict) or "at" not in g or g.get("top_level") is None:
        return {}
    y0, tl = round(float(g["at"][1]), 2) + 0.0, round(float(g["top_level"]), 2)
    out = dict(origin_y=f"{y0:g} - 8 * level", top_level=f"level + {tl:g}",
               what=(f"as place_on_grid counts levels (plates up from y = 0; up is -y), unturned: at "
                     f"level L its origin is at y = {y0:g} - 8 L - add_part(at=[x, that, z]) puts it "
                     f"as high as place_on_grid(level=L) does - and its top, under its studs, is at "
                     f"level L + {tl:g}"))
    if g.get("studs_at_levels"):
        out["studs"] = "; ".join(f"{len(r['cells'])} at level L + {r['level']:g}" for r in g["studs_at_levels"]) + \
            " - its top is not flat: place_on_grid's reply says which cells (studs_at_levels)"
    return {"levels": out}


def _goes_with() -> dict:
    """part -> [[other, kind of joint, pairs, models], ...] from the official models (scripts/build_goes_with.py)."""
    if "goes_with" not in _S:
        p = Path(__file__).parent / "data" / "goes_with.json"
        try:
            _S["goes_with"] = json.loads(p.read_text(encoding="utf-8")).get("parts", {})
        except Exception:
            _S["goes_with"] = {}
    return _S["goes_with"]


def _facing(fl, lo, hi) -> dict:
    """Which way an asymmetric part faces, from its shape: `tall_side` - the horizontal direction of the part's
    upper third from its middle (a seat's back, a panel's wall, a slope's high end); `closed_sides` - the
    sides of its box that are a wall, when some are and some are not (a panel, a windscreen, a cupboard)."""
    out = {}
    t = fl.tris
    P = t.reshape(-1, 3)
    size = np.maximum(hi - lo, 1e-6)
    top = P[P[:, 1] <= lo[1] + size[1] / 3]                   # -y is up
    if len(top) >= 3 and size[1] >= 12:
        mid = (lo + hi) / 2
        off = np.array([(top[:, 0].min() + top[:, 0].max()) / 2 - mid[0], 0.0,
                        (top[:, 2].min() + top[:, 2].max()) / 2 - mid[2]])
        rel = np.array([off[0] / size[0], 0.0, off[2] / size[2]])
        if float(np.abs(rel).max()) >= 0.15:
            k = int(np.argmax(np.abs(rel)))
            d = [0.0, 0.0, 0.0]
            d[k] = 1.0 if rel[k] > 0 else -1.0
            out["tall_side"] = d
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    area = np.linalg.norm(n, axis=1)
    ok = area > 1e-9
    nn = np.zeros_like(n)
    nn[ok] = n[ok] / area[ok, None]
    cen = t.mean(1)
    sides = {}
    for ax, name in ((0, "x"), (2, "z")):
        other = 2 - ax
        for sg in (1.0, -1.0):
            ext = hi[ax] if sg > 0 else lo[ax]
            on = ok & (np.abs(cen[:, ax] - ext) <= 1.5) & (np.abs(nn[:, ax]) > 0.85)
            face = size[other] * size[1]
            sides[("+" if sg > 0 else "-") + name] = float(area[on].sum() / 2) / face if face > 1 else 0.0
    vals = list(sides.values())
    if size[1] >= 12 and max(vals) >= 0.6 and min(vals) <= 0.25:
        out["closed_sides"] = [k for k, v in sides.items() if v >= 0.6]
        # its wall: the closed side far the largest (a panel 1 x 6 x 5: its back, 6 studs wide, against its ends,
        # 1 stud) - face= turns it (it was blind to a panel's solid side)
        wall_area = {k: sides[k] * (size[0] if k[1] == "z" else size[2]) for k in out["closed_sides"]}
        best_ = sorted(wall_area.items(), key=lambda kv: -kv[1])
        if len(best_) == 1 or best_[0][1] >= 2.0 * best_[1][1]:
            k_ = best_[0][0]
            out["wall_side"] = [(1.0 if k_[0] == "+" else -1.0) if k_[1] == "x" else 0.0, 0.0,
                                (1.0 if k_[0] == "+" else -1.0) if k_[1] == "z" else 0.0]
    # the straight side of a footprint that is round or cut away opposite (a half cylinder, a half cone, a
    # quarter round): how much of each side of its box the outline lies on, seen from above
    on_side = {}
    for ax, name in ((0, "x"), (2, "z")):
        other = 2 - ax
        for sg in (1.0, -1.0):
            near = P[np.abs(P[:, ax] - (hi[ax] if sg > 0 else lo[ax])) <= 1.5]
            on_side[("+" if sg > 0 else "-") + name] = \
                float(near[:, other].max() - near[:, other].min()) / float(size[other]) if len(near) else 0.0
    opp = {"+x": "-x", "-x": "+x", "+z": "-z", "-z": "+z"}
    flat = [k for k, v in on_side.items() if v >= 0.9 and on_side[opp[k]] <= 0.4]
    if flat and min(size[0], size[2]) >= 18:
        out["flat_sides"] = flat
    # the side the part reaches out to from where it is held (its origin): leaves that spread one way from
    # their stud, a lamp's arm - a stud or more further one way than the other (the bamboo leaves 30176 reach
    # 49 LDU toward +x and 10 toward -x; their tall side, the brick's top, is the other way)
    reach = []
    for ax in (0, 2):
        plus, minus = float(hi[ax]), float(-lo[ax])
        if max(plus, minus) >= 30.0 and abs(plus - minus) >= 20.0:
            reach.append((abs(plus - minus), ax, 1.0 if plus > minus else -1.0))
    if reach:
        _, ax, sg = max(reach)
        d = [0.0, 0.0, 0.0]
        d[ax] = sg
        out["reaches_out"] = d
    # the side its round face bulges to, where only part of it is round (a quarter round brick 48092, a half
    # cylinder: their straight sides are fewer than two, or none) - kept by part: every placement asks
    key_ = (id(fl), len(t))
    if key_ in _ROUND_SIDE:
        if _ROUND_SIDE[key_] is not None:
            out["round_side"] = _ROUND_SIDE[key_]
        return out
    rnd = []
    if size[1] >= 8 and min(size[0], size[2]) >= 18:
        try:
            from . import stickers as _stk
            rnd = [f for f in _stk.round_faces_of(fl) if f.get("arc_deg", 360) <= 200 and abs(f["axis"][1]) > 0.7]
        except Exception:
            rnd = []
    if len(_ROUND_SIDE) > 2000:
        _ROUND_SIDE.clear()
    _ROUND_SIDE[key_] = None
    if rnd:
        f = max(rnd, key=lambda f: f["area"] * f["arc_deg"])
        # the middle of the round side all of it covers (not only the free part a sticker would take)
        n_ = np.asarray(f["n"], float)
        x0_, _, x1_, _ = f["rect_all"]
        n_ = _stk.round_at(f, (x0_ + x1_) / 2, 0.0)[1]
        v = np.array([n_[0], 0.0, n_[2]])
        if np.linalg.norm(v) > 0.5:
            v /= np.linalg.norm(v)
            # to the nearest of the eight ways round (straight or a corner's diagonal)
            ang = round(math.degrees(math.atan2(v[2], v[0])) / 45.0) * 45.0
            out["round_side"] = [round(math.cos(math.radians(ang)), 3), 0.0, round(math.sin(math.radians(ang)), 3)]
            _ROUND_SIDE[key_] = out["round_side"]
    elif min(size[0], size[2]) >= 18:
        # a part with no round face tall enough to be found so - a tile or a plate 4 x 4 corner round (27507, 30565),
        # 2 x 2 (27925), a plate 4 x 8 round semicircle: its round side read from its outline seen from above (the
        # four 27507 put on a fountain's four 48092 with their face= were all laid turned the same way, face= not
        # used and nothing said: they ran 4 LDU into the column in the middle - round 33's city centre)
        v_ = _outline_round_side(P, lo, hi, size)
        if v_ is not None:
            out["round_side"] = _ROUND_SIDE[key_] = v_
    return out


def _outline_round_side(P, lo, hi, size) -> list | None:
    """Where a part's outline seen from above bulges round, when it is a quarter round about a corner of its box or
    a half round about the middle of a side: all of it within the radius of that point, the box's side. -> the way
    from that point to the box's middle (to the nearest of the eight ways), or None."""
    x, z = P[:, 0], P[:, 2]
    sx, sz = float(size[0]), float(size[2])
    cands = []
    if abs(sx - sz) <= 1.0:
        cands += [(cx, cz, max(sx, sz)) for cx in (lo[0], hi[0]) for cz in (lo[2], hi[2])]
    if abs(sz - 2 * sx) <= 1.0:
        cands += [(cx, (lo[2] + hi[2]) / 2, sx) for cx in (lo[0], hi[0])]
    if abs(sx - 2 * sz) <= 1.0:
        cands += [((lo[0] + hi[0]) / 2, cz, sz) for cz in (lo[2], hi[2])]
    for cx, cz, R in cands:
        if float(np.hypot(x - cx, z - cz).max()) <= R + 1.0:
            mx, mz = (lo[0] + hi[0]) / 2 - cx, (lo[2] + hi[2]) / 2 - cz
            ang = round(math.degrees(math.atan2(mz, mx)) / 45.0) * 45.0
            return [round(math.cos(math.radians(ang)), 3), 0.0, round(math.sin(math.radians(ang)), 3)]
    return None


_ROUND_SIDE: dict = {}          # (the part's shape, its triangles) -> where its round side bulges, or None


def _same_half_round(fl) -> bool:
    """Is the part the same turned half round about the middle of its box (a plain brick, a round one, a tile)?
    Then it has no side to face any way."""
    P = fl.tris.reshape(-1, 3)
    c = (P.min(0) + P.max(0)) / 2
    key = lambda Q: set(map(tuple, np.round(Q * 2).astype(int)))
    A = key(P - c)
    B = key((P - c) * np.array([-1.0, 1.0, -1.0]))
    return bool(len(A) and len(A & B) >= 0.98 * len(A))


def _underneath(cs) -> dict:
    """A part with studs on top and nothing beneath that takes a stud: said, before it is laid on a plate and
    joins nothing (a train track lies on what is under it - "the track pieces have no underside connectors",
    found by placing three and holding each down with plates)."""
    up = [c for c in cs if c["what"] == "stud" and c["axis"][1] < -0.9]
    takes = [c for c in cs if c["what"] in ("stud hole", "square socket", "socket") and abs(c["axis"][1]) > 0.9]
    if len(up) < 2 or takes:
        return {}
    return {"underneath": "nothing that takes a stud: laid on a plate it joins nothing and lies loose - "
                          "hold it with parts on its own studs, or say it is meant to lie (loose_on_purpose)"}


_MALE = ("stud", "pin", "bar", "axle", "pin + axle", "square peg", "peg", "ball", "tow ball")


def _train_track(s, name: str, title: str) -> dict:
    """9V / RC train track: its ends and the ways through it, in the part's own frame, and how a train's wheels
    sit on its rails; a train wheel or wheelset: the same rail measures. (A station's designer missed most "how
    train wheels sit on 9V rails: wheel rest height, gauge and flange clearance", round 31.)"""
    from . import ride as _ride
    t = str(title or "")
    if _ride.WHEEL_RE.search(t) and "roller coaster" not in t.lower():
        out = dict(on_9v_track=_ride.RAILS_9V)
        if "wheelset" in t.lower() or "bogie" in t.lower():
            out["rolls"] = ("one part with its wheels: ride() runs it along the track with its vehicle; its wheels "
                            "do not turn by themselves (drive() cannot turn them)")
        return out
    if "train track" not in t.lower() or "roller coaster" in t.lower():
        return {}
    try:
        g = _ride.piece(s, s.doc().scope, name)
    except Exception:
        g = None
    if not g or g["family"] != "9v":
        return {}
    ends = [dict(at=[round(float(v), 1) for v in p], leads_out=[round(float(v), 3) + 0.0 for v in d])
            for p, d in g["ends"]]
    ways = [dict(between_ends=[w["a"], w["b"]], what=w["kind"], turns_deg=w["turn"],
                 length_ldu=round(w["length"], 1)) for w in g["ways"]]
    return dict(track=dict(ends=ends, ways=ways, rails=_ride.RAILS_9V,
                           what="in the part's own frame: each end's middle (where the next piece's end goes, "
                                "leading the other way) and the ways a train can take through it; ride() runs a "
                                "train along track laid of these"))


def _coaster_track(title: str, cs, lo, hi) -> dict:
    """A roller coaster's track piece: where its two ends are and which way each leads out, in the part's own
    frame; for a curve its centre and radius, for a straight its length; how pieces join and where a car rides.
    (A fair's designer guessed a curve's centre and made a star of overlapping pieces before reading the file
    itself: "expected the track's geometry - arc centre, radius, end positions"; round 31.) The ends are read
    off the two studs at each end, which stand half a stud in from it."""
    if "roller coaster" not in str(title).lower() or "track" not in str(title).lower():
        return {}
    up = [np.asarray(c["at"], float) for c in cs if c["what"] == "stud" and c["axis"][1] < -0.9]
    lo_, hi_ = np.asarray(lo, float), np.asarray(hi, float)
    ends, used = [], set()
    for i in range(len(up)):
        for j in range(i + 1, len(up)):
            if i in used or j in used:
                continue
            dd = up[j] - up[i]
            if abs(dd[1]) < 0.5 and abs(np.hypot(dd[0], dd[2]) - 20.0) < 0.6:
                used |= {i, j}
                mid = (up[i] + up[j]) / 2
                across = np.array([dd[0], 0.0, dd[2]]) / np.hypot(dd[0], dd[2])
                perp = np.array([-across[2], 0.0, across[0]])
                # outward: the way half a stud takes the pair's middle to the side of the part's box
                def off(h):
                    e = mid + 10.0 * h
                    return min(abs(e[0] - lo_[0]), abs(e[0] - hi_[0])) if abs(h[0]) > 0.5 else \
                        min(abs(e[2] - lo_[2]), abs(e[2] - hi_[2]))
                h = perp if off(perp) <= off(-perp) else -perp
                e = mid + 10.0 * h
                ends.append(dict(at=[round(float(e[0]), 1), round(float(mid[1] + 2.0), 1), round(float(e[2]), 1)],
                                 leads_out=[round(float(x), 3) + 0.0 for x in h]))
    if len(ends) != 2:
        return {}
    out = dict(ends=ends, what="in the part's own frame: each end's middle on the track's top, and the way the "
                                "track leads out of it (the next piece's end goes there, leading the other way)")
    a, b = (np.asarray(e["at"], float) for e in ends)
    ha, hb = (np.asarray(e["leads_out"], float) for e in ends)
    if abs(float(ha @ hb)) < 0.05:
        # a curve: its centre is where the lines across the two ends meet
        A = np.array([[ha[0], -hb[0]], [ha[2], -hb[2]]])
        try:
            t_ = np.linalg.solve(np.array([[ha[2], -hb[2]], [-ha[0], hb[0]]]), np.array([b[0] - a[0], b[2] - a[2]]))
            ctr = a + t_[0] * np.array([ha[2], 0.0, -ha[0]])
            r_ = float(np.hypot(a[0] - ctr[0], a[2] - ctr[2]))
            out.update(curve=dict(centre=[round(float(ctr[0]), 1), round(float(a[1]), 1), round(float(ctr[2]), 1)],
                                  radius=round(r_, 1), radius_studs=round(r_ / 20.0, 2), turns_deg=90,
                                  what="the track's middle line is a quarter circle round `centre`"))
        except np.linalg.LinAlgError:
            pass
    elif float(ha @ hb) < -0.95:
        run_ = float(np.hypot(b[0] - a[0], b[2] - a[2]))
        out["straight"] = dict(run=round(run_, 1), run_studs=round(run_ / 20.0, 2))
        if abs(float(a[1] - b[1])) > 0.5:
            lo_end = 0 if a[1] > b[1] else 1
            out["straight"]["drop"] = dict(ldu=round(abs(float(a[1] - b[1])), 1),
                                           bricks=round(abs(float(a[1] - b[1])) / 24.0, 2),
                                           what=f"ends[{lo_end}] is that much lower than the other (+y is down)")
    out["joins"] = ("two pieces meet end to end and are held by a 2 x 2 tile or plate across the two ends' studs "
                    "(the official coaster 10261: tiles on top, 2 x 2 plates under the curves) - not by a connector "
                    "of their own: seats() of one piece onto another finds nothing")
    out["a_car_rides"] = ("on a level piece a car (26021c01) rides with its origin 46 LDU above the track's middle "
                          "line (y - 46 in this frame), turned to lead along it, as in 10261" +
                          ("; on this curve, at `radius` round `centre`, its length along the tangent - clear at any "
                           "angle round it" if "curve" in out else ""))
    return {"track": out}


def _plural(w: str, n: int) -> str:
    """"stud" -> "studs", "insert seat (horse)" -> "insert seats (horse)", "pin + axle" -> "pin + axles"."""
    if n == 1:
        return w
    head, sep, tail = w.partition(" (")
    head = head if head.endswith("s") else head + "s"
    return head + sep + tail


def _by_face(cs, lo=None, hi=None) -> dict:
    """Which of its six sides each kind of connector is on, unturned (top is -y): a stud by where it points, a
    hole by where it opens (both ways when it goes through). A lattice fence's three small studs underneath were
    taken for studs on top, to hang it from a slab - part_info said "stud: 3" and no more (castle, round 31)."""
    import collections as _c
    names = {(0, -1): "top (-y)", (0, 1): "bottom (+y)", (1, -1): "-z", (1, 1): "+z", (2, -1): "-x", (2, 1): "+x"}
    axes = {1: 0, 2: 1, 0: 2}                   # y, z, x -> the order the sides are said in
    out = _c.defaultdict(_c.Counter)
    # (the face its studs stand on is that side too, the box reaching past it to the studs' tops: a 4032's axle
    # hole opens there between its studs, and was said for its bottom alone - the museum put a part on its middle
    # for a stud, round 32)
    faces = _c.defaultdict(list)
    for c in cs:
        a = np.asarray(c.get("axis") or [0, 0, 0], float)
        k = int(np.argmax(np.abs(a)))
        w_ = c["what"]
        if abs(a[k]) >= 0.9 and w_.startswith(_MALE) and "hole" not in w_ and "socket" not in w_:
            sg = 1 if a[k] > 0 else -1
            faces[(k, sg)].append((float(c["at"][k]) - sg * float(c.get("length") or 0.0) / 2,
                                   [float(x) for x in c["at"]]))

    # (the open ends of its holes closed at the other end: a face too - a train base's deck, its stud holes open
    # 8 below its top and its rim reaching 8 further: its six round holes go through to that deck)
    mouths = _c.defaultdict(list)
    for c in cs:
        o_ = c.get("_opens")
        if o_:
            k = int(np.argmax(np.abs(np.asarray(o_, float))))
            if abs(o_[k]) >= 0.9:
                sg = 1 if o_[k] > 0 else -1
                mouths[(k, sg)].append(float(c["at"][k]) + sg * float(c.get("length") or 0.0) / 2)

    def opens_at_(c, k, sd, end_):
        # (a hole that ends at the face its studs stand on opens there - unless a stud stands over it: a 4073's
        # hole runs up into its hollow stud)
        if any(abs(end_ - f_) <= 1.0 for f_ in mouths[(k, sd)]):
            return True
        hit_ = [p_ for f_, p_ in faces[(k, sd)] if abs(end_ - f_) <= 1.0]
        return bool(hit_) and not any(all(abs(p_[j] - float(c["at"][j])) <= 3.0 for j in range(3) if j != k)
                                      for _f, p_ in faces[(k, sd)])
    where = _c.defaultdict(list)
    for c in cs:
        a = np.asarray(c.get("axis") or [0, 0, 0], float)
        k = int(np.argmax(np.abs(a)))
        if abs(a[k]) < 0.9:
            out["at an angle"][c["what"]] += 1
            continue
        sg = 1 if a[k] > 0 else -1
        what = c["what"]
        male = what.startswith(_MALE) and "hole" not in what and "socket" not in what
        # the sides of the part's box its length reaches (a socket underneath reaches the bottom only)
        touch = []
        if lo is not None and hi is not None:
            mid_, half_ = float(c["at"][k]), float(c.get("length") or 0.0) / 2
            if abs((mid_ - half_) - float(lo[k])) <= 1.0 or (not male and opens_at_(c, k, -1, mid_ - half_)):
                touch.append(-1)
            if abs((mid_ + half_) - float(hi[k])) <= 1.0 or (not male and opens_at_(c, k, 1, mid_ + half_)):
                touch.append(1)
        if male:
            sides = [-sg] if touch == [-sg] else [sg]
        elif c.get("blind"):
            try:
                t_ = c["blind"].split("toward [")[1].split("]")[0]
                ow = np.asarray([float(x) for x in t_.split(",")], float)
                sides = [1 if ow[k] > 0 else -1]
            except Exception:
                sides = [-sg]
        elif c.get("_opens") and abs(float(c["_opens"][k])) >= 0.9:
            sides = [1 if float(c["_opens"][k]) > 0 else -1]
        else:
            sides = touch or [-1, 1]
        for sd in sides:
            out[names[(axes[k], sd)]][what] += 1
            where[(names[(axes[k], sd)], what)].append([float(x) for x in c["at"]])
    order = ["top (-y)", "bottom (+y)", "-x", "+x", "-z", "+z", "at an angle"]
    if not out:
        return {}

    def say_(sd, w, n):
        # (one of a kind on a side at the middle of the part's box, a side wider than a stud: said so - which
        # connector sits at a part's middle, before it is placed)
        if n == 1 and lo is not None and hi is not None and sd != "at an angle":
            k_ = {"top (-y)": 1, "bottom (+y)": 1, "-x": 0, "+x": 0, "-z": 2, "+z": 2}[sd]
            p_ = where[(sd, w)][0]
            other_ = [j for j in range(3) if j != k_]
            if max(float(hi[j]) - float(lo[j]) for j in other_) > 24.0 and \
                    all(abs(p_[j] - (float(lo[j]) + float(hi[j])) / 2) <= 1.0 for j in other_):
                return f"1 {w} (in the middle)"
        return f"{n} {_plural(w, n)}"
    return {"connectors_by_side": {
        sd: ", ".join(say_(sd, w, n) for w, n in out[sd].most_common())
        for sd in order if sd in out} | {"note": "in the part's own frame, unturned (up is -y): a stud by where it "
                                                 "points, a hole by where it opens - both sides when it goes "
                                                 "through; connectors(part, near=[x, y, z]) says which sits at a "
                                                 "point"}}


def _kinds(cs) -> dict:
    """How many connectors of each kind a part has, and for studs and stud holes the grid they stand on."""
    import collections as _c
    out = {}
    by = _c.defaultdict(list)
    for c in cs:
        by[c["what"]].append(c)
    for what, rows in by.items():
        d = dict(n=len(rows))
        if what in ("stud", "stud hole", "bar hole") and len(rows) >= 4:
            P = np.array([r["at"] for r in rows], float)
            xs, zs, ys = sorted(set(np.round(P[:, 0], 1))), sorted(set(np.round(P[:, 2], 1))), sorted(set(np.round(P[:, 1], 1)))
            if len(xs) * len(zs) * len(ys) == len(rows):
                d["grid"] = dict(x=[xs[0], xs[-1]], z=[zs[0], zs[-1]], y=ys if len(ys) > 1 else ys[0],
                                 across=f"{len(xs)} x {len(zs)}")
            else:
                d["note"] = (f"not a full {len(xs)} x {len(zs)} grid: some cells have none (a round or cut "
                             f"corner) - connectors(part, detail=True) lists where they are")
        out[what] = d
    return out


def _orientation(s, name, f, fl, lo, hi, cs) -> dict:
    """Which way a part faces, in its own axes: where its studs point, which way a slope looks, its tall side,
    its closed sides, the side its glass or door sits toward."""
    hints = {}
    if fl is not None and len(fl.tris):
        t = fl.tris
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        area = np.linalg.norm(n, axis=1)
        ok = (area > 1e-9) & fl.tri_ok
        nn = n[ok] / area[ok, None]
        up = -nn[:, 1]                                    # -Y is up
        slope = (up > 0.2) & (up < 0.95)
        tt = (f.title if f else "")
        if f is not None and f.alias_of and s.lib.file(f.alias_of) is not None:
            tt = s.lib.file(f.alias_of).title            # "~Moved to 3665a": the part it is now
        tt = tt.lower()
        sloped = any(w in tt for w in ("slope", "wedge", "roof", "windscreen", "curved"))
        if sloped and "inverted" in tt:
            # an inverted slope's slanted face looks down and out, toward its overhang: that is where it "faces"
            slope = (up < -0.2) & (up > -0.95)
            up = -up
        sa = area[ok][slope].sum() if slope.any() else 0.0
        if sloped and sa > 0.25 * area[ok][up > 0.2].sum():
            hz = nn[slope][:, [0, 2]] * area[ok][slope, None]
            hv = hz.sum(0)
            if np.linalg.norm(hv) > 0.6 * np.linalg.norm(hz, axis=1).sum():   # they mostly face one way
                hv = hv / np.linalg.norm(hv)
                hints["slope_faces"] = [round(float(hv[0]), 2), 0.0, round(float(hv[1]), 2)]
        if "windscreen" in tt and not tt.startswith(("sticker", "sheet")):
            # where a windscreen's glass looks out - its front: its slanted faces' outward look, summed (a canopy's
            # or a bubble's glass curves round to its sides, and those cancel out). LDraw draws them looking -z,
            # with the hinge, the bar or the handle of one that has them at the back: face= went by that, and a
            # helicopter's windscreen asked to face -z looked +z (skyscraper, round 31)
            if hints.get("slope_faces"):
                hints["glass_looks"] = list(hints["slope_faces"])
            elif slope.any():
                hz = nn[slope][:, [0, 2]] * area[ok][slope, None]
                hv = hz.sum(0)
                if np.linalg.norm(hv) >= 0.15 * np.linalg.norm(hz, axis=1).sum():
                    hv = hv / np.linalg.norm(hv)
                    hints["glass_looks"] = [round(float(hv[0]), 2), 0.0, round(float(hv[1]), 2)]
        studs = [tuple(c["axis"]) for c in cs if c["what"] == "stud" and "R6" in c["spec"]]   # not R4 tubes
        if studs:
            import collections as _c
            hints["studs_point"] = list(_c.Counter(studs).most_common(1)[0][0])
        hints.update(_facing(fl, lo, hi))
        if "reaches_out" in hints:
            # reaching out is from one spot - leaves or an arm on their one stud. A half cylinder's box, a slope's,
            # a beam's lies off its origin as well (6259 was said to reach toward its round side, and face= turned
            # its flat side the wrong way): they are held all over their footprint
            spots = np.array([[float(c["at"][0]), float(c["at"][2])] for c in cs if abs(c["axis"][1]) > 0.7 and
                              not c["what"].startswith("insert seat")]).reshape(-1, 2)   # studs, holes, pins, axles
            if not len(spots) or float(np.ptp(spots, axis=0).max()) > 2.0:
                hints.pop("reaches_out")
        # a long part: which of its own axes it lies along (an axle lies along its x, a beam along its z -
        # nothing in a part number says so, and rot= is given in these axes)
        size_ = np.asarray(hi, float) - np.asarray(lo, float)
        k_ = int(np.argmax(size_))
        rest_ = [float(size_[i]) for i in range(3) if i != k_]
        if float(size_[k_]) >= 1.8 * max(max(rest_), 1.0):
            hints["lies_along"] = "its own " + "xyz"[k_] + f" ({size_[k_]:.0f} LDU long): rot's column {k_ + 1} is where that goes"
    # what it offers sideways - a bracket's side studs, a ball, a socket, a clip, a hinge, a handle: which way
    # that points (from the part's middle to where the connectors are; a stud by its own axis)
    if fl is not None and len(fl.tris):
        mid_ = (np.asarray(lo, float) + np.asarray(hi, float)) / 2
        for label, pick in (("side studs", lambda c: c["what"] == "stud" and abs(c["axis"][1]) < 0.3),
                            ("ball", lambda c: c["what"] == "ball"), ("ball socket", lambda c: c["what"] == "ball socket"),
                            ("clip", lambda c: c["what"] == "clip"), ("hinge", lambda c: c["what"] == "hinge"),
                            ("bar", lambda c: c["what"] == "bar" and abs(c["axis"][1]) < 0.3)):
            got = [c for c in cs if not isinstance(c["i"], str) and pick(c)]
            if not got:
                continue
            if label == "side studs":
                dv = np.sum([np.asarray(c["axis"], float) for c in got], axis=0)
            else:
                dv = np.mean([np.asarray(c["at"], float) for c in got], axis=0) - mid_
            dv[1] = 0.0
            if float(np.linalg.norm(dv)) > (0.5 if label == "side studs" else 4.0) and \
                    float(np.abs(dv).max()) > 0.9 * float(np.linalg.norm(dv)):
                dv = dv / float(np.linalg.norm(dv))
                hints["sideways"] = dict(what=label, n=len(got), toward=[round(float(dv[0])), 0, round(float(dv[2]))])
                break
    # a window or a door frame: which side its glass or door sits toward (the other side has the recess)
    seat = [c for c in cs if c["what"].startswith(("insert seat", "ball socket")) and "box" in c.get("spec", "")] or \
        [c for c in cs if c["what"] == "hinge" and "[door]" in c.get("spec", "")] or \
        ([c for c in cs if c["what"] == "hinge"] if (f.title if f else "").lower().startswith(("window", "door")) else [])
    if seat and fl is not None:
        mid, size = (lo + hi) / 2, hi - lo
        k = 0 if size[0] < size[2] else 2
        off = float(np.mean([c["at"][k] for c in seat]) - mid[k])
        if abs(off) >= 1.0:
            d = [0.0, 0.0, 0.0]
            d[k] = 1.0 if off > 0 else -1.0
            hints["glass_or_door_side"] = d
    return hints


def _opening_note(fl, lo, hi, title, gear=None) -> dict:
    """A turntable or a gear with an open middle: how wide the opening is - whether a shaft can pass through it,
    and that nothing holds a shaft there (the part data has no connector for an opening an axle does not fit)."""
    tl = title.lower()
    if fl is None or not len(fl.tris) or not any(w in tl for w in ("turntable", "gear", "differential", "swashplate")):
        return {}
    T = fl.tris
    pts = np.concatenate([T.reshape(-1, 3), T.mean(1), (T[:, 0] + T[:, 1]) / 2, (T[:, 1] + T[:, 2]) / 2, (T[:, 0] + T[:, 2]) / 2])
    c = (np.asarray(lo, float) + np.asarray(hi, float)) / 2
    best = None
    for k in range(3):
        u = np.zeros(3)
        u[k] = 1.0
        if gear is not None and gear.get("axis") is not None:
            # a toothed part: only along the line its teeth go round (a cage's side windows are no way through)
            if abs(abs(float(np.asarray(gear["axis"], float) @ u)) - 1.0) > 1e-3:
                continue
            c = np.asarray(gear["through"], float)
        d = pts - c
        r = float(np.linalg.norm(d - np.outer(d @ u, u), axis=1).min())
        if best is None or r > best[0]:
            best = (r, k)
    if best is None:
        return {}
    r, k = best
    if r < 7.0:
        return {}                                          # no opening, or a hole a connector already stands for
    return dict(open_middle=dict(along="xyz"[k], radius_ldu=round(r, 1),
                                 means=f"open right through along its own {'xyz'[k]}: an axle (radius 6) passes without "
                                       f"touching, so the part does not hold it - the axle needs its own bearings "
                                       f"above and below" + ("; a gear or a hub up to that radius fits inside" if r >= 12 else "")))


def _gear_note(s, name) -> dict:
    """A part with teeth: what kind, about which line, and each ring of teeth - how many, how far out its pitch
    circle is, and where along the axis it sits (a differential housing has a different gear at each end)."""
    import numpy as np
    from .gears import Gears, TOOTH

    class _I:
        pass
    ins = _I()
    ins.part, ins.m = name, np.eye(4)
    try:
        gears = getattr(s.an, "_gears", None) or Gears(s.an)
        g = gears.of(ins, None)
    except Exception:
        g = None
    if g is None:
        return {}
    r3 = lambda v: [round(float(x), 1) + 0.0 for x in v]
    ax = np.asarray(g.axis, float)
    if g.kind == "rack":
        row = dict(kind="rack", runs_along=r3(ax), teeth_face=r3(g.normal),
                   toothed_length_ldu=round(2 * float(g.half) - TOOTH, 1), tooth_spacing_ldu=round(TOOTH, 3),
                   pitch_line_through=r3(g.center),
                   note="a gear's pitch circle touches the pitch line: its axle is its pitch radius away "
                        "from that line, on the side the teeth face")
        try:
            # (a rack with plain ends - 87761: teeth over the middle 50 LDU of 140, holes in the ends - reads
            # as a mistake unless it is said)
            fl_ = s.lib.flat(name)
            lo_, hi_ = fl_.bbox()
            whole = float(abs((np.asarray(hi_, float) - np.asarray(lo_, float)) @ ax))
            if whole - row["toothed_length_ldu"] > 12.0:
                row["part_length_ldu"] = round(whole, 1)
                row["plain_ends"] = (f"the teeth take the middle {row['toothed_length_ldu']:g} LDU of the part's "
                                     f"{whole:g}: its ends are plain (for holes or studs), and a pinion runs off the "
                                     f"teeth there")
        except Exception:
            pass
        return dict(gear=row)
    rings = []
    for r in g.rings:
        mid = np.asarray(g.center, float) + ax * (r.s0 + r.s1) / 2
        row = dict(at=r3(mid), along_axis_ldu=[round(float(r.s0), 1), round(float(r.s1), 1)],
                   tip_radius_ldu=round(float(r.r_tip), 1))
        if g.kind == "worm":
            row.update(starts=int(r.n), pitch_radius_ldu=round(float(r.r_pitch), 1))
        else:
            row.update(teeth=int(r.n), pitch_radius_ldu=round(float(r.r_pitch), 1))
        rings.append(row)
    out = dict(kind=g.kind, axis=r3(ax), through=r3(g.center), rings=rings)
    if g.kind == "gear":
        out["note"] = ("two spur gears mesh with their axles the sum of their pitch radii apart (teeth x 1.25 LDU: 8 "
                       "teeth = 10, 24 = 30); gear_places() finds where a gear can go" +
                       ("; this part has a different gear at each place along its axis: `at` says where each sits"
                        if len(rings) > 1 else ""))
        low = (g.title or "").lower()
        if any(w in low for w in ("bevel", "crown", "turntable")) and len(g.rings) == 1:
            # at right angles: which way the teeth look, and where the other axle has to cross (the rule the
            # mesh finder goes by, read off official models: gears._cross_fit)
            from .gears import PITCH_IN
            r = g.rings[0]
            if g.face:
                f = float(g.face)
                e = r.s1 if f > 0 else r.s0
                d = f * (e - f * PITCH_IN)
                out["teeth_face"] = r3(ax * f)
                # (the place itself, in the part's own frame: "pitch radius -25 LDU from the origin (12 teeth:
                # -10)" was read as z = -10 where it meant 10 LDU against the way the teeth look)
                at_ = lambda rp_: r3(np.asarray(g.center, float) + ax * f * (rp_ + d))
                out["at_right_angles"] = (
                    f"its teeth are on one face only: the one that looks along {r3(ax * f)} (the part's own frame). "
                    f"For a mesh at right angles the other gear's axle crosses this gear's axis at the point "
                    f"{at_(15.0)} for a 12-tooth gear, {at_(25.0)} for a 20-tooth one (this part's own frame: its "
                    f"origin moved along {r3(ax * f)} by the other gear's pitch radius {d:+g} LDU) - and the same "
                    f"holds for the other gear with this one's pitch radius. Turned the other way round on its axle "
                    f"it does not mesh; gear_places() gives the places and how to turn it")
                out["crossing_axle_at"] = {"12_teeth": at_(15.0), "20_teeth": at_(25.0)}
            else:
                d = (r.s1 - r.s0) / 2 - PITCH_IN
                out["at_right_angles"] = (
                    f"teeth on both faces: besides meshing like a spur gear it meshes at right angles from either "
                    f"side - the other gear's axle then crosses this gear's axis the other gear's pitch radius "
                    f"{d:+g} LDU from this part's origin (12 teeth: {15 + d:g}, 20 teeth: {25 + d:g}), and the same "
                    f"for the other gear with this one's pitch radius; gear_places() gives the places")
    else:
        out["note"] = ("a worm turns the gear one tooth per start per turn and cannot be turned back from the gear; "
                       "the gear's axle crosses the worm's at right angles, the gear's pitch radius plus the worm's "
                       "away")
    return dict(gear=out)


# what goes inside a differential's housing, as the official models have it (the part's own frame): the side
# gears are held by the half-shafts' axles, not by the housing - no connector of it says where they sit
_HOUSING_FILL = {
    "62821": dict(planet="6589", side="6589", side_at=17.0),
}


def _housing_note(name, cs, gear) -> dict:
    """For a differential's housing: what it takes inside and where - seats() lists the planet's stub only."""
    key = str(name).lower().removesuffix(".dat")
    fill = _HOUSING_FILL.get(key)
    if not fill or not gear:
        return {}
    ax = np.asarray(gear["axis"], float)
    c0 = np.asarray(gear["through"], float)
    bar = next((c for c in cs if c["what"] == "bar"), None)
    pts = [[round(float(v), 1) + 0.0 for v in c0 + ax * sg * fill["side_at"]] for sg in (1.0, -1.0)]
    return dict(takes_inside=dict(
        planet=f"one {fill['planet']} (12-tooth bevel) on the stub inside" +
               (f" (connector c{bar['i']}: attach('{fill['planet']}', onto=[<this part>]))" if bar else ""),
        side_gears=f"two {fill['side']}, one on each half-shaft: on the housing's own axis, {fill['side_at']:g} LDU "
                   f"either side of its middle, teeth toward the middle",
        side_gears_at=pts,
        how="the side gears are held by the half-shafts' axles, not by the housing, so seats() does not list them: "
            "add_part() each at its point (this part's own frame: turn and shift it as the housing stands; "
            "mesh_teeth() then turns them into mesh), and run an axle in through the housing's hole on each side "
            "into its gear's cross hole. mechanism() then lists the whole under `differentials`"))


def _turning_room(fl, cs) -> list:
    """For a part that goes on an axle: how far it reaches from the axle's line as it turns (its tips, not its
    pitch circle), and how long it is along the axle - what has to stay clear round it."""
    if fl is None or not len(fl.tris):
        return []
    P = fl.tris.reshape(-1, 3)
    out, seen = [], []
    # (one line, whichever way each hole's axis is written: the newer differential's two holes look at each other)
    line_ = lambda ax_: tuple(np.round(np.asarray(ax_, float) * (1.0 if tuple(np.round(ax_, 2)) >= tuple(-np.round(ax_, 2)) else -1.0), 2) + 0.0)
    holes = [c for c in cs if c["what"] == "axle hole"] or \
        ([c for c in cs if c["what"] == "pin hole"] if len({line_(c["axis"]) for c in cs if c["what"] == "pin hole"}) == 1
         and len([c for c in cs if c["what"] == "pin hole"]) <= 2 else [])
    for c in holes:
        u = np.asarray(c["axis"], float)
        u = u / max(np.linalg.norm(u), 1e-9)
        p = np.asarray(c["at"], float)
        foot = p - u * (p @ u)
        if any(abs(abs(u @ u2) - 1) < 1e-3 and np.linalg.norm(foot - f2) < 0.5 for u2, f2 in seen):
            continue
        seen.append((u, foot))
        d = P - p
        t = d @ u
        r = np.linalg.norm(d - np.outer(t, u), axis=1)
        row = dict(about=f"c{c['i']} {c['what']}", radius=round(float(r.max()), 1),
                   radius_in_studs=round(float(r.max()) / 20, 2), radius_in_plates=round(float(r.max()) / 8, 2),
                   along_axle=round(float(t.max() - t.min()), 1))
        # where it is not equally wide all along (a housing with a gear at one end): its reach stretch by stretch
        s_ = t + float(p @ u)                               # along the axle, from the part's own origin
        tri_s, tri_r = s_.reshape(-1, 3), r.reshape(-1, 3)
        lo_, hi_ = float(s_.min()), float(s_.max())
        nsl = max(1, int(math.ceil((hi_ - lo_) / 5.0 - 1e-9)))
        if nsl >= 3:
            edges = np.linspace(lo_, hi_, nsl + 1)
            env = np.zeros(nsl)
            a_ = np.clip(np.searchsorted(edges, tri_s.min(1) + 1e-6, side="right") - 1, 0, nsl - 1)
            b_ = np.clip(np.searchsorted(edges, tri_s.max(1) - 1e-6, side="right") - 1, 0, nsl - 1)
            for i0, i1, rr in zip(a_, b_, tri_r.max(1)):
                seg = env[i0:i1 + 1]
                np.maximum(seg, rr, out=seg)
            if float(env.max() - env.min()) >= 2.0:
                prof, k0 = [], 0
                for k in range(1, nsl + 1):
                    if k == nsl or abs(env[k] - env[k0]) > 0.75:
                        prof.append(dict(along=[round(float(edges[k0]), 1), round(float(edges[k]), 1)],
                                         radius=round(float(env[k0:k].max()), 1)))
                        k0 = k
                if 1 < len(prof) <= 10:
                    row["by_stretch"] = prof
        out.append(row)
        if len(out) >= 4:
            break
    return out


def _reach_note(part) -> dict:
    """How far a part reaches past the cells it stands on, unturned - before it is placed (a street's designer
    learnt each plant's leaves, each chair's back from a collision after a rebuild of two minutes; place_many's
    `reach` says it after, round 31). {} for a part place_on_grid does not stand on the grid."""
    try:
        g = _grid(part, "16", [0, 0], 0, 0, 0, None, True, probe=False)
    except Exception:
        return {}
    r_ = g.get("reaches_past_its_base") if isinstance(g, dict) and not g.get("error") else None
    if not r_:
        return {}
    return {"reaches_past_its_cells": dict(
        ldu=r_, cells=g.get("occupies"),
        what="how far it reaches past the cells it stands on (`cells`, from [0, 0] unturned: place_on_grid turns these "
             "with it) - a part in a next cell at that height runs into it; place_many's `reach` says it for each "
             "part placed")}


def _this_colour(s, made: dict, color: str) -> dict:
    """part_info(color=): whether the part was made in that colour - a city centre's builder asked of 3005 in
    Pearl_Gold and was given the twelve commonest colours (round 33)."""
    try:
        c_ = s._color(color)
    except Exception:
        return {}
    n_ = int(made.get(c_, 0))
    return {"this_colour": dict(colour=s.lib.colours.name(c_), sets=n_, made=bool(n_),
                                **({} if n_ else {"what": "no set had it in this colour: it cannot be bought so"}))}


@mcp.tool()
def part_info(part: str, picture: bool = False, color: str = "") -> str:
    """Title, size (LDU; 20 LDU = 1 stud, 8 = plate height, 24 = brick height) and connectors of a part. Given
    the id of a placed part ("p133", "p94.p87") it describes that part as placed (inspect_part). For a gear, a
    worm or a rack, `gear` gives each ring of teeth: how many, the pitch radius, and where along the axis it
    sits (`at`, in the part's own frame) - which end of a two-gear part is which. `connectors_by_side`: which
    side each kind of connector is on (studs on top, holes beneath, pins at the ends). `reaches_past_its_cells`: how
    far a part that stands on the grid reaches past the cells it stands on, in LDU, unturned (plant leaves, a
    chair's back) - what a part in the next cell at that height runs into.
    picture=True: also draws the part on its own, from two sides, in its own frame (x to the right, -y up) -
    a look at what the numbers describe, without putting it in the model (`picture`: the file). color=: the
    picture's colour, and `colours.this_colour` says whether the part was ever made in it (in how many sets)."""
    s = _sess()
    if picture:
        base = json.loads(part_info(part, color=color))
        try:
            from .document import Instance
            from .render import View
            from .session import _renderer
            from PIL import Image
            name_ = s._part_name(part)
            ins_ = Instance(name_, s._color(color or "71"), np.eye(4), (), 0, 0, False, "part")
            r_ = _renderer(s)
            ims_ = [r_.render([ins_], s.doc().scope, None, size=(420, 360), view=View(la_, lo_)).convert("RGB")
                    for la_, lo_ in ((25.0, 35.0), (25.0, 215.0))]
            sheet_ = Image.new("RGB", (840, 360), (255, 255, 255))
            sheet_.paste(ims_[0], (0, 0)); sheet_.paste(ims_[1], (420, 0))
            p_ = _out_dir() / f"part_{str(part).replace('/', '_').replace('.', '_')}.png"
            sheet_.save(p_)
            base["picture"] = str(p_)
            base["picture_shows"] = "the part from the front right and from the back left, both a little from above"
        except Exception as e:
            base["picture_error"] = repr(e)[:200]
        return _j(base)
    import re as _re
    if _re.fullmatch(r"p\d+(\.p\d+)*", part):
        try:
            return _j(s.inspect(part))
        except KeyError:
            try:
                s.find(part)
                return _j(dict(id=part, placed=s.find(part).name, connectors=s.connectors(part)[:60]))
            except KeyError:
                pass
    name = s._part_name(part)
    f = s.doc().scope.file(name)
    fl = s.doc().scope.flat(name)
    lo, hi = fl.bbox() if fl is not None else (np.zeros(3), np.zeros(3))
    cs = s.connectors(name)
    hints = _orientation(s, name, f, fl, lo, hi, cs)
    if "cat" not in _S:
        _S["cat"] = Catalog(s.lib)
    stem = name[:-4] if name.lower().endswith(".dat") else name
    also = next((e.get("also") for e in _S["cat"].entries if e["part"].lower() == stem.lower()), None)
    made = _S["cat"].colours_of(stem)
    cols = [dict(colour=s.lib.colours.name(c), code=c, sets=n) for c, n in sorted(made.items(), key=lambda kv: -kv[1])]
    title = f.title if f else ""
    moved = {}
    if f is not None and f.alias_of:
        # a part may have been renumbered more than once (4265c -> 32123 -> 32123a): the last name is the one
        now_, tf = f.alias_of, s.lib.file(f.alias_of)
        for _ in range(5):
            if tf is None or not tf.alias_of or s.lib.file(tf.alias_of) is None:
                break
            now_, tf = tf.alias_of, s.lib.file(tf.alias_of)
        moved = dict(now=now_[:-4], title=tf.title if tf else "")
        title = tf.title if tf else title
    if not moved:
        # (the number asked for was an old one: the part described is the one it is now)
        from .ldraw import norm_name as _nn
        now_ = getattr(s, "renumbered", {}).get(_nn(part).removesuffix(".dat"))
        if now_:
            moved = dict(now=now_, title=f.title if f else "")
    # what goes into each hole that is not plainly a stud hole, a pin hole or an axle hole: said outright
    takes = {}
    try:
        from .connect import fit as _fit
        conns_ = s.an.cdb.of(name, s.doc().scope)
        for c in cs:
            if isinstance(c["i"], str) or c["i"] >= len(conns_) or c["what"] not in ("socket", "stud hole", "bar hole"):
                continue
            k_ = conns_[c["i"]]
            if k_.kind != "cyl" or k_.male:
                continue
            ok_ = lambda sh, r: any(_fit(sh, r, fs, fr)[0] == "snug" for fs, fr, _ in k_.secs)
            lst = [n_ for n_, (sh, r) in (("a stud", ("R", 6.0)), ("a pin or an axle (it turns in it)", ("R", 6.0)),
                                          ("a bar", ("R", 4.0))) if ok_(sh, r)]
            if c["what"] == "stud hole":
                lst = [x for x in lst if x != "a pin or an axle (it turns in it)"] + \
                    (["an axle or a pin through it"] if not (k_.capA or k_.capB) and k_.total >= 4 and ok_("R", 6.0) else [])
            thru = " - open at both ends" if not (k_.capA or k_.capB) else ""
            if lst and (c["what"] == "socket" or thru):
                takes[c["i"]] = f" (takes {', '.join(lst)}{thru})"
    except Exception:
        takes = {}
    # what the official sets join it to by a hinge, a clip, a ball, as glass or door in its frame, as tyre on rim,
    # as wheel on its pin
    partners = []
    try:
        gw = _goes_with()
        key = (moved.get("now") or stem).lower()
        for other, kind, n_, models_ in gw.get(key, gw.get(stem.lower(), []))[:10]:
            fo = s.lib.file(other + ".dat")
            partners.append(dict(part=other, title=(fo.title if fo else "")[:60], joint=kind, in_models=models_))
    except Exception:
        partners = []
    return _j(dict(part=name, title=title, **({"moved_to": moved} if moved else {}),
                   **({"rebrickable_name": also} if also else {}),
                   colours=dict(**(_this_colour(s, made, color) if color and cols else {}),
                                made_in=len(cols), most_common=cols[:12],
                                # (3069b is made in 74 colours: a designer could not find Trans_Red among the
                                # twelve shown, and did not know color= would say; round 37)
                                **({"others": f"{len(cols) - 12} more colours: part_info(part, color=...) says "
                                              f"whether it was made in one of them"}
                                   if len(cols) > 12 and not color else {}),
                                **({} if cols else {"note": "no set inventory lists this part number: a new, "
                                                            "printed or renumbered part - colours unknown"})),
                   size=[round(float(v), 1) for v in hi - lo],
                   **(_origin_note(lo, hi)),
                   **(_levels_note(stem)),
                   **({"goes_with": dict(parts=partners,
                                         what="the parts official sets join it to by something more particular than "
                                              "a stud, a pin or an axle (a hinge, a clip, a ball, glass or a door in "
                                              "its frame, a tyre on its rim, a wheel on its pin), the commonest "
                                              "first")} if partners else {}),
                   orientation=hints,
                   **(_reach_note(part)),
                   **({"turning_room": dict(
                       about_each_axle=_turning_room(fl, cs),
                       means="turning on that axle it reaches `radius` LDU from the axle's line (tooth tips, not the "
                             "pitch circle), over `along_axle` LDU of the axle: keep bricks, studs and plates out of "
                             "that cylinder - a stud's top is 4 LDU above its plate. `by_stretch`, where the part is "
                             "not equally wide all along: its reach over each stretch of the axle (`along`: from .. "
                             "to, LDU from the part's origin along the hole's axis)")}
                      if _turning_room(fl, cs) else {}),
                   **(gear_ := _gear_note(s, name)),
                   **(_housing_note(name, cs, gear_.get("gear"))),
                   **(_opening_note(fl, lo, hi, title, gear_.get("gear"))),
                   bbox=[[round(float(v), 1) for v in lo], [round(float(v), 1) for v in hi]],
                   connector_kinds=_kinds(cs),
                   **(_coaster_track(title, cs, lo, hi)),
                   **(_train_track(s, name, title)),
                   **(_by_face(cs, lo, hi)),
                   **(_underneath(cs)),
                   **({"actuator": _act_roles(s, name)[1]} if _act_roles(s, name)[1] else {}),
                   connectors=[f"{c['i'] if isinstance(c['i'], str) else 'c' + str(c['i'])} {c['what']} at {c['at']} axis {c['axis']}" +
                               (f" [{'; '.join(c['along_axis'])}]" if c.get("along_axis") else "") + takes.get(c["i"], "") +
                               (f" - {c['blind']}" if c.get("blind") else "") +
                               _act_word(_act_roles(s, name)[0].get(f"c{c['i']}"), c["what"])
                               for c in sorted(cs, key=_few_first(cs))][:60],
                   n_connectors=len(cs),
                   **({"connectors_listed": f"the first 60 of {len(cs)}: connectors(part, detail=True) lists all; "
                                            f"connector_kinds counts every kind"} if len(cs) > 60 else {})))


@mcp.tool()
def connectors(part_or_id: str = "", model: str = "", detail: bool = False, near: list[float] | None = None,
               id: str = "") -> str:
    """Connectors of a placed part (by id, world coordinates), of a part type (part space), or of a submodel
    (each part's, named "p12:c3" as seats(using=...) takes them, in the submodel's frame). (id= is taken for
    part_or_id.)
    Returns {n, connectors: [...]}: one line each ("c3 pin hole at [...] axis [...]"), or with detail=True
    objects (name, what, at, axis, length, along_axis, and `id`: "p12:c3" of a placed part, as to= and
    open_connectors() name it - of a part number not placed, the name). near=[x, y, z]: as objects, the nearest to that
    point first, each with its `distance` - which hole of this beam is the one at that place. A connector's `at` is
    the middle of its shaft: a stud's is 2 LDU above the top it stands on (minifig(at=) and the like want the
    surface - a stud's `at` given to minifig is taken down to it).
    A "peg (...)" or "socket (...)" is a connector made for one kind of part only (a straight beam's is the
    beam itself sliding in a crane arm section): `only_with` says so - nothing else goes on it."""
    s = _sess()
    part_or_id = part_or_id or id
    if not part_or_id:
        return _j(dict(error="which part: connectors(part_or_id) - a placed part's id (\"p12\"), a part number, or a submodel"))
    cs = s.connectors(part_or_id, model or None)
    try:
        placed_ = any(r_.id == part_or_id for r_ in s.models[s._model_name(model) if model else s.main].refs)
    except Exception:
        placed_ = False
    # (every row has its id: a placed part's "p12:c3", a placed submodel's parts' as they are named, "p94.p87:c4";
    # a part number's connectors are the part's own, named "c3" - the station's #5: rows without one, a KeyError)
    full_ = lambda nm: {"id": f"{part_or_id}:{nm}" if placed_ and ":" not in nm else nm}
    only_ = lambda c: ({"only_with": "the one kind of part it is made for: nothing else goes on it"}
                       if str(c["what"]).startswith(("peg (", "socket (")) else {})
    if near is not None:
        p_ = np.asarray(near, float)
        lab_ = lambda c: c["i"] if isinstance(c["i"], str) else f"c{c['i']}"
        rows_ = sorted(cs, key=lambda c: float(np.linalg.norm(np.asarray(c["at"], float) - p_)))
        return _j(dict(n=len(cs), connectors=[dict(name=lab_(c), **full_(lab_(c)), what=c["what"], at=c["at"], axis=c["axis"],
                                                   length=c["length"], **only_(c),
                                                   distance=round(float(np.linalg.norm(np.asarray(c["at"], float) - p_)), 1))
                                              for c in rows_[:40]]))
    lab = lambda c: c["i"] if isinstance(c["i"], str) else f"c{c['i']}"
    nth = _hole_ordinals(cs, lab)
    order_ = _few_first(cs)
    # an actuator that is one part: which of its holes is the input, which the body's, which the piston's
    act = {}
    try:
        mn_ = s._model_name(model) if model else s.main
        ref_ = next((r_ for r_ in s.models[mn_].refs if r_.id == part_or_id), None)
        act = _act_roles(s, ref_.name if ref_ is not None else s._part_name(part_or_id))[0]
    except Exception:
        act = {}
    cap = 120 if detail else 80
    more = {"listed": f"the first {cap} of {len(cs)}"} if len(cs) > cap else {}
    if detail:
        return _j(dict(n=len(cs), connectors=[dict(name=lab(c), **full_(lab(c)), what=c["what"], at=c["at"], axis=c["axis"],
                                                   length=c["length"], **only_(c),
                                                   **({"along_axis": c["along_axis"]} if c.get("along_axis") else {}),
                                                   **({"blind": c["blind"]} if c.get("blind") else {}),
                                                   **({"hole": nth[lab(c)]} if lab(c) in nth else {}),
                                                   **({"actuator": act[lab(c)]} if lab(c) in act else {}))
                                              for c in sorted(cs, key=order_)][:cap], **more))
    return _j(dict(n=len(cs), connectors=[f"{lab(c)} {c['what']} at {c['at']} axis {c['axis']}" +
                                          (" - for the one kind of part it is made for only" if only_(c) else "") +
                                          (f" ({nth[lab(c)]})" if lab(c) in nth else "") +
                                          (f" [{'; '.join(c['along_axis'])}]" if c.get("along_axis") else "") +
                                          (f" - {c['blind']}" if c.get("blind") else "") +
                                          _ACT_WORD.get(act.get(lab(c)), "")
                                          for c in sorted(cs, key=order_)][:cap],
                   as_objects="detail=True gives each as {name, what, at, axis, length} - nothing to parse", **more))


def _hole_ordinals(cs, lab) -> dict:
    """A beam's holes in a row: "hole 3 of 15 from the c0 end" - connector numbers do not run along the beam."""
    import numpy as np
    groups = {}
    for c in cs:
        if "hole" not in c["what"] or isinstance(c["i"], str) and "." in c["i"]:
            continue
        ax = np.round(np.abs(np.asarray(c["axis"], float)), 2)
        groups.setdefault((c["what"], tuple(ax)), []).append(c)
    out = {}
    for g in groups.values():
        if len(g) < 3:
            continue
        P = np.array([c["at"] for c in g], float)
        # straight rows of holes 20 apart (a bent beam has one per arm; its corner hole is in both)
        rows = []
        for a in range(len(g)):
            for b in range(len(g)):
                v = P[b] - P[a]
                if abs(np.linalg.norm(v) - 20) > 0.5:
                    continue
                d = v / np.linalg.norm(v)
                t = (P - P[a]) @ d
                on = np.linalg.norm((P - P[a]) - np.outer(t, d), axis=1) < 0.5
                idx = [k for k in np.where(on)[0]]
                idx.sort(key=lambda k: t[k])
                # the contiguous run (20 apart) through a and b
                tt = [t[k] for k in idx]
                run = [idx[tt.index(min(tt, key=lambda x: abs(x)))]]
                while True:
                    nxt = [k for k in idx if abs(t[k] - t[run[-1]] - 20) < 0.5]
                    if not nxt:
                        break
                    run.append(nxt[0])
                while True:
                    prv = [k for k in idx if abs(t[run[0]] - t[k] - 20) < 0.5]
                    if not prv:
                        break
                    run.insert(0, prv[0])
                if len(run) >= 3 and not any(set(run) == set(r) for r in rows):
                    rows.append(run)
        rows = [r for r in rows if not any(set(r) < set(r2) for r2 in rows)]
        for run in rows:
            # number from the end with the lower connector number
            if lab(g[run[-1]]) < lab(g[run[0]]) and len(lab(g[run[-1]])) <= len(lab(g[run[0]])):
                run = run[::-1]
            end = lab(g[run[0]])
            what = "hole" if len(rows) == 1 else "arm hole"
            for k, j in enumerate(run):
                txt = f"{what} {k + 1} of {len(run)} from the {end} end"
                out[lab(g[j])] = out[lab(g[j])] + "; " + txt if lab(g[j]) in out else txt
    return out


def _turned(rot, turn: str):
    """rot (9 numbers or None) followed by the turns named in `turn`: "y90", "x-90 z180" - each about a world
    axis through the part's origin, by the right-hand rule in LDraw's axes, in the order written."""
    if not turn or not str(turn).strip():
        return rot
    import re
    R = np.eye(3) if rot is None else np.asarray(rot, float).reshape(3, 3)
    for word in str(turn).replace(",", " ").split():
        m_ = re.fullmatch(r"([xyzXYZ])\s*([-+]?\d+(?:\.\d+)?)", word)
        if not m_:
            raise ValueError(f"turn={turn!r}: each turn is an axis and degrees, like y90 or x-90 (several: 'y90 x90')")
        a = math.radians(float(m_.group(2)))
        c, s_ = math.cos(a), math.sin(a)
        Rt = {"x": [[1, 0, 0], [0, c, -s_], [0, s_, c]], "y": [[c, 0, s_], [0, 1, 0], [-s_, 0, c]],
              "z": [[c, -s_, 0], [s_, c, 0], [0, 0, 1]]}[m_.group(1).lower()]
        R = np.asarray(Rt, float) @ R
    R = np.where(np.abs(R - np.round(R)) < 1e-12, np.round(R), R)
    return [float(v) + 0.0 for v in R.reshape(-1)]


@mcp.tool()
def add_part(part: str, color: str = "16", at: list[float] | None = None, rot: list[float] | None = None,
             step: int = 0, model: str = "", turn: str = "", allow_unjoined: bool = False) -> str:
    """Place a part (or a submodel) at an explicit position (LDU, -Y is up) and 3x3 rotation (row-major,
    9 numbers). Use for the first part; afterwards prefer attach/seats.
    A part that would rest on another part's top with no stud under it (no joint) is refused with an `error`
    unless allow_unjoined=True (for a part meant to lie loose, e.g. a tipper's bed).
    turn: instead of writing the matrix, the quarter turns that make it - "y90", "x-90", "z180", several in
    the order they are made: "y90 x90". Each is about a world axis through the part's origin, right-handed in
    LDraw's axes: y90 takes the part's +x to -z and its +z to +x (an axle drawn along x then lies along z);
    x90 takes its +y to +z and its +z to -y (up); z90 takes its +x to +y (down) and its +y to -x. With rot
    as well, the turns come after it."""
    s = _sess()
    try:
        rot = _turned(rot, turn)
    except ValueError as e:
        return _j(dict(error=str(e)))
    rev0, n0, undo_len, redo0 = s.rev, s._n, len(s._undo), list(s._redo)
    rid = s.add(part, color, at=at, rot=rot, step=step or None, model=model or None)
    out = dict(id=rid, rev=s.rev, verdict=s.verdict(rid, model or None, scene=True))
    if not allow_unjoined and not out["verdict"].get("joined") and len(s.model(model or None).refs) > 1 and \
            not (out["verdict"].get("collisions") or out["verdict"].get("misaligned")) and \
            not str(out["verdict"].get("not_joined_yet", "")).startswith("its holes are in line"):
        _oth, _lowest, under = _loose_rest(s, model, rid)
        if under is not None:
            v_ = out["verdict"]
            _rollback_add(s, model, rid, rev0, n0, undo_len, redo0)
            return _j(dict(error=(f"refused: {part} would join nothing - it rests on the smooth top of {under} "
                                  f"with no stud under it (no joint). Seat it on a stud with seats()/attach() or "
                                  f"lay a studded part under it; for a part meant to lie loose pass "
                                  f"allow_unjoined=True."),
                          part=part, under=under, verdict=v_))
    try:
        # into the studs under it and joined to nothing: a part whose origin is not the middle of its base (a
        # slope's is over its high row) put down by the middle of its base sits half a stud off
        v_ = out["verdict"]
        if v_.get("collisions") and not v_.get("joined"):
            name_ = s._part_name(part)
            fl_ = s.doc().scope.flat(name_) if s.doc().scope.file(name_) is not None else s.lib.flat(name_)
            note_ = _origin_note(*fl_.bbox()) if fl_ is not None and len(fl_.tris) else {}
            if note_:
                out["hint"] = (note_["origin"] + " (the part's own frame). If `at` was meant as the middle of its "
                               "base, that is why it is into what it stands on: place_on_grid(part, cell=[i, k], "
                               "level=) puts a stud-grid part by its base")
    except Exception:
        pass
    _renumbered_note(s, part, out)
    _closure_note(s, rid, out, model)
    return _j(out)


def _face_vector(face):
    """face= as a direction: "+x", "-z" ... or, for a corner slope, two of them ("+x-z")."""
    import re as _re
    f_ = str(face).strip().lower().replace(" ", "")
    toks = _re.findall(r"[+-][xz]", f_)
    if not toks or "".join(toks) != f_ or len(toks) > 2 or (len(toks) == 2 and toks[0][1] == toks[1][1]):
        return None
    v = np.zeros(3)
    for t_ in toks:
        v["xyz".index(t_[1])] = 1.0 if t_[0] == "+" else -1.0
    return tuple(v / np.linalg.norm(v))


def _faced(cands: dict, face: str):
    """Among the turns that take the cells asked ({turn: its `faces`}), the one that has the side face= names
    pointing that way - by the same side face= goes by everywhere: a windscreen's glass (where it looks out),
    else what the part offers sideways (side studs, a ball, a clip), else its slope's face, else its glass or door, else its tall side, else its one flat
    side, else its solid wall (a panel's), else its round side (a quarter round's bulge). -> (the turn or None,
    the reply's key of that side or None).
    (Any side that pointed there was taken, in the order the turns were tried: a slope asked to look toward
    +x was given the turn whose tall, closed side faces +x - the wrong way round, and the course above it sat
    on nothing.)"""
    v_ = _face_vector(face)
    f_ = str(face).strip().lower() if v_ is None else \
        "".join(("+" if v_[i] > 0 else "-") + "xyz"[i] for i in (0, 2) if abs(v_[i]) > 1e-6)   # x first: "+x-z"
    keys = lambda fc: ([k for k in ("glass_looks_toward",) if k in fc] +
                       [k for k in fc if k.endswith("_toward") and k not in ("slope_looks_toward", "glass_looks_toward")] +
                       [k for k in ("slope_looks_toward", "glass_or_door_side", "reaches_out", "tall_side") if k in fc])
    side = lambda fc, k: (fc.get(k) if isinstance(fc.get(k), str) else
                          fc[k][0] if k == "flat_sides" and isinstance(fc.get(k), list) and len(fc[k]) == 1 else None)
    for fc in cands.values():
        ks = keys(fc or {}) + (["flat_sides"] if side(fc or {}, "flat_sides") else []) + \
            [k for k in ("solid_wall_side", "round_side") if k in (fc or {})]
        if ks:
            key = ks[0]
            break
    else:
        return None, None
    return next((t_ for t_, fc in cands.items() if str(side(fc or {}, key) or "").lower() == f_), None), key


def _on_few_studs(out_, part, color, cell, to, level, turn, step, model, on, origin, up):
    """A part put on the studs of an upright face (on=<a part with side studs>) that holds by fewer than half the
    stud holes of its base: said, with which way the grid runs from that part's first stud - and, with to=, the
    cells counted the other way from `cell` where they hold it better. (A market's sign 69729 on side studs,
    cell=[0, 0], to=[5, 1] on a wall facing +z, ran along -x from the wall's first stud - to the right as you face
    it - and held by one stud; its designer found the way by dry runs from both ends; round 33.)"""
    g_ = out_.get("grid") or {}
    n_, ex_, ez_ = g_.get("up_is"), g_.get("i_runs_along"), g_.get("k_runs_along")
    occ = out_.get("occupies")
    if not on or not n_ or not ex_ or not ez_ or not occ or abs(float(n_[1])) > 0.5:
        return
    me_ = out_.get("id")

    def studs_(d):
        j_ = (d.get("verdict") or {}).get("joined") if d.get("verdict") else (d.get("would") or {}).get("join")
        return sum(int(v_.get("stud", 0)) for k_, v_ in (j_ or {}).items() if k_ != me_ and isinstance(v_, dict))
    size = (int(occ[1][0]) - int(occ[0][0]) + 1) * (int(occ[1][1]) - int(occ[0][1]) + 1)
    held = studs_(out_)
    if held * 2 >= size:
        return
    right = np.cross(-np.asarray(n_, float), np.array([0.0, -1.0, 0.0]))
    side = "right" if float(right @ np.asarray(ex_, float)) > 0.5 else "left" if float(right @ np.asarray(ex_, float)) < -0.5 else ""
    row = dict(studs=held, of=size, what=(
        f"it is on {held} of the {size} studs its base takes: in this grid cell [0, 0] is {on}'s first stud, i runs "
        f"along {ex_}" + (f" - to the {side} as you face the studs" if side else "") + f", k along {ez_}" +
        (" (up)" if float(ez_[1]) < -0.5 else " (down)" if float(ez_[1]) > 0.5 else "")))
    hits0 = (out_.get("verdict") or {}).get("collisions") or (out_.get("would") or {}).get("collide_with") or []
    between = [h_ for h_ in hits0 if "stud at" in str(h_.get("why", "")) and "has no hole for it" in str(h_.get("why", ""))]
    if between and (int(occ[1][1]) > int(occ[0][1]) or int(occ[1][0]) > int(occ[0][0])):
        # (a 2 x 6 sign over two courses of side-stud bricks: its second row of holes 20 LDU up, their studs 24)
        row["studs_between_its_holes"] = len(between)
        row["what"] += (f"; {len(between)} stud{'s' if len(between) > 1 else ''} of the face run{'' if len(between) > 1 else 's'} "
                        f"into it between its holes - side studs of bricks stacked stand a brick (24 LDU) apart and "
                        f"a part's rows of holes 20: it holds on one row of them, or on two rows 40 LDU apart (a "
                        f"side-stud brick, two plates, a side-stud brick) by its rows 0 and 2")
    if to is not None and cell is not None:
        c0, t0 = [int(cell[0]), int(cell[1])], [int(to[0]), int(to[1])]
        best = None
        for t2 in ([2 * c0[0] - t0[0], t0[1]], [t0[0], 2 * c0[1] - t0[1]], [2 * c0[0] - t0[0], 2 * c0[1] - t0[1]]):
            if t2 == t0:
                continue
            lo2 = [min(c0[0], t2[0]), min(c0[1], t2[1])]
            try:
                d2 = _grid(part, color, lo2, level, turn, step, model, True, on=on, origin=origin, up=up)
            except Exception:
                continue
            if not isinstance(d2, dict) or d2.get("error") or not d2.get("occupies"):
                continue
            h2 = studs_(d2)
            hits = [x_ for x_ in ((d2.get("would") or {}).get("collide_with") or []) if x_.get("part") != me_]
            if h2 > held and (best is None or (h2, -len(hits)) > (best[0], -best[2])):
                best = (h2, t2, len(hits))
        if best:
            row["the_other_way"] = dict(cell=c0, to=best[1], on_studs=best[0], **({"collides_with": best[2]} if best[2] else {}))
            row["what"] += (f" - counted the other way from cell {c0}, to={best[1]}, it is on {best[0]}" +
                            (f" (and runs into {best[2]} part{'s' if best[2] > 1 else ''})" if best[2] else "") +
                            (": undo() and place it so" if me_ else ""))
    out_["on_few_studs"] = row


@mcp.tool()
def place_on_grid(part: str, color: str = "16", cell: list[int] | None = None, level: int = 0,
                  turn: float | None = None,
                  step: int = 0, model: str = "", dry_run: bool = False, on: str = "",
                  origin: list[float] | None = None, up: list[float] | None = None, face: str = "",
                  to: list[int] | None = None, allow_unjoined: bool = False) -> str:
    """Put a stud-grid part (brick, plate, slope, tile, fence, baseplate) on the world's stud grid without
    working out where its origin goes. cell=[i, k]: the cell the lowest-x, lowest-z corner of its BASE takes
    (a cell is one stud, 20 x 20 LDU: cell [0, 0] spans x 0..20 and z 0..20, its stud at x 10, z 10). level:
    how high its underside is, in plates above y = 0 (a plate is 1, a brick 3; up is -y, so level 3 is
    y = -24). turn: 0, 90, 180 or 270 degrees about the vertical (left out: 0 - or, with face= or to=, the
    turn those ask for; given, it is kept: turn=0 with to= is the part unturned). A part that stands on one
    stud - a round 1 x 1 brick or plate, a flower, a plant, a lamp - takes any turn (turn=30: bamboo stalks
    and leaves set at angles); it turns about that stud.
    The base is what the part stands on: for an inverted slope the one or two cells of its socket, not the
    overhang; for a slope its whole foot; for a part wider than its studs (a flower, a dish) the cells of its
    stud holes. The reply says the cells the base `occupies` ([i0, k0] to [i1, k1]), the cells the whole part
    `covers` when it reaches further (an overhang, a roof's eave) - and `reaches_past_its_base`: how far, in LDU,
    each way ({"-x": 5.0}: a chair's back over the next cell) -, the level of its top (`top_level`: the
    next layer goes there; where the top is not flat - 87609's four raised studs a plate over its other eight -
    `studs_at_levels` says which cells' studs stand at which level), which way it `faces` after the turn (a slope's slanted face, a part's tall side,
    its `closed_sides` - each side that is a wall or a straight edge: a panel's, both straight sides of a wedge
    plate -, its `flat_sides` - the straight side of a part round or cut away opposite it, a half cylinder's, a
    quarter round's: not every straight side -, `solid_wall_side` - a panel's wall, against its short ends -,
    `round_side` - where a part only partly round bulges, "+x-z" for a quarter round -, the side a window's glass or a frame's door sits toward, where a windscreen's glass looks out (`glass_looks_toward`: its front - face= goes by it before its hinge or handle), and what it offers sideways -
    a bracket's side studs, a ball, a clip - "+x", "-z" ... in the world's axes; a corner slope looks two
    ways, "+x-z"), and the verdict as add_part gives it - `joined` must name the parts under it. face="-z"
    (or "+x", "-x", "+z"; "+x-z" for a corner slope) turns the part so that this side of it points that
    way, instead of trying turn= four times. A baseplate (half a
    plate thick) is put with its TOP at `level`, so the bricks on it use the same level.
    Other grids than the world's: on=<id of a placed part> counts cells and levels on THAT part's studs,
    whichever way they point - cell [0, 0] its first stud, level 0 sitting on its studs, i and k along its stud
    rows (the reply's `grid` says which way each runs in the world; on an upright face k runs up; a part
    with studs on several faces takes the face with most, or the one pointing along up=[x, y, z]). That is
    how to build on the side of a wall or on a turned part: a plate on the studs of an upright spar, sails on a
    hub. origin=[x, z] (or [x, y, z]) moves the world's grid so that the corner of cell [0, 0] is there - for
    a model whose centre sits half a stud off (a turntable) pass origin=[10, 10]. dry_run=True places
    nothing and returns occupies / covers / top_level / faces, and `would`: the parts it would join there and
    the ones it would collide with - look before a part with an overhang or a turn you are not sure of, and
    try a cell before taking it. It is held to the plot (reserve(mine=True)) and the areas kept (reserve) by the
    cells it covers, overhang and all, from its level to its top: `past_the_plot`, `into_reserved` - a plant's
    leaves over a row kept bare.
    to=[i1, k1]: the opposite corner cell - the part is turned so that its base takes exactly the cells from
    `cell` to `to` (a 2 x 3 tile over cells [4, 0]..[6, 1] lies along i, over [4, 0]..[5, 2] along k), without
    trying turn= to see which way round it lies; the reply's `turn` says which it took. A part that holds on
    by fewer cells than it covers - a 4 x 1 curved slope (two cells of studs under it, a nose over two more),
    a 1 x 2 plate with a lug under one end - is then placed by the cells the WHOLE part covers (`taken_as`
    says so); it can lie on them either way round: turn= or face= picks, `other_ways` names the other.
    With a verdict come `collisions` (placed) or `would.collide_with` (dry run): both list what it is into.
    A part that would join nothing - resting on a smooth top, off the studs, or floating - is refused with an
    `error` and nothing is placed (it is allowed with a note when it lies on the table beside the rest or its
    holes are in line for a later pin). Pass allow_unjoined=True for a part meant to lie loose (a tipper's bed,
    a load): it is placed with a note."""
    if on is None:
        # (a script's id left empty by an earlier call that failed: the part went to the world's cell [0, 0],
        # into the base plate there, without a word)
        return _j(dict(error="on=None: no part's id to build on - leave on out for the world's grid"))
    if to is not None:
        if cell is None or len(cell) != 2 or len(to) != 2:
            return _j(dict(error="cell=[i, k] and to=[i1, k1] are two corner cells of the rectangle the base takes"))
        lo_c = [int(min(cell[0], to[0])), int(min(cell[1], to[1]))]
        hi_c = [int(max(cell[0], to[0])), int(max(cell[1], to[1]))]
        fits, sizes, whole, ways = None, {}, {}, []
        face_missed = None
        fit_all = {}                        # every turn whose base takes the cells: turn -> the sides it then has
        want_ = [hi_c[0] - lo_c[0] + 1, hi_c[1] - lo_c[1] + 1]
        for t_ in (0, 90, 180, 270):
            d_ = _grid(part, color, lo_c, level, t_, step, model, True, probe=False, on=on, origin=origin, up=up)
            if d_.get("error"):
                return _j(d_)
            occ = d_.get("occupies")
            if not occ:
                continue
            sizes[t_] = [int(occ[1][0] - occ[0][0] + 1), int(occ[1][1] - occ[0][1] + 1)]
            if [int(v) for v in occ[0]] == lo_c and [int(v) for v in occ[1]] == hi_c:
                fit_all[t_] = d_.get("faces") or {}
                continue
            cov = d_.get("covers") or occ
            whole[t_] = [int(cov[1][0] - cov[0][0] + 1), int(cov[1][1] - cov[0][1] + 1)]
            if whole[t_] == want_ and whole[t_] != sizes[t_]:
                # the whole part - its base and what reaches past it - covers a rectangle of this size: the cell
                # its base goes to for the whole to lie on the cells asked
                ways.append((t_, [lo_c[0] - int(cov[0][0] - occ[0][0]), lo_c[1] - int(cov[0][1] - occ[0][1])],
                             d_.get("faces")))
        if fit_all:
            # a window frame over four cells lies on them either way round, its glass to the street or to the
            # room: turn= or face= says which (face= was passed over here, and the first way taken - a shop
            # front with its glass inside, found only by trying all four turns)
            f_ = str(face).strip().lower() if face else ""
            fits = next((t_ for t_ in fit_all if turn is not None and t_ == turn % 360), None)
            if fits is None and f_:
                fits, key_ = _faced(fit_all, f_)
                if fits is None and key_ is not None:
                    word_ = {"slope_looks_toward": "slope's face", "glass_or_door_side": "glass or door side",
                             "reaches_out": "side it reaches out to",
                             "tall_side": "tall side", "flat_sides": "flat side", "solid_wall_side": "solid wall",
                             "round_side": "round side"}.get(key_, key_[:-7].replace("_", " "))
                    face_missed = (f"face={face!r} was not used: no turn that takes these cells has the part's "
                                   f"{word_} pointing that way - by turn it points "
                                   f"{({t_: fc_.get(key_) for t_, fc_ in fit_all.items()})}")
            if fits is None:
                fits = next(iter(fit_all))
        if fits is None and ways:
            # a part that holds on by fewer cells than it covers (a curved slope's nose, a plate with a lug under
            # one end): the rectangle is taken as the cells the WHOLE part covers
            pick = next((w_ for w_ in ways if turn is not None and w_[0] == turn % 360), None)
            if pick is None and face:
                t_pick, _ = _faced({w_[0]: (w_[2] or {}) for w_ in ways}, face)
                pick = next((w_ for w_ in ways if w_[0] == t_pick), None)
            pick = pick or ways[0]
            out_ = _grid(part, color, pick[1], level, pick[0], step, model, dry_run, on=on, origin=origin, up=up,
                         allow_unjoined=allow_unjoined)
            if isinstance(out_, dict) and "error" not in out_:
                out_["turn"] = pick[0]
                out_["taken_as"] = (f"the cells the whole part covers: its base - the cells it holds on by - is "
                                    f"smaller ({sizes[pick[0]][0]} x {sizes[pick[0]][1]}), and went to cell {pick[1]}")
                others = [w_ for w_ in ways if w_ is not pick]
                if others:
                    out_["other_ways"] = dict(
                        ways=[dict(turn=w_[0], base_cell=w_[1], **({"faces": w_[2]} if w_[2] else {})) for w_ in others],
                        what="turned so, the whole part covers the same cells with its base at the other end: "
                             "turn= (with cell and to) or face= picks one")
            return _j(out_)
        if fits is None:
            hung_ = ""
            try:
                # a part that stands on nothing but one pin hole while its studs take more cells (6157, a car's
                # wheel holder: its holders hang under the plate) - it goes UNDER what it carries (a station's
                # designer asked for it on 2 x 2 cells of a baseplate; round 32)
                s_ = _sess()
                cs_ = s_.connectors(s_._part_name(part))
                up_ = [c_["at"] for c_ in cs_ if c_["what"] == "stud" and c_["axis"][1] < -0.9]
                under_ = [c_ for c_ in cs_ if c_["what"] in ("stud hole", "square socket")]
                if sizes and all(v_ == [1, 1] for v_ in sizes.values()) and len(up_) >= 2 and not under_:
                    hung_ = (f" - {part} holds on by nothing underneath but one pin hole (no stud holes there): it is "
                             f"held by its studs, from above - attach('{part}', onto=[<the plate it goes under>]) "
                             f"hangs it under a chassis or a plate")
            except Exception:
                hung_ = ""
            return _j(dict(error=f"no turn of {part} takes the cells {lo_c} to {hi_c} ({hi_c[0] - lo_c[0] + 1} x "
                                 f"{hi_c[1] - lo_c[1] + 1}): its base takes, by turn, {sizes} cells along i and k" +
                                 (f"; the whole part covers {whole}" if whole != sizes else "") + hung_))
        out_ = _grid(part, color, lo_c, level, fits, step, model, dry_run, on=on, origin=origin, up=up,
                     allow_unjoined=allow_unjoined)
        if isinstance(out_, dict) and "error" not in out_:
            out_["turn"] = fits
            if on:
                try:
                    _on_few_studs(out_, part, color, cell, to, level, fits, step, model, on, origin, up)
                except Exception:
                    pass
            if face_missed:
                out_["face_note"] = face_missed
            if len({json.dumps(fc_, sort_keys=True) for fc_ in fit_all.values()}) > 1:      # (not for a plain brick)
                out_["other_ways"] = dict(
                    ways=[dict(turn=t_, **({"faces": fc_} if fc_ else {})) for t_, fc_ in fit_all.items() if t_ != fits],
                    what="turned so, its base takes the same cells: turn= (with cell and to) or face= picks one")
        return _j(out_)
    out_ = _grid(part, color, cell, level, turn or 0, step, model, dry_run, on=on, origin=origin, up=up, face=face,
                 allow_unjoined=allow_unjoined)
    if on and isinstance(out_, dict) and "error" not in out_:
        try:
            _on_few_studs(out_, part, color, cell, None, level, turn or 0, step, model, on, origin, up)
        except Exception:
            pass
    try:
        occ, cov = out_.get("occupies"), out_.get("covers")
        if occ and cov and (cov[0][0] < occ[0][0] or cov[0][1] < occ[0][1]):
            # the part reaches cells BEFORE the one asked for: said in words, where `covers` alone was read past
            out_["base_is"] = (f"`cell` is the corner of the part's base - the {occ[1][0] - occ[0][0] + 1} x "
                               f"{occ[1][1] - occ[0][1] + 1} cells it holds on by - and the whole part covers "
                               f"{cov[0]} to {cov[1]}: it reaches back past the cell asked for. To place it by the "
                               f"cells the whole part covers: cell=<one corner>, to=<the opposite corner>")
            hits0_ = (out_.get("verdict") or {}).get("collisions") or (out_.get("would") or {}).get("collide_with")
            if hits0_ and cell is not None:
                # ... and where that collides: is it clear with the whole part from the cell asked? (a tram's wheel
                # holders under a 6-wide train base, asked for at its edge row, reached a row past it and into its
                # rim - 8 LDU; its designer gave up the train base for a plate, round 33)
                c2_ = [int(cell[0]) + occ[0][0] - cov[0][0], int(cell[1]) + occ[0][1] - cov[0][1]]
                t_ = _grid(part, color, c2_, level, turn or 0, step, model, True, on=on, origin=origin, up=up, face=face)
                me_ = out_.get("id")
                w_ = (t_.get("would") or {}) if isinstance(t_, dict) and "error" not in t_ else {}
                hits_ = [x_ for x_ in (w_.get("collide_with") or []) if x_.get("part") != me_]
                join_ = {k_: v_ for k_, v_ in (w_.get("join") or {}).items() if k_ != me_}
                if w_ and join_ and not hits_:
                    cov2_ = t_.get("covers") or []
                    out_["clear_by_its_cells"] = dict(
                        cell=c2_, covers=cov2_, joins=join_,
                        what=f"with the whole part from the cell asked - its base at cell={c2_}" +
                             (f" (or cell={cov2_[0]}, to={cov2_[1]}: the cells it covers)" if len(cov2_) == 2 else "") +
                             " - it goes in clear (`joins`: what holds it there)" + (": undo() and place it so" if me_ else ""))
    except Exception:
        pass
    try:
        hits1_ = (out_.get("verdict") or {}).get("collisions") or (out_.get("would") or {}).get("collide_with")
        if hits1_ and turn is None and not face and cell is not None and "error" not in out_:
            # which way round it goes in clear at this cell, or that no way does: a cup's handle 0.9 LDU into its
            # neighbour sent a seaside bookshop's designer to write a loop of dry runs (round 34)
            me_ = out_.get("id")
            took_ = int(round(float(out_.get("turn") or 0))) % 360
            clear_ = []
            for t2_ in (0, 90, 180, 270):
                if t2_ == took_:
                    continue
                r2_ = _grid(part, color, cell, level, t2_, step, model, True, on=on, origin=origin, up=up)
                w2_ = (r2_.get("would") or {}) if isinstance(r2_, dict) and "error" not in r2_ else None
                if not w2_:
                    continue
                if not [x_ for x_ in (w2_.get("collide_with") or []) if x_.get("part") != me_]:
                    clear_.append(dict(turn=t2_, occupies=r2_.get("occupies"),
                                       joins={k_: v_ for k_, v_ in (w2_.get("join") or {}).items() if k_ != me_}))
            out_["other_turns_here"] = (
                dict(clear=clear_, what=("turn=<one of these> places it so" + ("; undo() first" if me_ else "")))
                if clear_ else "none of its other three turns goes in clear at this cell either")
    except Exception:
        pass
    return _j(out_)


def _grid_frame(s, on, origin, model, up=None):
    """The frame of a stud grid that is not the world's: (4x4 taking grid coordinates to the world, a word on
    it for the reply). on: a placed part - its own studs make the grid, whichever way they point; origin: the
    world's grid shifted so that the corner of cell [0, 0] (at level 0) is at that point."""
    F = np.eye(4)
    if not on:
        o = [float(v) for v in origin]
        F[:3, 3] = [o[0], o[1], o[2]] if len(o) == 3 else [o[0], 0.0, o[1]]
        return F, dict(origin=[round(float(v), 2) for v in F[:3, 3]], what="the world's grid, cell [0, 0]'s corner moved there")
    # (a round 1 x 1 plate's open stud is one connector with its collar, a "pin" R10x3 R6x4: "no studs to build
    # on" was said of it, and a cone for a finial had to be attached instead)
    stud_end = lambda c: c["what"] == "pin" and str(c.get("spec", "")).startswith("cyl:M") and \
        str(c.get("spec", "")).replace(" ", "").endswith("R6x4") and c["length"] > 4.0
    rows = [c for c in s.connectors(on, model or None) if (c["what"] == "stud" or stud_end(c))
            and not isinstance(c["i"], str)]
    if not rows:
        raise KeyError(f"{on} has no studs to build on")
    import collections as _c
    faces = _c.Counter(tuple(np.round(c["axis"], 3) + 0.0) for c in rows)
    if up is not None:
        u_ = np.asarray(up, float) / max(np.linalg.norm(up), 1e-9)
        n = np.array(max(faces, key=lambda f_: float(np.asarray(f_) @ u_)), float)
        if float(n @ u_) < 0.7:
            raise KeyError(f"{on} has no studs pointing along up={list(up)}: its studs point {[list(f_) for f_ in faces]}")
    else:
        # the face with most studs; of two alike, the one that is not simply the top (the world's grid has that)
        n = np.array(max(faces, key=lambda f_: (faces[f_], f_[1] > -0.9)), float)
    n = n / np.linalg.norm(n)
    P = np.array([np.asarray(c["at"], float) + n * (c["length"] / 2 - 4.0 if stud_end(c) else -c["length"] / 2)
                  for c in rows if float(np.asarray(c["axis"], float) @ n) > 0.99])   # the studs' bases, on the face
    # the rows the studs stand in: a direction between two neighbours 20 apart
    lat = []
    for i in range(min(len(P), 40)):
        for j in range(len(P)):
            d = P[j] - P[i]
            if abs(np.linalg.norm(d) - 20.0) < 0.3:
                lat.append(d / np.linalg.norm(d))
    if abs(n[1]) < 0.5:
        want_k = np.array([0.0, -1.0, 0.0]) - n * float(np.array([0.0, -1.0, 0.0]) @ n)   # k runs up an upright face
        want_i = np.cross(want_k, n)
    else:
        want_i = np.array([1.0, 0.0, 0.0]) - n * n[0]
    want_i = want_i / max(np.linalg.norm(want_i), 1e-9)
    ex = max(lat, key=lambda d: float(d @ want_i)) if lat else want_i
    ex = ex - n * float(ex @ n)
    ex = ex / np.linalg.norm(ex)
    ez = np.cross(n, ex)
    a, b = P @ ex, P @ ez
    O = P[0] + ex * (float(a.min()) - float(P[0] @ ex) - 10.0) + ez * (float(b.min()) - float(P[0] @ ez) - 10.0)
    F[:3, 0], F[:3, 1], F[:3, 2], F[:3, 3] = ex, -n, ez, O
    r3 = lambda v: [round(float(x), 3) + 0.0 for x in v]
    return F, dict(on=on, i_runs_along=r3(ex), k_runs_along=r3(ez), up_is=r3(n),
                   **({"its_other_stud_faces": [list(f_) for f_ in faces if np.linalg.norm(np.asarray(f_) - n) > 0.1],
                       "choose_a_face": "up=[x, y, z] takes the studs pointing that way"} if len(faces) > 1 else {}),
                   cells=[int(round((float(a.max()) - float(a.min())) / 20)) + 1, int(round((float(b.max()) - float(b.min())) / 20)) + 1],
                   what=f"the studs of {on}: cell [0, 0] is its first stud, level 0 sits on its studs; cells and "
                        f"levels in this reply are counted in that grid, `at` is in the world")


def _grid(part, color, cell, level, turn, step, model, dry_run, probe=True, on="", origin=None, up=None,
          face="", allow_unjoined=False) -> dict:
    """place_on_grid's work, as a dict (probe=False: a dry run without trying the part in the model; it then
    also returns the rotation `R`)."""
    s = _sess()
    if cell is None or len(cell) != 2:
        return (dict(error="cell=[i, k] is needed"))
    turn = float(turn or 0.0) % 360.0
    if abs(turn - round(turn)) < 1e-9:
        turn = int(round(turn)) % 360
    if turn % 90:
        # a part that stands on one stud turns about it freely (a round brick, a flower, a plant): any turn.
        # Others hold on by two studs or more, and a turn off the quarter turns takes them off the grid
        one = _grid(part, color, cell, level, 0, step, model, True, probe=False, on=on, origin=origin, up=up)
        if one.get("error"):
            return one
        occ_ = one.get("occupies") or [[0, 0], [1, 1]]
        if occ_[0] != occ_[1]:
            return dict(error=f"turn is 0, 90, 180 or 270 for {part}: it stands on {occ_[1][0] - occ_[0][0] + 1} x "
                              f"{occ_[1][1] - occ_[0][1] + 1} studs. A part that stands on one stud (a round 1 x 1 "
                              f"brick or plate, a flower, a plant) takes any turn")
    try:
        name = s._part_name(part)
    except KeyError as e:
        return (dict(error=str(e)))
    fl = s.doc().scope.flat(name) if s.doc().scope.file(name) is not None else s.lib.flat(name)
    if fl is None or not len(fl.tris):
        return (dict(error=f"{part} has no geometry"))
    chosen, faced_what = None, ""
    if face:
        # the turn that brings the part's side to the way asked: its side studs, ball, clip - or its slope's
        # face, its glass, its tall side
        want = _face_vector(face)
        if want is None:
            return dict(error="face is one of \"+x\", \"-x\", \"+z\", \"-z\": the way the part's side should point "
                              "(a corner slope's two ways: \"+x-z\" and so on)")
        try:
            lo_, hi_ = fl.bbox()
            h_ = _orientation(s, name, s.doc().scope.file(name) or s.lib.file(name), fl, lo_, hi_, s.connectors(name))
        except Exception:
            h_ = {}
        if h_.get("flat_sides") and len(h_["flat_sides"]) == 1:
            n_ = h_["flat_sides"][0]
            h_["flat_side"] = [(1.0 if n_[0] == "+" else -1.0) if n_[1] == "x" else 0.0, 0.0,
                               (1.0 if n_[0] == "+" else -1.0) if n_[1] == "z" else 0.0]
        for key_, word_ in (("glass_looks", "glass's front"), ("sideways", None), ("slope_faces", "slope's face"),
                            ("glass_or_door_side", "glass or door side"),
                            ("reaches_out", "side it reaches out to"), ("tall_side", "tall side"), ("flat_side", "flat side"),
                            ("wall_side", "solid wall"), ("round_side", "round side")):
            if h_.get(key_):
                v_ = np.asarray(h_[key_]["toward"] if key_ == "sideways" else h_[key_], float)
                faced_what = h_[key_]["what"] if key_ == "sideways" else word_
                best_t = None
                for t_ in (0, 90, 180, 270):
                    a_ = np.radians(t_)
                    R_ = np.array([[np.cos(a_), 0, np.sin(a_)], [0, 1, 0], [-np.sin(a_), 0, np.cos(a_)]])
                    d_ = float((R_ @ v_) @ np.asarray(want, float))
                    if best_t is None or d_ > best_t[0] + 1e-6:
                        best_t = (d_, t_)
                # (a side that looks along a diagonal - a quarter round's bulge - asked straight: the first turn
                # that has it toward the way asked)
                if best_t[0] > 0.9 or (best_t[0] > 0.69 and min(abs(v_[0]), abs(v_[2])) > 0.5):
                    chosen = turn = best_t[1]
                break
    a = np.radians(turn)
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]).round(9)
    P = fl.tris.reshape(-1, 3)
    lo, hi = fl.bbox()
    under = float(hi[1])
    allp = P @ R.T
    # what it stands on. Its lowest plate's worth of geometry, where that reaches the part's box; where it
    # stops short of the box (the overhang of an inverted slope rises away from the foot) the foot ends at
    # the wall that comes right down (a curved slope's low half has no rim at the very bottom, but is foot)
    low8, low2 = P[P[:, 1] >= under - 8.0] @ R.T, P[P[:, 1] >= under - 2.0] @ R.T
    edge = lambda ax, mn: (lambda b8, b2, bb: bb if abs(b8 - bb) <= 2.0 else b2)(
        float(low8[:, ax].min() if mn else low8[:, ax].max()), float(low2[:, ax].min() if mn else low2[:, ax].max()),
        float(allp[:, ax].min() if mn else allp[:, ax].max()))
    x0, z0, x1, z1 = edge(0, True), edge(2, True), edge(0, False), edge(2, False)
    conns = s.connectors(name)
    whole = lambda a0, a1: abs((a1 - a0) / 20 - round((a1 - a0) / 20)) <= 0.05
    by_holes = False
    if not (whole(x0, x1) and whole(z0, z1)):
        # a shape wider than what it stands on (a flower's petals, a dish's rim): the stud holes underneath say
        # which cells it takes
        # (a connector's `at` is the middle of its length: the hole's mouth is half its length further down)
        hs = np.array([c["at"] for c in conns if c["what"] in ("stud hole", "square socket")
                       and abs(c["axis"][1]) > 0.9 and abs(c["at"][1] + c["length"] / 2 - under) <= 1.5],
                      float).reshape(-1, 3)
        if len(hs):
            hw = hs @ R.T
            x0, x1 = float(hw[:, 0].min()) - 10.0, float(hw[:, 0].max()) + 10.0
            z0, z1 = float(hw[:, 2].min()) - 10.0, float(hw[:, 2].max()) + 10.0
            by_holes = True
    if not by_holes:
        # a box of whole studs whose holes underneath are not on its cells' middles: the holes say where it stands
        # (957, the umbrella stand - a round base three studs across on 3 x 2 sockets - was put half a stud off its
        # studs and joined nothing: a beach's planner, round 34. The sets stand it on the 3 x 2)
        hs2 = np.array([c["at"] for c in conns if c["what"] in ("stud hole", "square socket")
                        and abs(c["axis"][1]) > 0.9 and abs(c["at"][1] + c["length"] / 2 - under) <= 1.5],
                       float).reshape(-1, 3)
        if len(hs2) >= 2:
            hw2 = hs2 @ R.T
            offc_ = lambda v, a0: abs((v - a0 - 10.0) / 20.0 - round((v - a0 - 10.0) / 20.0)) > 0.1
            # (every hole off the box's cells, and no stud of its own on them: a 2 x 2's tube between its holes, or
            # a car base's holes for its wheels, leave the box as it is)
            ups_ = np.asarray([c["at"] for c in conns if c["what"] == "stud" and c["axis"][1] < -0.9],
                              float).reshape(-1, 3) @ R.T
            studs_on_box_ = any(not (offc_(u_[0], x0) or offc_(u_[2], z0)) for u_ in ups_)
            if all(offc_(h_[0], x0) or offc_(h_[2], z0) for h_ in hw2) and not studs_on_box_:
                x0, x1 = float(hw2[:, 0].min()) - 10.0, float(hw2[:, 0].max()) + 10.0
                z0, z1 = float(hw2[:, 2].min()) - 10.0, float(hw2[:, 2].max()) + 10.0
                by_holes = True
    # a part that hangs below its own stud holes (a dish dome up: the sockets are up inside, the rim comes down
    # round what it sits on): it stands by those holes, and `level` is where they meet the studs
    hung = 0.0
    low_holes = [c for c in conns if c["what"] in ("stud hole", "square socket") and abs(c["axis"][1]) > 0.9]
    if low_holes and not any(abs(c["at"][1] + c["length"] / 2 - under) <= 1.5 for c in low_holes):
        seat_y = max(c["at"][1] + c["length"] / 2 for c in low_holes)
        hs = np.array([c["at"] for c in low_holes if abs(c["at"][1] + c["length"] / 2 - seat_y) <= 1.5], float).reshape(-1, 3)
        if under - seat_y > 1.5 and len(hs):
            hw = hs @ R.T
            x0, x1 = float(hw[:, 0].min()) - 10.0, float(hw[:, 0].max()) + 10.0
            z0, z1 = float(hw[:, 2].min()) - 10.0, float(hw[:, 2].max()) + 10.0
            by_holes = True
            hung = under - seat_y
            under = seat_y
    one_hole_at = None
    only_hole = False
    if not low_holes and not any(c["what"] in ("stud hole", "square socket") for c in conns):
        # a part held from below by one hole in its middle and nothing else - a dish turned dome up (4740), a
        # radar dish: it sits on a stud by that hole (as LEGO's dishes do on a 1 x 1 round plate's open stud)
        ph_ = [c for c in conns if c["what"] == "pin hole" and abs(c["axis"][1]) > 0.9
               and abs(c["at"][1] + c["length"] / 2 - under) <= 1.5]
        if len(ph_) == 1:
            low_holes, only_hole = ph_, True
    if low_holes:
        # a part that stands on ONE stud hole (a flower, a three-leaved plate, a 1 x 1 round plate) goes by that
        # hole, its mouth on the stud of the cell asked, at any turn: its shape's box is not centred on the hole
        # (five petals put a petal plate half an LDU off its stud; a three-leaved plate turned 30 degrees landed
        # a stud away, on the studs round it, joined to nothing)
        seat_ = max(c["at"][1] + c["length"] / 2 for c in low_holes)
        at_seat = [c for c in low_holes if abs(c["at"][1] + c["length"] / 2 - seat_) <= 1.5]
        if len(at_seat) == 1 and (turn % 90 or by_holes or only_hole or (x1 - x0 <= 21.0 and z1 - z0 <= 21.0)):
            h_ = at_seat[0]
            one_hole_at = R @ np.array([h_["at"][0], 0.0, h_["at"][2]], float)
            x0, x1 = float(one_hole_at[0]) - 10.0, float(one_hole_at[0]) + 10.0
            z0, z1 = float(one_hole_at[2]) - 10.0, float(one_hole_at[2]) + 10.0
            if seat_ < under - 1.5:
                hung = max(hung, under - seat_)
            under = seat_
            by_holes = True
    # (an open stud - a round 1 x 1 plate's - is a pin to the connectors: one pointing up whose tip is the
    # part's top is a stud all the same, or the plate's top_level said 1.5)
    studs_up = any(c["what"] == "stud" and c["axis"][1] < -0.9 for c in conns) or \
        any(c["what"] == "pin" and c["axis"][1] < -0.9 and c["length"] <= 8.0
            and abs(c["at"][1] - c["length"] / 2 - float(lo[1])) <= 0.5 for c in conns)
    top = float(lo[1]) + (4.0 if studs_up else 0.0)        # the face under the studs
    # (by the studs themselves where they say it: what rises over the studs - 6157's wheel pins stand 4 LDU
    # above them - put the face a stud's height too high, top_level said 2.5 for a plate whose face is at 3 and
    # the brick put there went 4 LDU into it, on a farm's tractor)
    faces_ = [c["at"][1] + c["length"] / 2 for c in conns if c["what"] == "stud" and c["axis"][1] < -0.9]
    if faces_ and min(faces_) > top + 0.5:
        top = float(min(faces_))
    thick = under - top
    thin = thick < 6.0 and abs(thick / 8 - round(thick / 8)) > 0.2      # a baseplate: half a plate thick
    at = [20.0 * cell[0] - float(x0), (-8.0 * level - top) if thin else (-8.0 * level - under), 20.0 * cell[1] - float(z0)]
    if not by_holes and turn % 90 == 0:
        # a box a hair short of whole studs - a wedge plate's point stops 1 LDU in (54383 is 59 LDU across) -
        # is taken for whole, and at half its turns its studs stood 1 LDU off the grid: "stud~1.0" and a 0.9
        # LDU collision with the studs under it. Its own studs say where it goes (most of them, by a shift of
        # 2 LDU at most: a jumper's stud half a cell over is meant)
        up_ = np.asarray([c["at"] for c in conns if c["what"] == "stud" and c["axis"][1] < -0.9], float).reshape(-1, 3)
        if len(up_):
            W_ = up_ @ R.T
            for ax_ in (0, 2):
                r_ = (W_[:, ax_] + at[ax_] - 10.0) % 20.0
                r_ = np.round(np.where(r_ >= 10.0, r_ - 20.0, r_), 1)
                vals_, cnt_ = np.unique(r_, return_counts=True)
                d_ = float(vals_[int(np.argmax(cnt_))])
                if 0.05 < abs(d_) <= 2.0:
                    at[ax_] -= d_
    off_grid_ = None
    if by_holes:
        # (set on one stud by the hole in its middle, a 2 x 2 part's own studs stand half a stud off the grid:
        # what goes on it cannot go on a cell - a brick put on 6157 at its cell went into its studs)
        up_ = np.asarray([c["at"] for c in conns if c["what"] == "stud" and c["axis"][1] < -0.9], float).reshape(-1, 3)
        if len(up_) >= 2:
            W_ = up_ @ R.T
            r_ = [float(np.median(np.abs(((W_[:, ax_] + at[ax_] - 10.0) % 20.0 + 10.0) % 20.0 - 10.0))) for ax_ in (0, 2)]
            if max(r_) > 4.0:
                off_grid_ = dict(by_ldu=[round(r_[0], 1), round(r_[1], 1)], what=(
                    "it sits on one stud by the hole in its middle, so its own studs stand half a stud off the grid "
                    "(x, z): what goes on it goes on by attach(part, onto=[its id]) - not on a cell of the grid"))
    # (a round part's many-sided outline reaches a hair past its cells - 20.0005 for a 2 x 2 round brick: a
    # tolerance of a few tenths of an LDU, or it is given a third row and column)
    cells = lambda a0, a1, off: [int(np.floor((a0 + off) / 20 + 0.02)), int(np.ceil((a1 + off) / 20 - 0.02)) - 1]
    oi, ok = cells(x0, x1, at[0]), cells(z0, z1, at[2])
    ci, ck = cells(allp[:, 0].min(), allp[:, 0].max(), at[0]), cells(allp[:, 2].min(), allp[:, 2].max(), at[2])
    out = dict(at=[round(v, 2) for v in at], occupies=[[oi[0], ok[0]], [oi[1], ok[1]]],
               top_level=level if thin else round(level + (under - top) / 8, 2))
    if not thin:
        # a top that is not flat - 87609's four raised studs stand a plate over its other eight, a jumper's or a
        # stepped plate's likewise: top_level is the highest, and tiles laid at it on the lower row joined
        # nothing (an Architecture skyline's base, round 37). Where the studs of each height are:
        ups_ = [c for c in conns if c["what"] == "stud" and c["axis"][1] < -0.9]
        hi_ = {}
        for c in ups_:
            w_ = R @ np.asarray(c["at"], float)
            lv_ = round(level + (under - (c["at"][1] + c["length"] / 2)) / 8, 2)
            ck_ = (int(np.floor((w_[0] + at[0]) / 20)), int(np.floor((w_[2] + at[2]) / 20)))
            hi_[ck_] = max(hi_.get(ck_, lv_), lv_)      # (99206's data keeps a plate's studs under its raised two)
        by_lvl_ = {}
        for ck_, lv_ in hi_.items():
            by_lvl_.setdefault(lv_, []).append(list(ck_))
        if len(by_lvl_) > 1:
            out["studs_at_levels"] = [dict(level=lv_ + 0.0, cells=sorted(cs_)) for lv_, cs_ in
                                      sorted(by_lvl_.items(), reverse=True)]
    if off_grid_:
        out["its_studs_off_the_grid"] = off_grid_
    try:
        t_ = (s.doc().scope.file(name) or s.lib.file(name)).title or ""
    except Exception:
        t_ = ""
    if "Mudguard" in t_ and not thin and (under - top) > 12:
        # (a street block's designer put a 3788 at level L+1 meaning its plate, and its middle stood a level too
        # high, 8 LDU into what was over it - round 32)
        out["mudguard"] = (f"level {level:g} is where its middle stands (on the plates over the wheel holders); its "
                           f"plate with the arches is at level {level + (under - top) / 8 - 1:g} - the sets put a "
                           f"3788 three plates over the top of a 4600 or a 6157 (data/wheel_arches.json): "
                           f"chassis() lays a car's running gear as they do")
    if one_hole_at is not None and (ci != oi or ck != ok):
        # a part on one stud whose rim comes down round it (a dish dome up, 4740): the studs of the cells round
        # that one run into the rim. (A tea house's bowls and a cinema's kettle lid were stacked on studs among
        # others - 0.9 LDU into each, "floating" - and nothing said a dish wants a stud that stands alone.)
        low_ = allp[allp[:, 1] >= under - 4.0 + 0.05]
        if len(low_) and float(np.maximum(np.abs(low_[:, 0] - one_hole_at[0]),
                                          np.abs(low_[:, 2] - one_hole_at[2])).max()) >= 14.0:
            # how many plates up its rim clears the studs round it (measured: a dish 1, a construction helmet
            # 3833 - 6 LDU below its stud - and a fire helmet 3834 - 12 - two; tiles round it clear nothing: a fire
            # station's builder tiled round a helmet on a shelf as told and it still ran into them, round 37)
            n_up_ = max(1, int(math.ceil((max(float(hung), 0.0) + 3.5) / 8.0)))
            how_up_ = {1: "a 1 x 1 round plate 4073, or a jumper's middle stud",
                       2: "two 1 x 1 round plates 4073 stacked",
                       3: "a 1 x 1 round brick 3062b"}.get(n_up_, f"a 1 x 1 round brick 3062b and {n_up_ - 3} round "
                                                                f"plate(s) 4073 on it")
            out["stands_on_one_stud"] = (
                f"it sits on one stud by the hole in its middle, and its rim comes down round that stud"
                f"{f' ({hung:g} LDU below it)' if hung > 1.5 else ''}: the studs of the cells round it run into the rim "
                f"- set it {n_up_} plate{'s' if n_up_ > 1 else ''} up on a stud that stands alone ({how_up_}); "
                f"tiles round it do not clear it. On a round 2 x 2 brick "
                "(3941) or a 2 x 2 plate the sets sink a 1 x 1 round plate 6141 among its four studs, in its "
                "middle - held by the tube under it - and put the dish on that plate's stud: add_part('6141', "
                "at=[the 2 x 2's middle, 8 LDU over its top]), then the dish 8 LDU over that")
    if thin:
        out["baseplate"] = (f"it is {thick:g} LDU thick, not a plate's 8: its TOP face is put at level {level}, so "
                            f"what stands on it goes at level {level} too (its underside is {thick:g} LDU below)")
    if by_holes:
        # it reaches a little past its cells without filling the next ones
        past = max(x0 - float(allp[:, 0].min()), float(allp[:, 0].max()) - x1, z0 - float(allp[:, 2].min()),
                   float(allp[:, 2].max()) - z1)
        if past > 0.5:
            out["reaches_past_its_cells"] = (f"{past:.1f} LDU on its widest side: a part in the next cell at the same "
                                             f"height may collide with it")
        ci, ck = cells(min(x0, float(allp[:, 0].min()) + 5.0), max(x1, float(allp[:, 0].max()) - 5.0), at[0]), \
            cells(min(z0, float(allp[:, 2].min()) + 5.0), max(z1, float(allp[:, 2].max()) - 5.0), at[2])
    if (ci, ck) != (oi, ok):
        out["covers"] = [[ci[0], ck[0]], [ci[1], ck[1]]]
    # how far it reaches past the cells it stands on, each way, in LDU: a chair's back 5 LDU over the next cell
    # was found only from the collisions it made (`covers` is in whole cells, and only where the reach takes a
    # cell). (Its stud holes' cells for a part wider than what it stands on: the bamboo's leaves, 39 LDU one way
    # and 28 to each side, were said by their widest side only)
    reach_ = {"-x": x0 - float(allp[:, 0].min()), "+x": float(allp[:, 0].max()) - x1,
              "-z": z0 - float(allp[:, 2].min()), "+z": float(allp[:, 2].max()) - z1}
    reach_ = {k_: round(v_, 1) for k_, v_ in reach_.items() if v_ > 0.5}
    if reach_:
        out["reaches_past_its_base"] = reach_
    if hung > 1.5:
        # what of it comes down below the studs it sits on, and over which cells (a plate with a pin hole under
        # it, a dish's rim): `occupies` is only where its stud holes are - a designer read a 1 x 2 footprint for
        # a 2 x 2 plate, put it on a deck and had the hole's block inside the deck
        lowp = allp[allp[:, 1] > under + 0.5]
        if len(lowp):
            li = cells(float(lowp[:, 0].min()) + 0.5, float(lowp[:, 0].max()) - 0.5, at[0])
            lk = cells(float(lowp[:, 2].min()) + 0.5, float(lowp[:, 2].max()) - 0.5, at[2])
            out["hangs_below"] = dict(
                ldu=round(hung, 1), levels=round(hung / 8, 2), over_cells=[[li[0], lk[0]], [li[1], lk[1]]],
                what=(f"part of it comes down {hung:g} LDU below the studs it sits on, over the cells given: what it "
                      f"stands on has to leave that room free (an edge, a gap, a hole in the deck) - `occupies` is "
                      f"only where its own stud holes are"))
    # which way it faces after the turn, for the parts where that matters (in the world's axes)
    try:
        hints = _orientation(s, name, s.doc().scope.file(name) or s.lib.file(name), fl, lo, hi, conns)
    except Exception:
        hints = {}
    faces = {}
    comp = lambda v: (lambda w: ("+" if w[int(np.argmax(np.abs(w)))] > 0 else "-") + "xyz"[int(np.argmax(np.abs(w)))])(R @ np.asarray(v, float))
    if hints.get("glass_looks"):
        faces["glass_looks_toward"] = comp(hints["glass_looks"])       # (a windscreen's front: face= goes by it)
    if hints.get("slope_faces"):
        w_ = R @ np.asarray(hints["slope_faces"], float)
        if min(abs(w_[0]), abs(w_[2])) >= 0.5 * max(abs(w_[0]), abs(w_[2])) > 0.1:
            # a corner slope looks two ways (its two slanted faces, or the two sides of its valley): both, x
            # first - "+x-z" (one axis only could not tell its four turns apart)
            faces["slope_looks_toward"] = ("+" if w_[0] > 0 else "-") + "x" + ("+" if w_[2] > 0 else "-") + "z"
        else:
            faces["slope_looks_toward"] = comp(hints["slope_faces"])
    if hints.get("tall_side"):
        faces["tall_side"] = comp(hints["tall_side"])
    if hints.get("reaches_out"):
        faces["reaches_out"] = comp(hints["reaches_out"])
    if hints.get("closed_sides"):
        faces["closed_sides"] = sorted(comp([(1.0 if n_[0] == "+" else -1.0) if n_[1] == "x" else 0.0, 0.0,
                                             (1.0 if n_[0] == "+" else -1.0) if n_[1] == "z" else 0.0])
                                       for n_ in hints["closed_sides"])
    if hints.get("flat_sides"):
        # (the straight side of a half cylinder, a half cone, a quarter round: the round or cut side is opposite)
        faces["flat_sides"] = sorted(comp([(1.0 if n_[0] == "+" else -1.0) if n_[1] == "x" else 0.0, 0.0,
                                           (1.0 if n_[0] == "+" else -1.0) if n_[1] == "z" else 0.0])
                                     for n_ in hints["flat_sides"])
    if hints.get("glass_or_door_side"):
        faces["glass_or_door_side"] = comp(hints["glass_or_door_side"])
    if hints.get("wall_side"):
        faces["solid_wall_side"] = comp(hints["wall_side"])
    if hints.get("round_side"):
        w_ = R @ np.asarray(hints["round_side"], float)
        if min(abs(w_[0]), abs(w_[2])) > 0.5:
            faces["round_side"] = ("+" if w_[0] > 0 else "-") + "x" + ("+" if w_[2] > 0 else "-") + "z"
        else:
            faces["round_side"] = comp(hints["round_side"])
    if hints.get("sideways"):
        faces[hints["sideways"]["what"].replace(" ", "_") + "_toward"] = comp(hints["sideways"]["toward"])
    if faces:
        out["faces"] = faces
    if face and chosen is not None:
        out["turn"] = chosen
        out["faced"] = f"turned {chosen} so that its {faced_what} point{'s' if not faced_what.endswith('s') else ''} {face}"
    elif face and _same_half_round(fl):
        out["face_note"] = (f"face={face!r} changes nothing: this part is the same turned half round (what is on one "
                            f"side of it is on the other too) - turn= 0 or 90 sets which way it lies")
    elif face:
        out["face_note"] = (f"face={face!r} was not used: this part has no side this tool can name (side studs, a ball, a "
                            f"clip, a slope's face, glass, a flat side) - turn= sets it")
    # a foot that is not a full rectangle (a wedge plate, a round corner): which of its cells it really has
    tr = fl.tris @ R.T                          # seen from above (a brick's underside is hollow)
    if len(tr) and (oi[1] - oi[0] + 1) * (ok[1] - ok[0] + 1) <= 400 and not by_holes:
        A, B, C = tr[:, 0, [0, 2]], tr[:, 1, [0, 2]], tr[:, 2, [0, 2]]

        def inside(px, pz):
            p = np.array([px, pz])
            d1 = (p[0] - B[:, 0]) * (A[:, 1] - B[:, 1]) - (A[:, 0] - B[:, 0]) * (p[1] - B[:, 1])
            d2 = (p[0] - C[:, 0]) * (B[:, 1] - C[:, 1]) - (B[:, 0] - C[:, 0]) * (p[1] - C[:, 1])
            d3 = (p[0] - A[:, 0]) * (C[:, 1] - A[:, 1]) - (C[:, 0] - A[:, 0]) * (p[1] - A[:, 1])
            neg = (d1 < 0) | (d2 < 0) | (d3 < 0)
            pos = (d1 > 0) | (d2 > 0) | (d3 > 0)
            return bool((~(neg & pos)).any())
        rows_ = ["".join("#" if inside(20.0 * i + 10 - at[0], 20.0 * k + 10 - at[2]) else "." for i in range(oi[0], oi[1] + 1))
                 for k in range(ok[0], ok[1] + 1)]
        if any("." in r_ for r_ in rows_):
            out["shape"] = dict(rows=rows_, legend="its foot cell by cell: rows run k from occupies[0][1], columns i "
                                                   "from occupies[0][0]; # filled, . empty")
    if not (whole(x0, x1) and whole(z0, z1)):
        out["note"] = "its base does not end on stud lines: check the joints, or use attach()"
    if on or origin:
        # another grid than the world's: the pose worked out above, carried into it
        try:
            F, word = _grid_frame(s, on, origin, model, up)
        except (KeyError, ValueError, IndexError, TypeError) as e:
            return dict(error=str(e))
        M_ = np.eye(4)
        M_[:3, :3], M_[:3, 3] = R, at
        M_ = F @ M_
        R, at = M_[:3, :3], [float(v) for v in M_[:3, 3]]
        out["at"] = [round(v, 2) + 0.0 for v in at]
        out["grid"] = word
    if dry_run:
        out["dry_run"] = "nothing was placed"
        out["R"] = R
        if not probe:
            return out
        # ... but say what it would join and run into there: the part is put in for a moment (no undo step)
        try:
            n0 = s._n
            m_ = np.eye(4)
            m_[:3, :3], m_[:3, 3] = R, at
            rid = s._add_raw(name, s._color(color), m_, model or None, None)
            try:
                v = s.verdict(rid, model or None, scene=False)
            finally:
                mdl_ = s.model(model or None)
                mdl_.refs = [r_ for r_ in mdl_.refs if r_.id != rid]
                s._n = n0
                s._doc_cache = None
            fix = lambda x: "this part" if x == rid else x
            if v.get("never_made_in"):
                out["never_made_in"] = v["never_made_in"]
            out["would"] = dict(join={k_: v_ for k_, v_ in (v.get("joined") or {}).items()},
                                collide_with=[dict(part=fix(c_["b"]) if c_["a"] == rid else fix(c_["a"]), depth=c_.get("depth"),
                                                   **({"why": c_["why"].replace(rid, "this part")} if c_.get("why") else {}))
                                              for c_ in v.get("collisions", [])][:8])
        except Exception:
            pass
        if out.get("stands_on_one_stud") and not (out.get("would") or {}).get("collide_with"):
            out.pop("stands_on_one_stud")           # (said where its rim runs into something)
        out.pop("R", None)
        # (the turn too, as add_part(rot=) takes it: a designer's first pass at a tank read `rot` off dry runs
        # and placed nothing)
        out["rot"] = [round(float(v), 6) + 0.0 for v in np.asarray(R, float).ravel()]
        return (out)
    if allow_unjoined:
        out["allow_unjoined"] = True
    if _BATCH is not None:
        rid = s.add(part, color, at=at, rot=[float(v) for v in R.ravel()], step=step or None, model=model or None)
        _renumbered_note(s, part, out)
        # (inside place_many: no verdict for each part - one check for them all at the end)
        _BATCH.append(rid)
        return dict(id=rid, rev=s.rev, **out)
    rev0, n0, undo_len, redo0 = s.rev, s._n, len(s._undo), list(s._redo)
    rid = s.add(part, color, at=at, rot=[float(v) for v in R.ravel()], step=step or None, model=model or None)
    _renumbered_note(s, part, out)
    v = s.verdict(rid, model or None, scene=True)
    if not v.get("joined") and len(s.model(model or None).refs) > 1:
        # (joined to nothing by the cell, half a cell from a stud where cells meet: onto that stud)
        got_ = _onto_stud_between(s, model, rid)
        if got_:
            v = s.verdict(rid, model or None, scene=True)
            m_ = np.asarray(s.find(rid, model or None).m, float)
            out["at"] = [round(float(x), 2) + 0.0 for x in m_[:3, 3]]
            out["onto_the_stud_between_cells"] = dict(
                got_, what=f"no cell is on the stud of {got_['of']} ({got_['part']}) it was meant for - it stands where "
                           f"cells meet (a middle stud, a jumper's): moved by {got_['by']} onto it")
            out.pop("hint", None)
    if out.get("stands_on_one_stud") and not v.get("collisions"):
        out.pop("stands_on_one_stud")
    others = len(s.model(model or None).refs) > 1
    if others and not v.get("joined") and not allow_unjoined and \
            not (v.get("collisions") or v.get("misaligned")) and \
            not str(v.get("not_joined_yet", "")).startswith("its holes are in line"):
        # (a part that would join nothing is not put down: it would rest on a smooth top or float where no stud
        # holds it. On the table beside the rest, or with its holes in line for a later pin, is how a build goes.)
        _oth, lowest, under = _loose_rest(s, model, rid)
        if under is not None and not lowest:
            # (a part resting on the smooth top of another with no stud under it - the impossible construction;
            # a part floating in the air or off the studs is still placed with its note/warning, as before, and
            # check() reports it loose)
            extra = _refusal_hints(s, model, rid, part, color, cell, level, turn, step, on, origin, up)
            _rollback_add(s, model, rid, rev0, n0, undo_len, redo0)
            where_ = f"it would rest on the smooth top of {under} with no stud under it"
            return dict(error=(f"refused: {part} would join nothing - {where_}. Seat it on a stud with seats()/"
                               f"attach(), or lay a studded part under it; for a part meant to lie loose, pass "
                               f"allow_unjoined=True."),
                        part=part, at=out.get("at"), occupies=out.get("occupies"),
                        under=under, **extra, verdict=v)
    if others and not v.get("joined") and str(v.get("not_joined_yet", "")).startswith("its holes are in line"):
        out["note"] = v["not_joined_yet"]           # (put there to be pinned: no stud holds it, a pin will)
    elif others and not v.get("joined"):
        # put where nothing holds it (the cell is off the part below, or that part has no stud there: a wedge's
        # cut corner, a slope's face): said at once, not left for check() to find as a loose piece. Two ways
        # of joining nothing are how a build goes, and get a line, not an alarm: the next plate of a floor
        # laid beside the first (what goes across will tie them), and a part laid on smooth tiles (a tipper's
        # bed lies on its chassis like that)
        lowest, under = False, None
        try:
            # the box of each placed part or submodel, from the boxes kept for the state of the model (one pass:
            # an extent() call per part walked the whole model each time - 5 s a placement at 1600 parts)
            _i, owners_, lo_, hi_ = s._boxes(s._model_name(model) if model else s.main)
            box_: dict = {}
            for o_, a_, b_ in zip(owners_, lo_, hi_):
                if not (np.isfinite(a_).all() and np.isfinite(b_).all()):
                    continue
                t_ = o_.split(".")[0]
                if t_ in box_:
                    box_[t_] = (np.minimum(box_[t_][0], a_), np.maximum(box_[t_][1], b_))
                else:
                    box_[t_] = (a_, b_)
            me_lo, me_hi = box_[rid]
            lowest = True
            for r_ in s.model(model or None).refs:
                if r_.id == rid or r_.id not in box_:
                    continue
                o_lo, o_hi = box_[r_.id]
                if o_hi[1] > me_hi[1] + 0.5:
                    lowest = False
                if under is None and abs(me_hi[1] - o_lo[1]) <= 1.0 and \
                        min(me_hi[0], o_hi[0]) - max(me_lo[0], o_lo[0]) >= 2.0 and \
                        min(me_hi[2], o_hi[2]) - max(me_lo[2], o_lo[2]) >= 2.0:
                    under = r_.id
        except Exception:
            lowest, under = False, None
        if lowest:
            out["note"] = ("it joins nothing yet: it lies at the bottom beside what is there - whatever is laid "
                           "across the two will tie them")
        elif under:
            out["note"] = (f"it joins nothing: it lies on the smooth top of {under}, held by nothing (right for "
                           f"something that is to lift off, like a tipper's bed; to fix it there it needs studs "
                           f"under it)")
        else:
            out["warning"] = (f"it joins nothing here: no stud under cell {list(cell)} at level {level}, and none of "
                              f"its own under anything (plan({level - 1}) shows what the layer below offers; "
                              f"dry_run=True tries a cell without placing). undo() takes it back")
            try:
                near_ = _stud_between_cells(s, model, rid, box_)
            except Exception:
                near_ = None
            if near_:
                # (a round brick put on the middle stud of an 18674 at a cell of it lay on the tile's smooth top,
                # half a cell off that stud, "joins nothing": the stud stands where four cells meet, which no cell
                # names - attach() seats it there; skyscraper, round 31)
                out["stud_between_cells"] = dict(
                    of=near_[0], part=near_[1], at=near_[2], ldu_off=near_[3],
                    what=f"a stud of {near_[0]} ({near_[1]}) stands {near_[3]:g} LDU off, where cells meet (a middle "
                         f"stud, a jumper's) - no cell is on it: undo(), then attach({part!r}, {color!r}, "
                         f"onto=[{near_[0]!r}]) seats it on that stud")
            else:
                try:
                    from .scene import plate_under_a_hollow
                    under_ = plate_under_a_hollow(s, rid, model)
                except Exception:
                    under_ = None
                if under_:
                    out["a_plate_under"] = under_
                else:
                    try:
                        fit_ = _a_hole_on_a_stud(s, part, color, cell, level, turn, step, model, rid, on, origin, up)
                    except Exception:
                        fit_ = None
                    if fit_:
                        out["a_hole_on_a_stud"] = fit_
    return (dict(id=rid, rev=s.rev, **out, verdict=v))


def _a_hole_on_a_stud(s, part, color, cell, level, turn, step, model, rid, on, origin, up):
    """A part placed by the corner of its base that joins nothing, whose holes are off the free studs near it: the
    cell= that puts one of its holes on one of them, tried (leaves 2417 on a round pot: their hole is three cells
    in from the corner of their base - a lifeguard station's designer met "joined to nothing", round 34)."""
    holes = [r_ for r_ in s.connectors(rid, model or None)
             if r_.get("what") in ("stud hole", "square socket", "socket", "axle hole", "pin hole")
             and abs(abs(float(r_["axis"][1])) - 1.0) < 0.01]
    if not holes or len(holes) > 24 or cell is None:
        return None
    hc = sorted({(int(np.floor(float(r_["at"][0]) / 20.0)), int(np.floor(float(r_["at"][2]) / 20.0))) for r_ in holes})
    from .scene import Ground
    free_ = Ground(s, model or None).free_studs.get(int(level), set())
    # (the hole nearest the part's own origin first - a plant's middle hole, not a leaf tip's - then the nearest
    # stud to it)
    try:
        o_ = np.asarray(s.find(rid, model or None).m, float)[:3, 3]
        oc_ = (float(o_[0]) / 20.0 - 0.5, float(o_[2]) / 20.0 - 0.5)
    except Exception:
        oc_ = (float(cell[0]), float(cell[1]))
    cands = sorted((round(abs(hi - oc_[0]) + abs(hk - oc_[1])), abs(fi - hi) + abs(fk - hk),
                    (int(cell[0]) + fi - hi, int(cell[1]) + fk - hk), (hi, hk), (fi, fk))
                   for (hi, hk) in hc for (fi, fk) in free_ if abs(fi - hi) <= 5 and abs(fk - hk) <= 5)
    tried = set()
    for _o, _d, c2, h_, f_ in cands:
        if c2 in tried or c2 == (int(cell[0]), int(cell[1])):
            continue
        tried.add(c2)
        if len(tried) > 12:
            break
        t_ = _grid(part, color, list(c2), level, turn or 0, step, model, True, on=on, origin=origin, up=up)
        w_ = (t_.get("would") or {}) if isinstance(t_, dict) and "error" not in t_ else {}
        join_ = {k_: v_ for k_, v_ in (w_.get("join") or {}).items() if k_ != rid}
        if join_ and not [x_ for x_ in (w_.get("collide_with") or []) if x_.get("part") != rid]:
            return dict(cell=list(c2), joins=join_,
                        what=f"`cell` is the corner of its base; its hole over cell {list(h_)} goes on the free stud "
                             f"of cell {list(f_)} with cell={list(c2)} (tried: it joins `joins` there, clear) - "
                             f"undo() and place it so")
    return dict(holes_over=[list(c_) for c_ in hc],
                what="`cell` is the corner of its base, and these are the cells its holes are over here: none of them "
                     "comes on a free stud near it clear of the rest")


def _refusal_hints(s, model, rid, part, color, cell, level, turn, step, on, origin, up, box_=None) -> dict:
    """Actionable hints for a refused unjoined placement: the part it rests on and the studs its holes miss
    (`under_them`), a plate that would fill a hollow (`a_plate_under`), a stud where cells meet, or the cell
    that puts one of its holes on a free stud."""
    extra = {}
    try:
        from .scene import studs_of_what_is_under
        u_ = studs_of_what_is_under(s, rid, model)
        if u_:
            extra["under_them"] = u_
    except Exception:
        pass
    try:
        from .scene import plate_under_a_hollow
        p_ = plate_under_a_hollow(s, rid, model)
        if p_:
            extra["a_plate_under"] = p_
    except Exception:
        pass
    try:
        box_ = box_ or _top_boxes(s, model)
        near_ = _stud_between_cells(s, model, rid, box_)
        if near_:
            extra["stud_between_cells"] = dict(
                of=near_[0], part=near_[1], at=near_[2], ldu_off=near_[3],
                what=(f"a stud of {near_[0]} ({near_[1]}) stands {near_[3]:g} LDU off, where cells meet (a middle "
                      f"stud, a jumper's) - no cell is on it: attach({part!r}, {color!r}, onto=[{near_[0]!r}]) "
                      f"seats it there"))
    except Exception:
        pass
    if "stud_between_cells" not in extra:
        try:
            fit_ = _a_hole_on_a_stud(s, part, color, cell, level, turn, step, model, rid, on, origin, up)
            if fit_:
                extra["a_hole_on_a_stud"] = fit_
        except Exception:
            pass
    return extra


def _loose_rest(s, model, rid, box_=None):
    """(others, lowest, under) for a part `rid` that joined nothing: whether the model has other parts; whether
    it lies at the model's bottom (on the table); the part whose top it rests flush on (None: none)."""
    model_ = s.model(model or None)
    others = len(model_.refs) > 1
    if not others:
        return others, True, None
    try:
        box_ = box_ or _top_boxes(s, model)
        if rid not in box_:
            return others, False, None
        me_lo, me_hi = box_[rid]
        lowest, under = True, None
        for r_ in model_.refs:
            if r_.id == rid or r_.id not in box_:
                continue
            o_lo, o_hi = box_[r_.id]
            if o_hi[1] > me_hi[1] + 0.5:
                lowest = False
            # (resting on another part's top face: its bottom at the other's topmost extent, or up to the 4 LDU
            # a top stud rises above the face - a part floating above its studs has its bottom higher than that
            # and is not "resting")
            if under is None and -1.0 <= me_hi[1] - o_lo[1] <= 4.5 and \
                    min(me_hi[0], o_hi[0]) - max(me_lo[0], o_lo[0]) >= 2.0 and \
                    min(me_hi[2], o_hi[2]) - max(me_lo[2], o_lo[2]) >= 2.0:
                under = r_.id
        return others, lowest, under
    except Exception:
        return others, False, None


def _rollback_add(s, model, rid, rev0, n0, undo_len, redo0):
    """Take back the part just added by s.add() as if it never was: no revision, no undo step."""
    try:
        mdl = s.model(model or None)
        mdl.refs = [r_ for r_ in mdl.refs if r_.id != rid]
        s._n = n0
        while len(s._undo) > max(0, int(undo_len)):
            s._undo.pop()
        s.rev = rev0
        s._redo = list(redo0 or [])
        s._doc_cache = None
    except Exception:
        pass


def _top_boxes(s, model) -> dict:
    """The box of each placed part or submodel of the model, by its id (from the boxes kept for the model)."""
    _i, owners_, lo_, hi_ = s._boxes(s._model_name(model) if model else s.main)
    box_: dict = {}
    for o_, a_, b_ in zip(owners_, lo_, hi_):
        if not (np.isfinite(a_).all() and np.isfinite(b_).all()):
            continue
        t_ = o_.split(".")[0]
        box_[t_] = (np.minimum(box_[t_][0], a_), np.maximum(box_[t_][1], b_)) if t_ in box_ else (a_, b_)
    return box_


def _onto_stud_between(s, model, rid, box_=None) -> dict | None:
    """Part `rid`, put by a cell and joined to nothing there, moved half a cell onto a free stud that stands where
    cells meet - a jumper's middle stud, the top of a 2 x 2 lamp post, an 18674's: no cell names such a stud, and
    what was put "on" it lay half a cell off, 0.9 LDU into it (round 32: a street block's lamp head, a museum's
    gem and crown). Kept where it joins there and runs into nothing; {of, part, by} - or None, left as it was."""
    try:
        box_ = box_ or _top_boxes(s, model)
        near_ = _stud_between_cells(s, model, rid, box_)
    except Exception:
        return None
    if not near_:
        return None
    ref = s.find(rid, model or None)
    p0 = np.asarray(ref.m, float)[:3, 3].copy()
    me_lo, me_hi = box_[rid]
    mid = (np.asarray(me_lo, float) + np.asarray(me_hi, float)) / 2
    want = np.array([near_[2][0] - mid[0], near_[2][2] - mid[2]])
    offs = [(dx, dz) for dx in (-10.0, 0.0, 10.0) for dz in (-10.0, 0.0, 10.0) if dx or dz]
    offs.sort(key=lambda o: float(np.hypot(o[0] - want[0], o[1] - want[1])))
    offs = offs[:4]
    # (first the shifts that bring one of its own upright connectors near its underside - a hole, a peg - over
    # the stud: a gem put by its cell stood 6 LDU off the cell's middle, and no half cell reached the stud)
    try:
        aim = []
        for c_ in s.connectors(rid, model or None):
            if abs(float(c_["axis"][1])) > 0.9 and me_hi[1] - 12.0 <= float(c_["at"][1]) <= me_hi[1] + 1.0:
                d_ = (round(near_[2][0] - float(c_["at"][0]), 2), round(near_[2][2] - float(c_["at"][2]), 2))
                if float(np.hypot(*d_)) <= 20.0 and d_ not in aim:
                    aim.append(d_)
        aim.sort(key=lambda d_: float(np.hypot(*d_)))
        offs = aim[:3] + [o for o in offs if o not in aim]
    except Exception:
        pass
    # (and up or down a little: a gem's peg goes into the hollow stud, its base on the stud's top - 4 LDU over
    # the plate it was put on)
    for dy in (0.0, -4.0, 4.0, -2.0, 2.0):
        for dx, dz in offs[:6]:
            ref.m[:3, 3] = p0 + np.array([dx, dy, dz])
            s._doc_cache = None
            try:
                v_ = s.verdict(rid, model or None)
            except Exception:
                continue
            if v_.get("joined") and not v_.get("collisions") and near_[0] in v_["joined"]:
                return dict(of=near_[0], part=near_[1], by=[dx, dy, dz])
    ref.m[:3, 3] = p0
    s._doc_cache = None
    return None


def _stud_between_cells(s, model, rid, box_):
    """The nearest stud standing up off the grid of cells (on a cell's edge or corner: an 18674's middle stud, a
    jumper's) on top of a part below part `rid`, within half a cell of its base: (id, part, [x, y, z], LDU off
    its middle), or None."""
    me_lo, me_hi = box_[rid]
    mid = (np.asarray(me_lo, float) + np.asarray(me_hi, float)) / 2
    best = None
    for r_ in s.model(model or None).refs:
        if r_.id == rid or r_.id not in box_:
            continue
        o_lo, o_hi = box_[r_.id]
        if not (me_hi[1] - 4.5 <= o_lo[1] <= me_hi[1] + 0.5):
            continue
        if min(me_hi[0] + 10, o_hi[0]) - max(me_lo[0] - 10, o_lo[0]) <= 0 or \
                min(me_hi[2] + 10, o_hi[2]) - max(me_lo[2] - 10, o_lo[2]) <= 0:
            continue
        for c_ in s.connectors(r_.id, model or None):
            if c_["what"] != "stud" or c_["axis"][1] > -0.9:
                continue
            x_, y_, z_ = c_["at"]
            if abs((y_ - c_["length"] / 2) - (me_hi[1] - 4.0)) > 1.5:
                continue                                 # (its top is not where this part's underside is)
            on_ = lambda v_: abs(((v_ - 10.0) % 20.0 + 10.0) % 20.0 - 10.0) > 4.0
            if not (on_(x_) or on_(z_)):
                continue                                 # (on a cell: the cell given would have been on it)
            if not (me_lo[0] - 10 <= x_ <= me_hi[0] + 10 and me_lo[2] - 10 <= z_ <= me_hi[2] + 10):
                continue
            d_ = float(np.hypot(x_ - mid[0], z_ - mid[2]))
            if best is None or d_ < best[3]:
                best = (r_.id, s.find(r_.id).name.removesuffix(".dat"), [round(float(v), 1) for v in c_["at"]],
                        round(d_, 1))
    return best


def _figure_colours(s, names, hips_given, never, asked=None) -> dict | None:
    """For each colour a figure is given whose parts include one never made in it: the colours all of those parts
    came in, the commonest first - a torso's colour is its arms' too (973, 3818, 3819: their lists are not the
    same), the legs' the hips' unless hips= is given. A site planner turned torsos white one by one until it had
    the lists crossed by hand (round 33). asked: {part: the colour it was given} - `nearest`, for each role, the
    one of those colours nearest it (a torso asked in Medium_Azure: Dark_Azure for the torso alone, its arms were
    never made so - the figure's is the one all three came in; round 35)."""
    from .catalog import Catalog
    cat = s.__dict__.get("_cat")
    if cat is None:
        cat = s.__dict__["_cat"] = Catalog(s.lib)
    stem = lambda n: str(n)[:-4] if str(n).lower().endswith(".dat") else str(n)
    never = {stem(x) for x in never}
    use = json.loads((Path(__file__).parent / "data" / "colour_use.json").read_text(encoding="utf-8"))
    roles = dict(torso=[names["torso"], names["arm_r"], names["arm_l"]],
                 legs=[p_ for p_ in (names["leg_r"], names["leg_l"]) if p_] + ([] if hips_given else [names["hips"]]),
                 hips=[names["hips"]] if hips_given else [], hands=[names["hand"]], head=[names["head"]],
                 headgear_color=[names["gear"]] if names.get("gear") else [],
                 neck_color=[names["neck"]] if names.get("neck") else [])
    asked = {stem(k): v for k, v in (asked or {}).items()}
    out, near = {}, {}
    for role, parts in roles.items():
        parts = [stem(p) for p in parts]
        if not parts or not never & set(parts):
            continue
        made = [cat.colours_of(p) or {} for p in parts]
        common = set(made[0]).intersection(*made[1:]) if made else set()
        # (in the order colours(part="973,3818,3819") gives them: the fewest sets of the parts, then how much the
        # colour is used - a figure's legs are listed apart in a set or two each, all alike)
        best = sorted(common, key=lambda c: -(min(m_.get(c, 0) for m_ in made) * 10 ** 9 + use.get(str(c), 0)))[:12]
        out[role] = [s.lib.colours.name(c) for c in best]
        a_ = next((asked[p] for p in parts if p in asked), None)
        if a_ is not None and common:
            try:
                n_ = s._nearest_made(s._color(a_), common)
            except Exception:
                n_ = None
            if n_ is not None:
                near[role] = s.lib.colours.name(n_)
    if not out:
        return None
    return dict(out, **({"nearest": near} if near else {}),
                what="the colours all the parts that take it were made in, the commonest first (a torso's colour "
                     "is its arms' too; the legs' the hips' unless hips= is given)"
                     + ("; `nearest`: the one of them nearest the colour asked" if near else ""))


def _nudge_figure(s, ids, model, ask, near: int, arms_hang: bool, sitting: bool):
    """A figure just stood on its cells that runs into something round it - its arm in a wall a stud away, its
    hand in a container: the nearest cells within `near` studs where it stands clear (its feet still on studs),
    the whole figure moved there. {by: the move (LDU), what: said} or None (clear as it is, or nowhere clear)."""
    inside = set(ids.values())
    legs = {ids[k] for k in ("hips", "leg_right", "leg_left") if ids.get(k)}
    # what of it counts: all but its legs (their feet in floor tiles are said as feet_into) - and not its arms
    # when they are posed by arms= (the pose then takes care of them)
    body = [v for k, v in ids.items() if v and v not in legs and (arms_hang or k not in (
        "arm_right", "arm_left", "hand_right", "hand_left"))]

    def bumps():
        v = ask(list(ids.values()))
        return [c for c in v.get("collisions", []) if (c["a"] in inside) != (c["b"] in inside)
                and ({c["a"], c["b"]} & set(body))], v

    hit, v0 = bumps()
    if not hit:
        return None
    stood = {k for k in (v0.get("joined") or {}) if k not in inside}
    if not stood:
        return None                                   # (on nothing: nowhere to say it stands clear)
    refs = {x: s.find(x, model or None) for x in inside}
    M0 = {x: r.m.copy() for x, r in refs.items()}
    c0 = np.mean([M0[x][:3, 3] for x in inside], 0)
    pts = [np.asarray(c["at"], float) for c in hit if c.get("at") is not None]
    away = (c0 - np.mean(pts, 0)) if pts else np.zeros(3)
    away[1] = 0.0
    cand = [(di, dk) for di in range(-near, near + 1) for dk in range(-near, near + 1) if (di, dk) != (0, 0)]
    cand.sort(key=lambda d: (d[0] ** 2 + d[1] ** 2, -(d[0] * away[0] + d[1] * away[2])))
    names_ = sorted({c["b"] if c["a"] in inside else c["a"] for c in hit})[:3]

    def put(d):
        for x, r in refs.items():
            M = M0[x].copy()
            M[:3, 3] = M[:3, 3] + d
            r.m = M
        s._doc_cache = None
    for di, dk in cand:
        d = np.array([20.0 * di, 0.0, 20.0 * dk])
        put(d)
        h_, v_ = bumps()
        if h_:
            continue
        if not {k for k in (v_.get("joined") or {}) if k not in inside}:
            continue
        side_ = ", ".join(x for x in ((f"{abs(di)} stud{'s' if abs(di) > 1 else ''} to {'+' if di > 0 else '-'}x"
                                       if di else ""),
                                      (f"{abs(dk)} stud{'s' if abs(dk) > 1 else ''} to {'+' if dk > 0 else '-'}z"
                                       if dk else "")) if x)
        return dict(by=[float(v) for v in d],
                    what=f"where asked it ran into {', '.join(names_)}: it stands {side_}, the nearest place clear of "
                         f"it (near=0 keeps it where asked)")
    put(np.zeros(3))
    return None


def _seat_headgear(s, ids, gear, R, model, ask=None):
    """A hat put where hair goes that sits there on the head by nothing, or in it - a crown, a fez, whose grip is
    higher or lower than hair's (castle, round 31: a crown stood loose on the king's head; put on with attach()
    it sat): seated on the head by its own connectors instead, upright and facing as the figure faces. Left
    where it was when no seat on the head is clear."""
    hid, head = ids["headgear"], ids["head"]
    ask = ask or (lambda x: s.verdict(x, model or None))
    try:
        v0 = ask([hid])
        if head in (v0.get("joined") or {}) and not v0.get("collisions"):
            return
        mdl = s.model(model or None)
        ref = s.find(hid, model or None)
        k = next(i for i, r_ in enumerate(mdl.refs) if r_ is ref)
        M0 = np.asarray(ref.m, float).copy()
        mdl.refs.pop(k)                                 # (looked for without itself in the way)
        s._doc_cache = None
        try:
            cands = s.seats(gear, onto=[head], model=model or None, limit=12, budget=5.0)
        finally:
            # (into the model as it is now: seats() may have put the models back as they were while the hat was
            # out of them, and the hat put into the list it was taken from was lost - a police hat that ran into
            # a column was gone from the figure, its id still in the reply; round 32's museum)
            mdl = s.model(model or None)
            if not any(r_ is ref for r_ in mdl.refs):
                mdl.refs.insert(min(k, len(mdl.refs)), ref)
            s._doc_cache = None
        up = R @ np.array([0.0, 1.0, 0.0])
        for c_ in cands:
            Mc = np.asarray(c_.m, float)
            if c_.collisions or float((Mc[:3, :3] @ np.array([0.0, 1.0, 0.0])) @ up) < 0.99:
                continue
            ref.m = np.eye(4)
            ref.m[:3, :3] = M0[:3, :3]                  # (facing as the figure faces: it turns on the stud)
            ref.m[:3, 3] = Mc[:3, 3]
            s._doc_cache = None
            v1 = ask([hid])
            if head in (v1.get("joined") or {}) and not v1.get("collisions"):
                return
            ref.m = M0.copy()
            s._doc_cache = None
    except Exception:
        return


_BRICK_1XN = {1: "3005", 2: "3004", 3: "3622", 4: "3010", 6: "3009", 8: "3008"}
_PLATE_1XN = {1: "3024", 2: "3023", 3: "3623", 4: "3710", 6: "3666", 8: "3460"}


@mcp.tool()
def wall(color: str, cells: list[list[int]], level: int = 0, courses: int = 1, plates: bool = False,
         openings: list[dict] | None = None, step: int = 0, model: str = "", dry_run: bool = False,
         fewest: bool = False, thick: int = 1, bricks: str = "plain", mix: list[dict] | None = None, seed: int = 0,
         quoins: str = "", bands: list[dict] | None = None, snot: list[dict] | None = None,
         longest: int = 0) -> str:
    """Lay walls out of bricks, course on course, in place_on_grid's cells and levels - instead of working out
    and placing every brick. cells=[[i0, k0], [i1, k1]]: two cells in one line give a straight wall from the
    first to the second; two cells that are opposite corners give the four walls round that rectangle, their
    corners interlocked (each course turns the corner the other way). level: the underside of the first course;
    courses: how many (a brick course is 3 levels high; plates=True lays plates, 1 level each).
    Joints are staggered from course to course (running bond), with as few bricks as that allows, in the
    lengths the colour really comes in. fewest=True puts the count first: the longest bricks that fit, joints
    over joints where that saves a brick (use it when the part limit is tight). longest=N: no brick longer than
    N studs (longest=2: 1 x 1 and 1 x 2 bricks only) - more parts, a finer look, in any colour.
    thick=2: walls two studs thick, laid in 2 x N bricks (a garden wall, a castle, the ground floor of a big
    building); a straight one grows from the cells given toward +k (along x) or +i (along z), or give the two
    corners of the strip.
    What stands in the wall's line is left room by its shape - put the door frames and the windows first
    (place_on_grid) and the wall is built round them, with a brick across the top where one fits; a frame
    standing a plate or two off the courses gets plates under or over it to close the gap. openings=[{"cells":
    [[i, k], [i, k]], "levels": [from, to]}] leaves further holes (a gap for an axle, a doorway with no frame):
    the cells of that rectangle, from level `from` up to (not including) `to`; with "arch": "auto" (or an
    arch's part number, and "arch_color") an arch is set over it, its legs either side of the hole: the hole's
    straight sides go up to `to`, the arch's curve on over them - "auto" knows holes 1, 2, 4, 6 and 10 cells
    wide (4490, 6182, 15254, 3308a, 6108).
    The look of a facade: bricks="masonry" lays the bricks with a masonry face (98283 1 x 2, 15533 1 x 4)
    where the colour has them, bricks="logs" log-textured bricks (30136 1 x 2, 30137 1 x 4) - both for
    walls one stud thick (thick=2 is laid plain, `laid_plain` says so); mix=[{"color": "Reddish_Brown", "share": 3}, {"color": "Dark_Orange", "share":
    1}] draws each brick's colour from these (seed= for another draw); quoins="Light_Bluish_Grey": corner
    stones - at each corner and wall end a brick two long in that colour, course after course, so that the
    corners show long and short stones by turns; bands=[{"courses": [3, 3], "color": "White"}] lays those
    courses (counted from 0) in another colour ("bricks": "masonry", "logs" or "plain" too), and {"plates": 1,
    "after": 4, "color": "Tan"} lays a course of plates after course 4 (a string course; "after": -1 before the
    first), which raises everything above it by a level. snot=[{"courses": [2, 3], "cells": [[i0, k], [i1, k]],
    "face": "-z"}]: in those courses and cells (one cell, or the two ends of a run in one of the wall's lines),
    bricks with studs on the side, facing that way (87087, 11211, 30414) - to fix tiles, plates, sills, signs
    or a relief to the face with place_on_grid(on=<their id>); in a wall two thick, a plain 1 x N brick behind
    each (bricks="masonry" stays for walls one thick). Returns how many bricks of each length went in,
    their ids (`ids`: every brick and plate; `ids_by_course`: [{"level": L, "ids": [...]}, ...], course by course,
    lowest first - for a step each; `snot_ids`: those with side studs, one list), `masonry_face` when most bricks of masonry courses came out plain (the colour lacks the
    lengths), `top_level` (where the next thing goes), each course as its run of
    brick lengths (`_3` a gap three cells long, `q2` a corner stone, `s4` a brick with studs on the side), the
    cells left open and what stands there, `arches`, bricks with nothing under them (`unsupported`: an opening
    wider than the longest brick), and collisions if any. dry_run=True lays nothing and returns the same plan.
    One undo() takes the whole wall back."""
    from .walls import build
    try:
        return _j(build(_sess(), sys.modules[__name__], color, cells, level=level, courses=courses, plates=plates,
                        openings=openings, step=step, model=model, dry_run=dry_run, fewest=fewest, thick=thick,
                        bricks=bricks, mix=mix, seed=seed, quoins=quoins, bands=bands, snot=snot,
                        longest=longest))
    except KeyError as e:
        return _j(dict(error=str(e)))



@mcp.tool()
def roof(color: str, cells: list[list[int]], level: int, eaves: int = 1, gables: int = 0, ridge: str = "",
         gable_color: str = "", pitch: int | list = 45, step: int = 0, model: str = "", dry_run: bool = False,
         hip: bool = False, gable_leave: list | None = None, longest: int = 0, gable_bricks: str = "plain",
         openings: list | None = None, chimneys: list | None = None, dormers: list | None = None) -> str:
    """Lay a gable roof of slope bricks over a rectangle of cells, course on course up to the ridge - instead
    of working out every slope's cell, level and turn. cells=[[i0, k0], [i1, k1]]: the rectangle the roof
    stands on (the outside of the walls); level: the walls' top (where the first course's underside goes).
    eaves: how many cells the low edge hangs out over the long walls (0 or 1); gables: the same at the two
    gable ends. ridge: "x" or "z", the way the ridge runs (default: along the longer side).
    pitch: 45 (2 x N slopes: each course a cell further in and a brick higher), 33 (3 x N: two cells in, a
    brick up - a low roof), 18 (4 x N: three cells in - lower still), 65 or 75 (2 x N x 2 and 2 x N x 3: a cell
    in, two or three bricks up - a steep roof, a spire, a mansard's lower slope); or a list from the eaves up,
    one pitch a course and the last for the rest: [18, 33, 45] steepens toward the ridge (the hollow sweep of an
    East Asian roof), [75, 33] is a mansard. Where what is left across is too narrow for a course of the pitch
    asked (18 needs 8 cells, 33 needs 6, 45 needs 4), the course is laid steeper (`steeper_near_the_ridge`).
    Each course is a row of slopes on either side, joints staggered, in the lengths the colour really comes in.
    Where the two sides' top rows meet, a row of double slopes closes the ridge (33-degree doubles over a low
    roof); where three cells are left, they are closed flat with plates (say so, or change the eaves or the
    house by a cell for a pointed ridge).
    gable_color: also fills the two triangles under the roof's ends with 1 x N bricks of that colour, stepped
    course by course (leave empty to build them yourself, with windows); `gables` in the reply holds them to swap
    a brick for another, by end: {"i=18": [{"level": 12, "bricks": [{"id", "part", "cells"}, ...]}, ...], "i=27":
    ...} - each end named by the column (i=) or row (k=) its gable stands in, its courses from the bottom up (a
    dict, not a list: for end, courses in r["gables"].items()). gable_leave=[{"cells": [[i0, k0],
    [i1, k1]], "levels": [bottom, top]}]: leave that box of a gable open (its courses whose undersides are from
    `bottom` and tops up to `top` plates) - the hole for a clock's Technic brick 3700, a round window, a vent.
    hip=True: a hip roof - slopes on all four sides, a double convex corner piece at each corner (3045 at 45
    degrees, 3675 at 33, 78886 at 65, 3685 at 75: pitch= one of them, or a list from the eaves up - [75, 45] a
    hip mansard; a course too deep for what is left is laid at 45); it ends in a ridge capped at both ends with
    1 x 2 triple slopes (3048b), or on a square in a point (a pyramid; after 75-degree courses on 2 x 2, the
    quadruple slope 3688). eaves= overhangs the long sides, gables= the ends.
    Returns the parts by number, `top_level` (the ridge's top), the `ridge` it made, each course, the ids, and
    collisions if any. dry_run=True lays nothing and returns the same plan, with what it would run into
    (`would_collide`: a part under the roof - a hayloft's frame, a beam - in the way of a course or a gable
    brick).
    longest=N: no slope, ridge piece or gable brick longer than N studs - longest=2 lays the roof in short slopes,
    a joint every other stud (the look of tiles; more parts). gable_bricks="masonry" (or "logs"): the gables laid in
    bricks with that face, where gable_color has them.
    openings=[{"cells": [[i0, k0], [i1, k1]]}]: leave that box of the roof's plan open - no slope, ridge piece or
    gable brick in it - for something of your own to come through (a stack you build, a skylight's frame). The
    course over an opening is laid in slopes long enough to reach the studs either side of it (`unheld` names any
    that could not: the opening was too wide for the slopes).
    chimneys=[{"cells": [[i0, k0], [i1, k1]], "color": "Dark_Bluish_Grey", "from": level, "above": 6, "bricks":
    "masonry", "pots": 2, "pot_color": "Reddish_Brown", "cap_color": ...}]: a chimney stack up through the roof -
    the roof left open over its cells as for an opening, the stack laid from `from` (default the roof's level: on
    the walls' top or an attic floor; lower for a stack standing against a wall outside) to `above` plates over the
    roof where it comes out, each course turned across the last, a plate on top and `pots` 1 x 1 round bricks on
    that. It may stand anywhere: through the slopes, through the ridge, in a gable.
    dormers=[{"cells": [[i0, k0], [i1, k1]], "color": ..., "window": "auto", "roof_color": ..., "pitch": 45,
    "courses": n, "bricks": "masonry", "window_color": "White"}]: a dormer built in the roof. Its cells: a box on
    one side of the ridge, four cells or more along it and inside the gable ends; the row of them nearest the eaves
    is its front, which stands on a row of the roof's studs (the back row of a course) or on the walls' top - a
    front elsewhere is refused with the rows it can stand in. Its two cheeks run back from the front; the front
    holds the window ("auto": 1 x 2 x 2 between cheeks two apart, 1 x 4 x 3 four apart; 60592, 60593, 60594 or ""
    for a bare front), glazed already - its glass (60601, 60602, 60603, Trans_Clear) is in it, `glass_id`; its own
    gable roof (the ridge square to the main one, a cell out over the front) runs back
    to where a course of the main roof goes on - that course stands on a brick laid across the cheeks' ends. How
    deep the dormer is follows from how high its walls are (`courses`, default the window's height): under a
    45-degree roof, a row for each brick and one more, its cells' far row aside. The roof is left open over it.
    Reply: `openings`, `chimneys` ({cells, from, courses, roof_there, top_level, ids}) and `dormers` ({cells as
    built, faces, stands_at, walls_top, top_level, window_id, glass_id, roof_behind_stands_on, ids}). One undo() takes the
    roof back, with its chimneys and dormers."""
    from .roofs import build
    try:
        return _j(build(_sess(), sys.modules[__name__], color, cells, level, eaves=eaves, gables=gables, ridge=ridge,
                        gable_color=gable_color, pitch=pitch, step=step, model=model, dry_run=dry_run, hip=hip,
                        gable_leave=gable_leave, longest=longest, gable_bricks=gable_bricks, openings=openings,
                        chimneys=chimneys, dormers=dormers))
    except KeyError as e:
        return _j(dict(error=str(e).strip("'\"")))


@mcp.tool()
def place_many(items: list, model: str = "", step: int = 0, dry_run: bool = False,
               leave_out_colliding: bool = False) -> str:
    """Many place_on_grid calls in one: the furniture of a room, the lamps and benches of a street, a facade's
    details - each item what place_on_grid takes, {"part", "color", "cell", "level"} and any of "turn", "face",
    "to", "on", "origin", "up" - or the short form [part, color, [i, k], level] (a turn after it). All of them
    are one change (one undo() takes them back) and the model is checked once, after the last - not once a
    part, which on a model of a thousand parts is most of the time a placement takes.
    Reply: `placed`, `ids` in the order of the items placed (when some were not: `ids_by_item`, one per item,
    null where none was placed), `top_levels` (each part's top: where the next layer goes), `at` (each part's
    origin, up to 40 parts), `errors` ({item:
    its index, error}) for the items that could not be placed - the others are placed all the same; then
    `not_placed` (how many) and `errors` come first, and stderr says it at once -, `other_turns_here` (items that
    reach past their cells and run into something - leaf plates side by side: the turns at which each goes in clear
    where it is),
    `joined_to_nothing` ({ids, n, what}: parts no stud holds), `collisions` of the new parts (the first 20;
    `n_collisions` how many where there are more), `pieces` and,
    when there are more than one, `loose_pieces` (each piece apart from the model's main one: n, ids, how many
    of them are new), `reach` ({item, id, ldu}: the parts that reach past the cells they stand on, how far
    each way - a chair's back, a plant's leaves).
    leave_out_colliding=True: an item that would collide - with what is there (in a submodel: where it stands in the
    scene too, `in_the_scene` on the row), or with an item before it - is
    not placed (`left_out`: {item, part, collides_with, depth}); the rest are. dry_run=True places nothing and
    says what placing them would give: the same reply, collisions among the items too."""
    from .scene import place_many as _pm
    out = _pm(sys.modules[__name__], _sess(), items, model or None, step, dry_run=bool(dry_run),
              leave_out=bool(leave_out_colliding))
    if not dry_run and isinstance(out, dict) and out.get("collisions") and out.get("reach"):
        try:
            out = _turns_that_clear(out, items, model, step)
        except Exception:
            pass
    return _j(out)


def _turns_that_clear(out: dict, items: list, model: str, step: int) -> dict:
    """Items of a place_many that reach past their cells (`reach`: a plant's leaves) and run into something: the
    other turns at which each would go in clear where it stands, the rest as they are - an inn's leaf plates (32607)
    on neighbouring studs ran 0.9 LDU into each other, and a seaside bookshop's cup handles (round 34)."""
    hit = set()
    for c_ in out.get("collisions") or []:
        for x_ in (c_.get("a"), c_.get("b")):
            hit.add(str(x_).split(".")[0])
    rows = []
    for r_ in out.get("reach") or []:
        id_ = r_.get("id")
        if id_ not in hit or not isinstance(r_.get("item"), int) or r_["item"] >= len(items):
            continue
        it = items[r_["item"]]
        a_ = dict(zip(("part", "color", "cell", "level", "turn"), it)) if isinstance(it, (list, tuple)) else dict(it)
        if a_.get("to") or a_.get("face") or a_.get("level") is None or a_.get("cell") is None:
            continue
        took = int(round(float(a_.get("turn") or 0))) % 360
        clear = []
        for t2 in (0, 90, 180, 270):
            if t2 == took:
                continue
            r2 = _grid(str(a_["part"]), str(a_.get("color", "16")), a_["cell"], a_["level"], t2, step, model,
                       True, on=a_.get("on") or "", origin=a_.get("origin"), up=a_.get("up"))
            w2 = (r2.get("would") or {}) if isinstance(r2, dict) and "error" not in r2 else None
            if w2 and not [x_ for x_ in (w2.get("collide_with") or []) if x_.get("part") != id_]:
                clear.append(t2)
        rows.append(dict(item=r_["item"], id=id_, clear=clear))
        if len(rows) >= 8:
            break
    if rows:
        out["other_turns_here"] = dict(
            items=rows, what="items that reach past their cells and run into something: the turns at which each "
                             "would go in clear where it is, the others as they are (`clear`: turn=<one of them> on "
                             "that item - undo() first; none: not at that cell)")
    return out


@mcp.tool()
def where_it_fits(part: str, cells: list, color: str = "16", level: int | None = None,
                  turns: list[int] | None = None, model: str = "", limit: int = 8, figure: dict | None = None,
                  under_tiles: bool = True) -> str:
    """Where in an area a part can go - a plant, a chair, a lamp, a crate - or a standing figure
    (part="minifig"): on free studs, into nothing (its reach counted: a chair's back, a plant's leaves, a
    figure's arms), held by what it stands on. cells=[[i0, k0], [i1, k1]] (or a list of rectangles); level: the
    surface (left out: the level with most free studs there - in a submodel, the studs of what it stands on in
    the scene count only where none of its own parts stands over them; where nothing fits there, the reply names
    the other levels with free studs in those cells, `other_levels_with_free_studs`); turns: the turns to try (0, 90, 180, 270). The
    middle of the area is tried first. Reply: `fits`, up to `limit` places, each the arguments that place it
    there - {cell, turn} for place_on_grid (with occupies, covers, reaches_past_its_base, top_level), {cell, face}
    for minifig (with `arms` where they had to be raised) -; nothing is placed. One call instead of placing,
    looking and undoing spot by spot. A place on the studs of what a submodel stands on (a park, a storey on the
    street's baseplate) says `held_in_the_scene`: joined where the submodel stands, not within it.
    figure={"arms": [160, 90], "headgear": "3878", "sitting": True, ...}: the figure as it is to be (minifig()'s
    own arguments) - its arms and hat counted where it is tried.
    Paved: where the free studs give fewer than `limit` places, the studs under tiles lying flat are tried too
    (under_tiles=False: not); such a place says `unpave` - the cells to clear first - and `then`, the two calls.
    On a square paved all over, the level is the paving's (`studs_under_tiles`)."""
    from .scene import where_it_fits as _w
    return _j(_w(sys.modules[__name__], _sess(), part, color, cells, level, turns, model or None, limit,
                 figure=figure, under_tiles=under_tiles))


@mcp.tool()
def paving(cells: list, colors: list | dict | str = "Light_Bluish_Grey", style: str = "random",
           level: int | None = None, sizes: list | None = None, border: dict | str | None = None,
           leave: list | None = None, seed: int = 0, share: float = 0.5, along: str = "", model: str = "",
           step: int = 0, dry_run: bool = False) -> str:
    """Pave the free studs of an area with tiles in a pattern - a pavement, a square, a floor, a path - instead
    of placing tiles one by one. cells=[[i0, k0], [i1, k1]] (or a list of such rectangles and single cells [i, k]): the area; only its
    cells with a free stud at `level` are paved (left out: the level with most free studs there), so what
    stands on it - a lamp, a wall, a planter - stays, and paving round it is one call.
    style: "random" (tiles of mixed sizes - 2 x 2, 1 x 2, 1 x 1, 2 x 4, 1 x 4, 1 x 3, or `sizes` - laid at
    random), "slabs" (a grid of 2 x 2 or sizes=[[a, b]] slabs - tiles up to 4 x 8, 6 x 6, 6 x 8 and 8 x 16: a square
    or a floor in few parts; the edges left over in the largest tiles that fit; a slab not made in the colour laid
    as the largest tiles that are, `not_made_so_laid_as`), "running" (rows of 1 x 2 tiles, or sizes=[[1, 4]],
    every other row half a tile on: brick pavers), "planks" (rows of 1 x 2 to 1 x 6 tiles, no two joints in line:
    a wooden floor or a jetty), "basket" (pairs of 1 x 2 tiles turned square to the next pair: basket weave),
    "checker" (two colours by turns, 1 x 1 or sizes=[[2, 2]]: a cafe's floor), "cobbles" (1 x 1 round and square
    tiles, 1 x 2 and some 2 x 2: an old street), "stones" (2 x 2 and 1 x 1 round tiles with studs left open
    between them, covering `share` of the area: stepping stones in a lawn), "fewest" (the fewest tiles: at each
    cell left the largest made in the colour that fits - up to 8 x 16 - round what stands there; sizes= limits
    them: a floor or a square in a tenth of the parts of 1 x 2s).
    colors: one colour, a list (picked at random, alike) or {"colour": weight} - {"Light_Bluish_Grey": 4,
    "Dark_Bluish_Grey": 1} greys the pavement a little; a tile not made in the colour picked is laid as smaller
    tiles that are. along: "x" or "z", the way rows run (left out: the long side). border: a colour (or
    {"color", "width"}) laid first as 1 x N tiles round the edge of the rectangle: a kerb, a path's edging.
    leave: rectangles to leave open (a manhole, a tree's square - the studs something is to stand on later:
    a stall, a bench, a lamp; paved already, unpave(cells) takes the tiles off again). seed: another seed,
    another layout.
    The reply says the parts by number and colour, `map` (each paved cell by its colour's letter, "o" a free
    stud left open, "." no free stud) with `legend`, `left_open` where no tile fitted, `many_small_tiles` when it
    took near a tile a cell (larger sizes lay it with fewer parts), and - when laid -
    `ids`, `collisions`, `joined_to_nothing`. dry_run=True lays nothing and returns the same (look at the
    map, then lay it). One undo() takes it back."""
    from .scene import paving as _pv
    return _j(_pv(sys.modules[__name__], _sess(), cells, colors, style, level, sizes, border, leave, seed, share,
                  along, model or None, step, dry_run))


@mcp.tool()
def unpave(cells: list, level: int | None = None, model: str = "", step: int = 0, dry_run: bool = False) -> str:
    """Take the tiles off an area, so its studs are free again - for a stall, a bench, a figure or a tree put
    after the paving. cells=[[i0, k0], [i1, k1]] (or a list of such rectangles and single cells [i, k]); level: where the tiles' undersides
    are (left out: the level with most tiles there). Every tile lying flat with a cell in the area goes; one that
    reaches out of it goes whole, and its cells outside are tiled again in its colour (`tiled_again`), so only
    the area's studs come free. Plates, walls and what stands there stay.
    Reply: `taken_off` with the parts by number and colour, `cells_cleared`, `free_studs_now` (the area's free
    studs at that level), `ids` of the tiles laid again, `collisions`. dry_run=True takes nothing off. One undo()
    takes it back."""
    from .scene import unpave as _up
    return _j(_up(sys.modules[__name__], _sess(), cells, level, model or None, step, dry_run))


@mcp.tool()
def scatter(parts: list, cells: list, level: int | None = None, count: int = 0, share: float = 0.3,
            spacing: int = 0, seed: int = 0, model: str = "", step: int = 0, dry_run: bool = False) -> str:
    """Scatter small parts over the free studs of an area - flowers in a bed, grass and plants on a lawn,
    leaves under a tree, fruit on a stall, cups on a counter - each at a random free stud and a random turn,
    none in another or in what is there. parts: "part:colour" or "part:colour:weight" each (or {"part",
    "color", "weight"}) - ["24866:Yellow:2", "33291:Magenta", "32607:Bright_Green", "6255:Green:0.5"]. A part
    that stands on one stud is turned any way (steps of 15 degrees), others by quarter turns.
    cells: [[i0, k0], [i1, k1]] or a list of rectangles; level: where the free studs' tops are (left out: the
    level with most free studs there). count: how many (or share: the share of the free studs, 0.3); spacing:
    cells kept clear round each (1: no two side by side). A plant's leaves count: one whose leaves would be in
    a part or in another scattered one, or hang out past the edge of the model over nothing, is not put there
    (`kept_off_the_edge`). seed: another seed, another scatter.
    Only what sits on a stud is scattered: a part no stud holds (a stem with no hole, a flower head whose hole
    takes a bar) is left out, and said first (`left_out`, with why); one laid and then joined to nothing is
    taken off again (`taken_off`), so `placed` counts what holds.
    Reply: `placed`, the parts by number and colour, `fewer_than_asked` when room ran out, and when placed
    `ids`, `collisions`, `joined_to_nothing`. dry_run=True places nothing. One undo() takes it back."""
    from .scene import scatter as _sc
    return _j(_sc(sys.modules[__name__], _sess(), parts, cells, level, count, share, spacing, seed, model or None,
                  step, dry_run))


@mcp.tool()
def terrain(heights: list, cell: list[int] | None = None, level: int | None = None, color: str = "Dark_Tan",
            top_color: str = "Green", top: str = "plates", slopes: bool = True, slope_color: str = "",
            model: str = "", step: int = 0, dry_run: bool = False, edges: str = "keep") -> str:
    """Raise the ground - a lawn a plate up, a bank by a pond, a rocky hill, a terrace - from a map of heights,
    instead of stacking its plates and bricks one by one. heights: rows of numbers, one row a k and one number
    an i from `cell` ([i, k] of the first row's first number; left out [0, 0]): how many plates the ground
    stands above `level` there (0: not raised). level: where it stands (left out: the level with most free
    studs under it - a baseplate's top).
    It is built course by course from the biggest bricks and plates that fit (bricks where three plates or more
    are to be filled, the joints of each course crossing those of the one below), in `color`; the top plate of
    every cell is in `top_color` (grass over earth) - top="tiles" makes it smooth (nothing goes on it then).
    slopes=True: where the ground drops a brick or more, the edge cell and the one behind it get a 45-degree
    slope facing the drop; where it drops two plates, a 1 x 1 cheese slope; in `slope_color` (left out:
    top_color; "Dark_Bluish_Grey" for rock). A cell with drops on two sides keeps its corner square. The map's
    outer edge is not a drop (it is most often the base's edge, a border or a wall): edges="slope" takes
    outside the map as height 0, or give the map a rim of 0s where a hill is to fall away on every side. A hill
    16 studs across and 14 plates high takes about 200 parts: give the ground steps of a brick where it is to
    look rocky, of a plate or two where it is to roll.
    Reply: parts by number and colour, `slopes`, `highest` (the top level), `not_on_free_studs` (cells with
    no free stud under them), and when laid `ids`, `collisions`, `pieces`. The top of the ground at a cell is
    level + its height: scatter() and paving() go there. dry_run=True lays nothing. One undo() takes it back."""
    from .scene import terrain as _tr
    return _j(_tr(sys.modules[__name__], _sess(), heights, cell, level, color, top_color, top, slopes, slope_color,
                  model or None, step, dry_run, edges))


@mcp.tool()
def tree(cell: list[int], kind: str = "round", level: int | None = None, height: int = 0,
         trunk_color: str = "Reddish_Brown", leaf_color: str = "Green", seed: int = 0, model: str = "",
         step: int = 0, dry_run: bool = False, near: int = 2) -> str:
    """A tree on one stud, stacked the way LEGO's own are: a trunk of 1 x 1 round bricks and a crown of leaves
    turned this way and that. cell=[i, k]: the stud it stands on (level: its top; left out: the highest free
    stud there). kind: "round" (a broad crown of 6 x 5 and 4 x 3 leaves), "small" (4 x 3 leaves), "layered"
    (flat pads of leaves in tiers up a bare trunk, each turned another way: a garden pine, a cedar), "pine" and
    "cone" (a pyramidal fir on its trunk), "bush" (three-leaved plants stacked low), "bamboo" (a stalk of round
    bricks in leaf_color with bamboo leaves on every other one; height = its bricks, 6 left out).
    height: the trunk's bricks under the crown (left out: 3 for "round", 2 for "layered"); a round or layered
    tree taller than 3 grows its crown down the trunk - a tier of 6 x 5 leaves more for every two bricks past
    three - instead of the same crown on a longer pole. seed: another turn of the leaves. The crown spreads
    over several studs round the trunk: give it room (a 6 x 5 leaf reaches 3 studs out). No free stud at the
    cell: the error's `taken_by` names what stands on it.
    near: where the crown has no room at `cell` whatever way its leaves turn (or the stud is taken), the tree
    stands on the nearest free stud at the same level within `near` studs where it has (2; 0: at `cell` or
    nowhere) - the reply's `cell` is where it stands, `moved_from` and `why_moved` say so. One that runs into
    something once placed (its shapes into another's, where the cells they fill showed room - leaves turned
    between them) is taken out again and stood on the next cell with room, three tries in all, in the same
    change: `ran_into` (each cell given up, what it ran into there, how deep); near=0, or none left: an error.
    Reply: parts, `top_level`, and when placed `ids`, `collisions` (with what the crown would be in); `takes`:
    the room it takes, crown and all - the cells it covers, its levels, its box in LDU, and how far it reaches
    past its stud's cell on each side (`reaches_past_its_cells`). A dry run is held to the plot and the areas
    kept (reserve) by that room: `past_the_plot`, `into_reserved` - a crown over a row kept bare. One undo() takes
    it back."""
    from .scene import tree as _tree
    return _j(_tree(sys.modules[__name__], _sess(), cell, kind, level, height, trunk_color, leaf_color, seed,
                    model or None, step, dry_run, near))


@mcp.tool()
def chassis(cells: list, level: int = 0, color: str = "Black", kit: str = "classic", guard_color: str = "",
            axles: list | None = None, rim_color: str = "", tyre_color: str = "Black", deck: bool = True,
            deck_color: str = "", model: str = "", step: int = 0, dry_run: bool = False) -> str:
    """A car's running gear, laid as the sets lay it: wheel holders under a spine of 2-wide plates, a mudguard
    over each standing on the spine as high over the holder as official cars put it (data/wheel_arches.json),
    rims and tyres on the holders' pins the way the sets fit them, plates between the mudguards and a deck over
    it all - the tyres clear of the arches, the body built on the deck from `top_level` up.
    cells=[[i0, k0], [i1, k1]]: the car's footprint, 4 studs wide and 5 or more long (it runs along the long
    side). level: the holders' level. kit: "classic" (4600 holders, 4624 rims, 3641 tyres, 3788 mudguards: the
    1990s town cars) or "modern" (6157, 51719, 50951, 3788: the 2000s ones, the wheels standing out a little).
    kit="wide": a bus or a truck, 6 studs wide and 8 or more long, as 7641's bus and 3221's truck are laid - at
    each axle two 4488 holders back to back under the middle four studs, each its one pin out, 6014a rims and
    87697 tyres on them, a 50745 mudguard over each wheel four plates over the holders and held by the deck on
    its studs, the spine tied 4 wide over each axle; the body is 6 wide from the deck up.
    axles: the first of each holder's two rows, counted along the car from 0 (left out: a row in from each end
    on a car 8 or longer, at the ends on a shorter one; "wide": two rows in on one 12 or longer, else one - its
    mudguards take a row either side, so axles 4 rows apart or more). deck=False leaves the mudguards' tops and
    middles bare (seats go on their middles a plate lower; a "wide" one's mudguards then wait for what is laid
    on their studs).
    Reply: `levels` (holders, spine, between_the_mudguards, mudguard_tops, deck), `top_level` (the body's first
    level), `as_the_sets` (how many official uses the heights and wheels follow), `tyres_bottom_y` and `stands`:
    where the tyres reach - the classic kit's between levels, so the car is built in a submodel and placed at the
    y it gives; the modern kit's on a level's floor. Then `ids_by_role`, `collisions`. A car stands loose on the
    road: drive_out(<its id>, toward=...) checks it drives off. dry_run=True lays nothing. One undo() takes it
    back."""
    from .scene import chassis as _ch
    return _j(_ch(sys.modules[__name__], _sess(), cells, level, color, guard_color, kit, axles, rim_color,
                  tyre_color, deck, deck_color, model or None, step, dry_run))


@mcp.tool()
def stairs(cell: list[int], toward: str, to_level: int, level: int | None = None, width: int = 2,
           color: str = "Reddish_Brown", treads: str = "tiles", tread_color: str = "", rise: int = 0,
           tread: int = 1, headroom: int = 14, opening: bool = True, model: str = "", step: int = 0,
           dry_run: bool = False) -> str:
    """Stairs from one floor up to the next, as the sets build open stairs: each step a stack of plates and
    bricks a stud deeper than its tread, lying on the step below by one row of studs (the first on the floor),
    tiles on the treads, the top tread level with the floor above - and the opening in that floor cut where a
    person going up would meet it.
    cell=[i, k]: the first step's cell - of the `width` cells it takes across, the one with the lowest i (or k).
    toward: the way the stairs climb ("+x", "-x", "+z", "-z"). level: the top of the floor at their foot (left
    out: the free studs there). to_level: the top of the floor they go up to (as plan() and list_parts'
    `levels` give it; a floor tiled over: one more). rise: plates a step (left out: about 3, a brick - the steps
    as even as whole plates allow, the taller at the foot); tread: studs deep (1 or 2); width: studs across;
    treads="studs": no tiles on them.
    headroom: plates kept free over each tread (14: a figure with a hat walks up). opening=True: the floor
    plates and tiles in the stairs' way or over a tread - in any submodel, a floor that lifts off too - are cut
    there and the rest of each is laid again in its colour, level and step (`opening`: which, the cells cut, the
    parts laid again); anything else there (a beam, furniture, a wall) is left and named (`in_the_way`, by the
    rows of the stairs counted from the foot). The reply: steps, rises, run_studs (the stairs' length: steps x
    tread + 1), cells, tread_levels, parts, and when laid `ids`, `cut`, `collisions`. dry_run=True lays and
    cuts nothing. One undo() takes it all back."""
    from .scene import stairs as _st
    return _j(_st(sys.modules[__name__], _sess(), cell, toward, to_level, level, width, color, treads, tread_color,
                  rise, tread, headroom, opening, model or None, step, dry_run))


@mcp.tool()
def slab(cells: list, color: str = "Light_Bluish_Grey", level: int | None = None, layers: int = 2,
         top_color: str = "", leave: list | None = None, seed: int = 0, model: str = "", step: int = 0,
         dry_run: bool = False) -> str:
    """Fill an area with plates that hold together as one piece - a deck, a landing, a platform on posts, a
    floor that spans between walls, the base of a canopy - instead of laying plates one by one: `layers`
    plates thick (2: each layer's seams cross the other's, as builders lay them), large plates first.
    cells=[[i0, k0], [i1, k1]] or a list of rectangles (an L, a ring); leave: rectangles left open (a stair's
    opening, a trunk's square); what stands in the area at the slab's height (a post, a trunk) is gone round.
    level: the slab's underside (left out: the level with most free studs under the area; give it where the slab
    spans over nothing). top_color: the top layer's colour. seed: another layout.
    The reply: parts, `top_level` (where the next layer goes), `holds_together` (its plates one piece),
    `rests_on_studs` (cells over free studs), `gone_round`; when laid `ids`, `collisions`, `joined_to_nothing`.
    dry_run=True lays nothing. One undo() takes it back."""
    from .scene import slab as _sl
    return _j(_sl(sys.modules[__name__], _sess(), cells, color, level, layers, top_color, leave, seed,
                  model or None, step, dry_run))


@mcp.tool()
def cladding(cells: list, face: str, levels: list[int], part: str = "tile", color: str = "White",
             colors: list | dict | None = None, depth: int = 1, rows: int = 1, every: int = 1,
             leave: list | None = None, seed: int = 0, model: str = "", step: int = 0, dry_run: bool = False) -> str:
    """Fix tiles and plates to the face of a wall on their side (SNOT: studs not on top) in one call - a sill, a
    string course between storeys, a frieze of round plates, boards, a smooth rendered storey round its windows -
    the way the official modular buildings turn 4-20% of their parts (the designs made here: under 2%). The wall
    is built first (wall(), or by hand); cladding then gives the bricks of the courses it needs studs on the side.
    cells=[[i0, k0], [i1, k1]]: the wall's line, as wall() was given it (a straight run; of a wall two thick the
    row on the face's side is taken); face: "-z" | "+z" | "-x" | "+x", the side the parts go on. levels=[from,
    to]: the height it is laid between, in place_on_grid's levels (plates).
    rows=1 (bands): a band on every brick course between the levels (every=2: every other one, from the lowest) -
    the course's 1 x N bricks (plain, masonry, logs) become bricks with studs on the side looking out (87087,
    11211, 30414; one of another length is split into them, one half in the band split at its end) - of a wall
    two thick (wall(thick=2): 2 x N bricks) the face's row of each, a plain 1 x N brick behind it (`rows_untied`
    if nothing under or over them then ties the two rows: every=2 keeps the 2 x N courses between) - and the
    band's parts lie over those studs: part="tile" (1 x 1 to 1 x 8, smooth), "plate" (studs out), "round"
    (1 x 1 round plates: dots, rivets, lamps), "round_tile", "grille" (1 x 2 grilles). A side stud stands 10 LDU
    under its brick's top: a band covers the top 20 LDU of its course (its lowest 4 LDU show), 8 LDU out from the
    face - depth=2 puts plates under it, 16 out (a deeper course, a cornice's step). A band on every course reads
    as boards or rusticated stone (a 4 LDU reveal between them).
    rows=N (a panel, tiles or plates): N rows of 20 LDU up from the band row of the lowest course - plates against
    the face, tiles (or plates) over them, the two layers lapped so they hold as one, hung on that course's side
    studs and on every course whose row is one of the panel's (in plain bricks every fifth course). rows=0: as
    many as fit under `to`. Where no wall stands behind a cell of the panel - a window, a door, an opening - it is
    left open: one call clads a storey round its windows (`left_open` says which; a 20 LDU row does not meet a
    brick course's 24, so an opening shows a few LDU of the wall above or below it inside the panel's).
    colors: a mix ({"Tan": 3, "Dark_Tan": 1}) - each piece its own colour, as paving's; leave: cells of the line
    left bare (a sign's place) - a rectangle [[i0, k0], [i1, k1]], or a list of rectangles and single cells
    [i, k]. seed: another mix. What stands in front of the face already - a door's surround, a pilaster, a sign -
    the band stops at: its cells are left, no side stud given there (`stops_at`: each part run into, its cells).
    Reply: `bands` (each course's level, its row in LDU, its runs of cells, how many parts) or `panel` (its rows,
    from/to in LDU and levels, the courses it hangs on, `left_open`), `anchors` (bricks swapped and split, their
    ids), `left` (cells a band could not go: no brick of the wall's own there), `stops_at`, `by_part`,
    `stands_out_ldu`; laid:
    `ids`, `collisions`, `joined_to_nothing`, `pieces`, `sideways_now` (the model's share of parts on their side -
    the modulars' 0.036-0.195). dry_run=True lays nothing. One undo() takes all of it back, anchors with it."""
    from .cladding import cladding as _cl
    return _j(_cl(sys.modules[__name__], _sess(), cells, face, levels, part, color, colors, depth, rows, every,
                  leave, seed, model or None, step, dry_run))


@mcp.tool()
def plan(level: int, model: str = "", part: str = "", by: str = "shape", up_to: int | None = None,
         cells: list | None = None, ids: bool = False) -> str:
    """A map of one layer of a stud-built model, in place_on_grid's cells and levels. Each row is one k (z),
    each column one i (x): `o` a free stud whose top face is at this level - a part placed with
    level=<level> can sit there; `#` a cell some part fills between this level and the next; `_` a smooth top
    at this level (a tile's - stood on, nothing held there); `.` nothing, and nothing under it: an opening (a
    stairwell, a hole in a floor) or past the model.
    What a part fills is read off its shape: an arch fills its legs' cells all the way up and its middle only
    where the curve is, a slope's low end only its bottom layer, a plant's leaves the cells they spread over
    at their height (by="box" takes each part's box instead, as before: quicker on a big model, but a slope or
    an arch then fills its whole box). Use it to see where the next layer can go and which cells are still
    open, instead of keeping count by hand. Also returns the count of free studs on every level that has any
    (`free_studs_by_level`; with cells=, in those cells). part=<id>: that part alone, level by level over its whole height (`levels`:
    a map for each) - which cells an odd-shaped part (an arch, a wing plate, a leaf) really takes at each
    level; `level` is then not used.
    A storey's floor: up_to=<level> maps the layers from `level` up to that one as one - `#` a cell some part
    fills anywhere between them, `o` a free stud at `level` with nothing over it up to there (where a figure, a
    chair, a plant can stand); cells=[[i0, k0], [i1, k1]]: only that part of the map; ids=True: `who`, the ids
    of the parts in each cell taken ("i,k": [ids]) - what to move to clear one (round 33's block A read its
    free space off top-down pictures)."""
    from .connect import world_connectors
    from .session import _what
    from . import motion as _mo
    from .occupancy import filled_cells
    s = _sess()
    if by not in ("shape", "box"):
        return _j(dict(error='by is "shape" (what each part fills, from its shape) or "box"'))
    box_ = None
    if cells is not None and not part:
        try:
            (a0_, b0_), (a1_, b1_) = [[int(v) for v in c] for c in cells]
            box_ = (min(a0_, a1_), min(b0_, b1_), max(a0_, a1_), max(b0_, b1_))
        except Exception:
            return _j(dict(error="cells=[[i0, k0], [i1, k1]]: the corners of the part of the map wanted"))
    if box_ is not None:
        # a few cells of the map: the parts over them (and a cell round them) are what is checked and read - not
        # the whole model (a few cells of a campus of 375,000 parts were the whole campus checked first, two
        # minutes, and every map after it ten seconds; round 36). A stud there is held by a part over it too
        _, insts_a, owners_a, _, _ = _mo.build(s, model or None, parts_only="unchecked")
        scope = s.doc().scope
        lo_a, hi_a = _plan_boxes(s, scope, insts_a)
        x0_, x1_ = 20.0 * box_[0] - 20.0, 20.0 * (box_[2] + 1) + 20.0
        z0_, z1_ = 20.0 * box_[1] - 20.0, 20.0 * (box_[3] + 1) + 20.0
        solid_ = np.array([i_.role in ("part", "chain") for i_ in insts_a], bool)
        keep_ = np.where(~solid_ | ((hi_a[:, 0] >= x0_) & (lo_a[:, 0] <= x1_) &
                                    (hi_a[:, 2] >= z0_) & (lo_a[:, 2] <= z1_)))[0]
        insts, owners = [insts_a[k] for k in keep_], [owners_a[k] for k in keep_]
        rep = s.an.check(insts, scope, depth=False) if insts else None
    else:
        _, insts, owners, rep, _ = _mo.build(s, model or None, parts_only=True)
        scope = s.doc().scope
    up_of = {}

    def studs_up(ins):
        if ins.part not in up_of:
            up_of[ins.part] = [np.asarray(c.axis, float) for c in s.an.cdb.of(ins.part, scope)
                               if c.male and _what(c) == "stud"]
        R = np.asarray(ins.m, float)[:3, :3]
        return any(float((R @ a)[1]) < -0.9 for a in up_of[ins.part])

    def cells_of(ins, lv=None):
        f = scope.flat(ins.part) if ins.role in ("part", "chain") else None
        if f is None or not len(f.tris):
            return {}
        from .scene import low_studs as low_
        up_ = studs_up(ins)
        lw_ = low_(s, scope, ins.part) if up_ else None
        # (every stud under its top - a road plate's in their cut-outs: the band over its top is no studs')
        if lw_ and len(lw_) >= len([a_ for a_ in up_of[ins.part] if float(a_[1]) < -0.9]):
            up_ = False
        return filled_cells(f, ins.m, name=ins.part, studs_up=up_, levels=None if lv is None else [lv],
                            studs=lw_ or None)

    def draw(cells_, here=frozenset(), under=frozenset()):
        i0, i1 = min(c[0] for c in cells_), max(c[0] for c in cells_)
        k0, k1 = min(c[1] for c in cells_), max(c[1] for c in cells_)
        rows = [f"k={k:>3} " + "".join("o" if (i, k) in here and (i, k) not in filled_ else "#" if (i, k) in filled_
                                       else "_" if (i, k) in under else "."
                                       for i in range(i0, i1 + 1)) for k in range(k0, k1 + 1)]
        # the columns' numbers, read downward: sign and tens, then units (i = -3 is "-" over "3", i = 12 "1" over "2")
        cols = list(range(i0, i1 + 1))
        head = ["i     " + "".join(("-" if i < 0 else " ") if abs(i) < 10 else str(abs(i) // 10 % 10) for i in cols),
                "      " + "".join(str(abs(i) % 10) for i in cols)]
        if any(abs(i) >= 10 and i < 0 for i in cols):
            head.insert(0, "      " + "".join("-" if i <= -10 else " " for i in cols))
        return dict(i=[i0, i1], k=[k0, k1], columns=head, map=rows)

    if part:
        mine = [(ins, o) for ins, o in zip(insts, owners) if o == part or o.split(".")[0] == part]
        if not mine:
            return _j(dict(error=f"no part {part!r} in this model"))
        lv_cells = {}
        for ins, _o in mine:
            for L, cs in cells_of(ins).items():
                lv_cells.setdefault(L, set()).update(cs)
        if not lv_cells:
            return _j(dict(error=f"{part} has no shape to map"))
        allc = set().union(*lv_cells.values())
        out_lv = []
        for L in sorted(lv_cells):
            filled_ = lv_cells[L]
            d = draw(allc)
            out_lv.append(dict(level=L, cells=len(filled_), map=d["map"]))
        d = draw(allc)
        return _j(dict(part=part, i=d["i"], k=d["k"], columns=d["columns"], levels=out_lv,
                       legend="# a cell this part fills between that level and the next (from its shape); . not; each "
                              "row one k, each column one i - `columns` numbers them, read downward"))
    top_lv = level if up_to is None else int(up_to)
    if top_lv < level:
        return _j(dict(error=f"up_to={up_to}: the highest level of the map, {level} or more"))
    in_box = (lambda c: True) if box_ is None else (
        lambda c: box_[0] <= c[0] <= box_[2] and box_[1] <= c[1] <= box_[3])
    who_ = {}
    w = world_connectors(insts, s.an.cdb, scope, lambda i: i.role not in ("part", "chain"))
    joints_ = rep.joints if rep is not None else []
    used = {(j.a, j.ca) for j in joints_ if j.kind == "stud"} | {(j.b, j.cb) for j in joints_ if j.kind == "stud"}
    free = {}
    for q in range(len(w.inst)):
        c = w.conns[q]
        if not c.male or _what(c) != "stud" or w.A[q][1] / max(np.linalg.norm(w.A[q]), 1e-9) > -0.9:
            continue
        if (int(w.inst[q]), int(w.idx[q])) in used:
            continue
        o = w.O[q]
        lv = int(round(-(o[1] + 2.0) / 8))
        free.setdefault(lv, set()).add((int(np.floor(o[0] / 20)), int(np.floor(o[2] / 20))))
    filled_ = set()
    # (and what fills the layer under it: a smooth top - a tile's - drawn apart from nothing at all, an opening; a
    # lab's builder read both as `.` and put a fume cupboard and a bookcase over the stairwells - round 35)
    under_ = set()
    for ins, own_ in zip(insts, owners):
        f = scope.flat(ins.part) if ins.role in ("part", "chain") else None
        if f is None or not len(f.tris):
            continue
        lo, hi = f.bbox()
        cs = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        cw = cs @ ins.m[:3, :3].T + ins.m[:3, 3]
        y0, y1 = cw[:, 1].min(), cw[:, 1].max()
        if box_ is not None and (cw[:, 0].max() <= 20.0 * box_[0] + 0.5 or cw[:, 0].min() >= 20.0 * (box_[2] + 1) - 0.5
                                 or cw[:, 2].max() <= 20.0 * box_[1] + 0.5
                                 or cw[:, 2].min() >= 20.0 * (box_[3] + 1) - 0.5):
            continue
        if by == "box":
            if not (y0 + 4.0 >= -8.0 * (level - 1) - 0.5 or y1 <= -8.0 * level + 0.5):
                under_ |= {(i, k) for i in range(int(np.floor(cw[:, 0].min() / 20 + 1e-6)),
                                                 int(np.ceil(cw[:, 0].max() / 20 - 1e-6)))
                           for k in range(int(np.floor(cw[:, 2].min() / 20 + 1e-6)),
                                          int(np.ceil(cw[:, 2].max() / 20 - 1e-6))) if in_box((i, k))}
        elif not (y0 >= -8.0 * (level - 1) - 0.3 or y1 <= -8.0 * level + 0.3):
            under_ |= {c for c in cells_of(ins, level - 1).get(level - 1, set()) if in_box(c)}
        if by == "box":
            # the layer runs from y = -8 (level + 1), its top, down to -8 level; a part's top 4 LDU are its studs,
            # which reach into the layer above without filling it
            if y0 + 4.0 >= -8.0 * level - 0.5 or y1 <= -8.0 * (top_lv + 1) + 0.5:
                continue
            got_ = {(i, k) for i in range(int(np.floor(cw[:, 0].min() / 20 + 1e-6)),
                                          int(np.ceil(cw[:, 0].max() / 20 - 1e-6)))
                    for k in range(int(np.floor(cw[:, 2].min() / 20 + 1e-6)), int(np.ceil(cw[:, 2].max() / 20 - 1e-6)))}
        else:
            if y0 >= -8.0 * level - 0.3 or y1 <= -8.0 * (top_lv + 1) + 0.3:
                continue
            if top_lv == level:
                got_ = cells_of(ins, level).get(level, set())
            else:
                got_ = set().union(set(), *(v for L_, v in cells_of(ins).items() if level <= L_ <= top_lv))
        got_ = {c for c in got_ if in_box(c)}
        filled_ |= got_
        if ids:
            for c in got_:
                who_.setdefault(c, []).append(own_)
    here = {c for c in free.get(level, set()) if in_box(c)}
    cells_ = here | filled_ | under_        # (a floor tiled all over and bare: its map, not "nothing at this level")
    span_ = dict(level=level) if top_lv == level else dict(level=level, up_to=top_lv)
    # (the free studs on each level: of the whole model - of the cells asked for, where they are given)
    by_lv_ = {str(k): n_ for k, n_ in ((k, len(v) if box_ is None else sum(1 for c in v if in_box(c)))
                                      for k, v in sorted(free.items())) if n_}
    if not cells_:
        return _j(dict(**span_, map=[], note="nothing at this level" + ("" if top_lv == level else " or up to that one")
                       + (" in those cells" if box_ else ""),
                       free_studs_by_level=by_lv_))
    if box_ is not None:
        cells_ = cells_ | {(box_[0], box_[1]), (box_[2], box_[3])}      # (the map spans the cells asked for)
    d = draw(cells_, here, under_)
    out_ = dict(**span_, i=d["i"], k=d["k"], columns=d["columns"], map=d["map"], free_studs=len(here - filled_),
                legend=("o free stud top at this level; # filled between this level and the next" if top_lv == level
                        else f"o free stud top at level {level} with nothing over it up to level {top_lv}; # filled "
                             f"somewhere between them") +
                       (" (by each part's box)" if by == "box" else " (by what each part's shape takes)") +
                       "; _ a smooth top at this level (a tile's: stood on, no stud to hold anything); . nothing "
                       "there and nothing under it - an opening (a stairwell, a hole in the floor) or past the "
                       "model; each row one k, each column one i - `columns` numbers them, read downward "
                       "(tens over units), and lines up with the rows of `map`; place_on_grid(cell=[i, k]) "
                       "takes the same numbers",
                free_studs_by_level=by_lv_)
    if ids:
        def _ik(c):
            return f"{c[0]},{c[1]}"
        rows_ = sorted(who_.items(), key=lambda kv: (kv[0][1], kv[0][0]))
        out_["who"] = {_ik(c): sorted(set(v), key=lambda x: (len(x), x)) for c, v in rows_[:600]}
        if len(rows_) > 600:
            out_["who_note"] = (f"the first 600 of {len(rows_)} cells taken (row by row): cells=[[i0, k0], [i1, k1]] "
                                f"maps a part of it")
    return _j(out_)


def _plan_boxes(s, scope, insts):
    """(lo, hi): each part's and chain link's box in the model (n x 3 each; anything else, nothing - +inf/-inf),
    kept with the list of parts it was asked of (a kind of part at a time: 375,000 parts in a second)."""
    kept = s.__dict__.get("_plan_boxes")
    if kept is not None and kept[0] is insts:
        return kept[1], kept[2]
    n = len(insts)
    lo, hi = np.full((n, 3), np.inf), np.full((n, 3), -np.inf)
    kinds = {}
    for k, ins in enumerate(insts):
        if ins.role in ("part", "chain"):
            kinds.setdefault(ins.part, []).append(k)
    for name, ks in kinds.items():
        f = scope.flat(name)
        if f is None or not len(f.tris):
            continue
        a, b = f.bbox()
        C = np.array([[x, y, z] for x in (a[0], b[0]) for y in (a[1], b[1]) for z in (a[2], b[2])], float)
        M = np.stack([np.asarray(insts[k].m, float) for k in ks])
        P = np.einsum("mij,cj->mci", M[:, :3, :3], C) + M[:, None, :3, 3]
        lo[ks], hi[ks] = P.min(1), P.max(1)
    s.__dict__["_plan_boxes"] = (insts, lo, hi)
    return lo, hi


def _renumbered_note(s, part: str, out: dict):
    """Say so when a part went in under another number than was asked for (LDraw renumbered it)."""
    from .ldraw import norm_name
    if norm_name(part).endswith(".dat"):
        return                                              # a file named outright goes in as it stands
    now = getattr(s, "renumbered", {}).get(norm_name(part))
    if now:
        out["renumbered"] = f"{part} is an old number: it is {now} now, and was placed as that"


def _closure_note(s, rid, out, model=""):
    """A long axle that only one part holds: if turning parts can bring free holes onto its line (a linkage the
    book closes with it), say so - agents left such axles hanging (9390 step 12)."""
    if model or "." in rid:
        return
    try:
        v = out.get("verdict") or {}
        if len(v.get("joined", {})) != 1:
            return
        rows = s.connectors(rid)
        if not any(r["what"] == "axle" and r["length"] >= 40 for r in rows):
            return
        cl = s.shaft_closures(rid)
    except Exception:
        return
    if cl:
        h = cl[0]
        br = "; ".join(f"solution {k}: " + " and ".join(f"{x['turn']} by {x['degrees']} about {x['about']}"
                                                         for x in s_) for k, s_ in enumerate(h["solutions"]))
        others = [x["hole"] for x in cl[1:]]
        out["closure"] = (f"{rid} is held by one part only. If the book's picture shows it through another part "
                          f"too: turning parts brings {h['hole']}" + (f" (and {', '.join(others)})" if others else "")
                          + f" onto its line - close_loop('{rid}:c{next(r['i'] for r in rows if r['what'] == 'axle')}',"
                          f" '{h['hole']}', solution=k) ({br}); then slide the axle through (move_part / attach)")


def _seat_key(part, onto, using, to, near, within, color, model, holes, align, to_all, prefer=None, only=False,
              pair=False):
    return json.dumps([part, onto, using, to, near, within if near else None, color, model, holes, align, to_all,
                       prefer, only, pair], default=str)


def _find_seats(s, part, onto, using, to, near, within, color, model, holes, align, to_all, limit, prefer=None,
                only=False, pair=False):
    if isinstance(to, str):
        to = [x.strip() for x in to.split(",") if x.strip()]
    _S["to_were_parts"] = []
    bare_ = [str(t) for t in (to or []) if ":" not in str(t)]
    if bare_:
        # parts named where connectors go: to=[pin_top, pin_seat], to_all=True asked for a beam on both pins and
        # fell over in an unpacking error (a treehouse's swing). The parts are what onto= takes - and to_all=True
        # with onto= keeps the seats that join every one of them
        if len(bare_) < len(to):
            raise ValueError(f"to= names connectors as 'p3:c2' (part p3, connector 2): {bare_} are parts - name "
                             f"their connectors too (connectors('{bare_[0]}') lists them), or give all of them as "
                             f"parts: onto=[...] (to_all=True: a seat joining every one)")
        on_ = [onto] if isinstance(onto, str) else list(onto or [])
        onto = on_ + [t for t in bare_ if t not in on_]
        to = None
        _S["to_were_parts"] = bare_
    tl = [t.replace(":c", ":") for t in to] if to else None
    # an empty list says nothing was named, not "none of them" (using=[] gave "the part has no free connectors
    # here")
    onto, using = (onto or None), (using if using not in ([], (), "") else None)
    ss = s.seats(part, onto=onto, near=near, within=within if near else None, using=using, to=tl,
                 color=color, model=model or None, limit=limit, holes=holes, align=align, to_all=to_all,
                 prefer=prefer, only=only, pair=pair)
    _S["holes_with_holes"] = False
    if not ss and not holes and "no connector of the part fits" in (getattr(s, "seats_info", None) or {}).get("why", ""):
        # nothing of the part goes into those connectors - a panel's holes against a beam's holes. Its holes
        # lined up with theirs is what is meant: seats() said "holes=True also lines up holes with holes", and
        # the designer of a car's body posed sixteen panels by hand instead
        why_ = dict(getattr(s, "seats_info", None) or {})
        ss2 = s.seats(part, onto=onto, near=near, within=within if near else None, using=using, to=tl,
                      color=color, model=model or None, limit=limit, holes=True, align=align, to_all=to_all,
                      prefer=prefer, only=only, pair=pair)
        if ss2:
            ss, _S["holes_with_holes"] = ss2, True
        else:
            s.seats_info = why_
    _S["ball_first"] = False
    if using is None and tl is None and onto and not holes:
        # a ball and its socket: the joint the two are made for comes first. Ranked by joints, a towball's
        # socket plate was stacked on the towball plate by its four studs - and the ball seat was in no list
        # without using= (a farm's trailer hitch: "nothing explained the half-stud offset")
        try:
            balls_ = [k_ for k_, c in enumerate(s.connectors(part)) if c["what"] in ("ball", "ball socket")]
        except Exception:
            balls_ = []
        if balls_:
            info_ = getattr(s, "seats_info", None)
            try:
                sb_ = s.seats(part, onto=onto, near=near, within=within if near else None, using=balls_,
                              color=color, model=model or None, limit=3, align=align, prefer=prefer)
            except Exception:
                sb_ = []
            s.seats_info = info_
            kinds_ = lambda st: [(j[2] if isinstance(j, tuple) else j.get("kind")) for j in st.joints]
            sb_ = [x for x in sb_ if "ball" in kinds_(x)]
            if sb_:
                same_ = lambda a, b: bool(np.allclose(a.m, b.m, atol=0.05))
                ss = [sb_[0]] + [x for x in ss if not same_(x, sb_[0])][:max(0, int(limit) - 1)]
                _S["ball_first"] = True
    _S["last_seats"] = (_seat_key(part, onto, using, to, near, within, color, model, holes, align, to_all, prefer,
                                  only, pair), ss, s.rev)
    return ss


_BALL_FIRST = ("seat 0 joins it by the ball: what a ball and its socket are made for (a towball's socket plate "
               "sits 3.5 studs out from the towball plate's middle - half a stud off its grid, as in the sets); "
               "the seats after it join by studs")


def _to_were_parts(ids, to_all) -> str:
    return (f"to= names connectors (\"p3:c2\": part p3, connector 2); {ids} are parts, taken as onto={ids}"
            + (" - to_all=True: the seats that join every one of them" if to_all else
               " - a seat on any of them (to_all=True: on every one)"))


_HOLES_WITH_HOLES = ("nothing of this part goes into those connectors: these seats line its holes up with theirs "
                     "(what holes=True asks for) - a pin or axle through both joins it")


def _differs(a, b) -> str:
    """How seat b differs from seat a, in words: moved by how much, turned by how much (end for end)."""
    d = b.m[:3, 3] - a.m[:3, 3]
    R = b.m[:3, :3] @ a.m[:3, :3].T
    ang = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
    bits = []
    if np.linalg.norm(d) > 0.5:
        bits.append(f"moved {[round(float(v), 1) for v in d]}")
    if ang > 1:
        bits.append("turned end for end" if abs(ang - 180) < 1 else f"turned {round(ang)} deg")
        ea, eb = getattr(a, "ends", None), getattr(b, "ends", None)
        if ea and eb and abs(ang - 180) < 1:
            # which end now points where (a long pin's collar side, an axle pin's axle end)
            for lab in eb:
                if lab in ea:
                    bits.append(f"{lab} at {eb[lab]} (seat 0: {ea[lab]})")
                    break
    return ", ".join(bits) or "same place (another joint set)"


def _ties(ss) -> int:
    """How many seats are as good as the first (same number of joints, same engagement)."""
    if not ss:
        return 0
    a = ss[0]
    key = lambda q: (getattr(q, "_rk", None), len(q.joints))
    return sum(1 for q in ss if key(q) == key(a) and abs(q.engage - a.engage) < 1e-6)


def _cell_targets(s, onto, cell, level, model) -> list:
    """The studs and holes of the parts named in onto= over the cell [i, k] - their middles within 3 LDU of the
    cell's middle across - and at level L when given (y within 4.5 LDU of -8 L: a stud standing on the face at
    that level, a hole opening there), named as to= takes them. A post office's designer wanted a part put on a
    stud of a slab by its place, and slid it there by its origin (round 34)."""
    if cell is None:
        raise ValueError("level= goes with cell=[i, k]: the cell whose stud or hole the part goes on")
    try:
        i_, k_ = int(cell[0]), int(cell[1])
    except (TypeError, ValueError, IndexError):
        raise ValueError("cell=[i, k]: the cell whose stud or hole the part goes on (place_on_grid's cells)")
    if not onto:
        raise ValueError("cell= picks among the studs and holes of the parts in onto=: name them (onto=[id])")
    onto = [onto] if isinstance(onto, str) else list(onto)
    x_, z_ = 20.0 * i_ + 10.0, 20.0 * k_ + 10.0
    got, here, cells_ = [], set(), set()
    for id_ in onto:
        for c in s.connectors(str(id_), model or None):
            a = c["at"]
            nm = c["i"] if isinstance(c["i"], str) else f"c{c['i']}"
            full = nm if ":" in nm else f"{id_}:{nm}"
            cells_.add((int(np.floor(float(a[0]) / 20.0)), int(np.floor(float(a[2]) / 20.0))))
            if abs(float(a[0]) - x_) <= 3.0 and abs(float(a[2]) - z_) <= 3.0:
                lv_ = round((-float(a[1]) - 2.0) / 8.0, 2) + 0.0      # (a stud's middle stands 2 LDU over its face)
                if level is None or abs(float(a[1]) + 8.0 * float(level)) <= 4.5:
                    got.append(full)
                else:
                    here.add(lv_)
    if got:
        return got
    if here:
        raise KeyError(f"no stud or hole of {', '.join(map(str, onto))} over cell [{i_}, {k_}] at level {level:g}: "
                       f"there are some at level {', '.join(f'{v:g}' for v in sorted(here))}")
    if not cells_:
        raise KeyError(f"{', '.join(map(str, onto))} has no studs or holes")
    ii, kk = [c[0] for c in cells_], [c[1] for c in cells_]
    raise KeyError(f"no stud or hole of {', '.join(map(str, onto))} over cell [{i_}, {k_}]: its connectors lie over "
                   f"cells [{min(ii)}, {min(kk)}] to [{max(ii)}, {max(kk)}]")


@mcp.tool()
def seats(part: str, color: str = "16", onto: list[str] | None = None, using: list[int | str] | None = None,
          to: list[str] | None = None, near: list[float] | None = None, within: float = 40.0,
          model: str = "", limit: int = 12, preview: bool = False,
          lat: float = 30.0, lon: float = 45.0, holes: bool = False, align: list[list[float]] | None = None,
          to_all: bool = False, prefer: list[float] | None = None, only: bool = False, name: str = "",
          step: int = 0, pair: bool = False, cell: list[int] | None = None, level: float | None = None) -> str:
    """Where can `part` (a part number or a submodel name) go? Candidates join the model without
    collisions, ranked by how many connectors they join. preview=True draws them (name: the picture's file
    name, so several previews do not overwrite each other). step= is accepted and ignored (pass it to attach).
    onto: ids of parts to join; using: connector numbers of the new part (see part_info), or for a
    submodel "p12:c3" (connector 3 of its part p12, see connectors(submodel));
    to: target connectors "p3:c2" (part p3, connector 2) - any of them, or all of them with to_all=True;
    near/within: only target connectors passing within `within` LDU of the point `near`, measured to their
    whole length (a point half way along an axle selects that axle), e.g. where the new part should sit.
    cell=[i, k]: only the studs and holes of the onto= parts over that cell (place_on_grid's cells) - and with
    level=L only those at that level (a stud standing on a face at level L, a hole opening there): a lamp under
    the slab's hole over cell [12, 7], attach("4073", "Black", onto=[slab], cell=[12, 7], level=10).
    holes=True also lines holes up with holes (to place parts before the pin or axle that will join them);
    where nothing of the part goes into the targets at all (a panel's holes onto a beam's holes) that is done
    without asking, and `holes_with_holes` says so.
    align=[[local x,y,z],[world x,y,z]] keeps seats that turn that direction of the part onto that world
    direction (e.g. [[0,-1,0],[0,-1,0]] = the part's top stays up; [[1,0,0],[0,0,1]] = its x along world z);
    two pairs fix the pose - as pairs, or four directions in turn - and a direction may be a word: up, down,
    +x ... -z (["up", "up", "+x", "+z"]).
    Rows: `at`/`rot` the pose; `axis` the joint axis; `slide` the free intervals of `offset` along it;
    `offsets` (instead of `slide`) the discrete positions along `axis` (e.g. a pin seated at one of several
    depths); offsets are LDU between the part's joined connector centre and the target connector centre,
    `at` is offset `offset`; `angles` the free turns about it (degrees, counter-clockwise about `axis`,
    0 = this pose). A slide ends where something stops it (an axle's stop, a neighbouring part).
    A hinged part (a door, a lid, a hinge plate, a ladder on a hinge) says `folds`: from the pose shown, how
    far it turns each way (`open`, the roomier way first; the other negative) and which way its far end
    starts to go (`its_far_end_goes`: "up", "down", "+x" ...) - a ladder laid flat that lifts 5 degrees and
    folds 38 down wants the other seat. attach(open=deg) turns it from the pose shown.
    Which way it would point, before attaching: `box` - [[x0, y0, z0], [x1, y1, z1]], what the part would take
    up in the model there (y is down: a claw whose box is above the eave's top stands up from it, one below
    hangs) - and `its_top_faces`: where its own top (LDraw's -y: a brick's studs, a bracket's plate) would
    look, "up", "down", "+x" ... - pick the seat by them, or align= to keep only those.
    preview=True also draws the candidates, numbered, into one picture. If none: `why` says what failed.
    pair=True with using=[a, b] and to=[x, y]: a goes into x and b into y (not the other way round).
    Ranking: most joints first (a seat may also join parts you did not name). only=True keeps seats that join
    nothing but the `onto` parts - or, with to=, the parts those connectors belong to: use it when every part
    the piece should join is named (an axle pin in one hole of a beam, its other end left free).
    prefer=[x,y,z] orders seats making as many joints by how close they put the part to that point (`tied`
    says when several are equally good). attach(...) with the same arguments and seat=k places the k-th;
    seat numbers belong to one listing, so list again after each edit."""
    s = _sess()
    to = [x.strip() for x in to.split(",") if x.strip()] if isinstance(to, str) else to
    if cell is not None or level is not None:
        if to:
            return _j(dict(error="cell= picks the studs and holes of the onto= parts over a cell: leave to= out"))
        to = _cell_targets(s, onto, cell, level, model)
    if align:
        try:                             # (read as attach reads it: pairs, four in turn, words)
            align = [[[float(x) for x in a_], [float(x) for x in b_]] for a_, b_ in _align_pairs(align)]
        except ValueError as e:
            return _j(dict(error=str(e)))
    ss = _find_seats(s, part, onto, using, to, near, within, color, model, holes, align, to_all, limit, prefer, only,
                     pair)
    out = dict(n=len(ss), seats=[_seat_row(k, st, part) for k, st in enumerate(ss)])
    if ss and _S.get("holes_with_holes"):
        out["holes_with_holes"] = _HOLES_WITH_HOLES
    if ss and _S.get("ball_first"):
        out["ball_joint"] = _BALL_FIRST
    if _S.get("to_were_parts"):
        out["to_were_parts"] = _to_were_parts(_S["to_were_parts"], to_all)
    t = _ties(ss)
    if t > 1 and prefer is None:
        out["tied"] = (f"{t} seats tie for best (seats 0-{t - 1}: same joints); pass prefer=[x,y,z], a point where "
                       f"the part should be, to choose; `vs_seat0` in each says how it differs")
        for k in range(1, min(t, len(out["seats"]))):
            out["seats"][k]["vs_seat0"] = _differs(ss[0], ss[k])
    if not ss:
        out["why"] = getattr(s, "seats_info", {}).get("why", "")
    if getattr(s, "seats_info", {}).get("note"):
        out["note"] = s.seats_info["note"]
    if ss and onto and len(onto) == 1:
        try:
            c_ = _not_centred(s, part, ss, onto[0], model or None)
            if c_:
                out["not_centred"] = c_
        except Exception:
            pass
    for k in ("blocked", "next", "close_loop", "nearer_blocked", "tight"):
        if getattr(s, "seats_info", {}).get(k):
            out[k] = s.seats_info[k]
    if preview and ss:
        p = _out_dir() / (f"{name}.png" if name and not name.endswith(".png") else
                          name or f"seats_{part.replace('/', '_')}.png")
        out["picture"] = preview_seats(s, part, ss, p, color=color, model=model or None, lat=lat, lon=lon)
    return _j(out)


@mcp.tool()
def attach(part: str, color: str = "16", onto: list[str] | None = None, seat: int = 0,
           using: list[int | str] | None = None, to: list[str] | None = None, near: list[float] | None = None,
           within: float = 40.0, offset: float | None = None, angle: float | None = None,
           holes: bool = False, align: list | None = None, to_all: bool = False,
           limit: int = 12, step: int = 0, model: str = "", slide_to: list[float] | None = None,
           prefer: list[float] | None = None, only: bool = False, pair: bool = False,
           open: float | None = None, dry_run: bool = False, hang: float | None = None,
           cell: list[int] | None = None, level: float | None = None) -> str:
    """Add `part` at a seat: takes the same arguments as `seats` and places its seat number `seat`
    (default the best). On a chosen stud or hole by its place: cell=[i, k] (and level=L) - the onto= parts'
    studs and holes over that cell (at that level): a lamp under a slab's hole, a flag on a wall's third stud. hang=<degrees>: a thing a figure holds by a handle across it (a case, a bag, a lantern) hangs
    at that angle from straight down - toward the way the figure looks, negative back, 90 held out in front -
    instead of by its own weight (`held`). A thing held a given way: onto=[a figure's hand] with
    align=[its own direction, the world's] (once, or twice for both), a direction [x, y, z] or a word - up, down,
    forward (the way the figure looks), back, +x ... -z: a trophy upright align=["up", "up"], a loudhailer
    pointing ahead align=["up", "up", "-z", "forward"] (the part's own directions are its LDraw ones: most stand
    with -y up; a torch 3959 lies along z). The hand is turned in its wrist and, where that is not enough, the
    arm raised, so that the bar it is held by lies in the clip that way (`held`: by which bar, the arm's and the
    wrist's turns); one undo() takes them back with it. offset= / angle= choose a position within the seat's free slide / turn;
    open=deg turns a hinged part that many degrees from the pose the seat shows (a door shut, a lid down, a
    ladder flat) the way it has room - the seat row's `folds` says how far each way goes and which way the
    part's far end moves; a negative open= turns it the other way. (angle= counts in the seat's own angles,
    in which a door on the far jamb stands shut at 180, not 0.)
    slide_to=[x,y,z] instead says where the part's own origin should be (the `at` of a seat row): the seat
    that brings the origin nearest that point is taken and the part slid along its axis as close as it can go.
    Returns the new id, the seat it used and the verdict (joined parts, collisions). `also_into`: parts the
    seat goes into that to=/onto= did not name (the seat with most joints is taken: a pin's far end in the
    beam behind) - only=True keeps the part in what was named, its other end free. dry_run=True places nothing:
    the same reply - the id it would get, the seat, what it would join and run into - and the model as it was.
    `tight`: no seat was clear of every part around it, and this one is less than 0.9 LDU into one - check()
    calls that tight, not a collision. Onto a figure's hand, a thing held by a handle across it hangs by its own
    weight as near straight down as it is clear (`held` says how, and how to turn it further)."""
    if dry_run:
        # (put in and taken out again, as one change off the undo list: a rail depot's designer placed, checked
        # and undid by hand - round 32)
        s = _sess()
        rev0 = s.rev
        import inspect
        got_ = inspect.unwrap(attach)(part, color=color, onto=onto, seat=seat, using=using, to=to, near=near,
                                      within=within, offset=offset, angle=angle, holes=holes, align=align,
                                      to_all=to_all, limit=limit, step=step, model=model, slide_to=slide_to,
                                      prefer=prefer, only=only, pair=pair, open=open, dry_run=False, hang=hang,
                                      cell=cell, level=level)
        try:
            out_ = json.loads(got_)
        except Exception:
            return got_
        if s.rev != rev0 and "error" not in out_:
            s.undo()
            if s._redo:
                s._redo.pop()
            out_ = dict(dry_run="nothing was placed: this is what attach() would give", **out_)
            out_["rev"] = s.rev
        return _j(out_)
    s = _sess()
    to = [x.strip() for x in to.split(",") if x.strip()] if isinstance(to, str) else to
    if cell is not None or level is not None:
        if to:
            return _j(dict(error="cell= picks the studs and holes of the onto= parts over a cell: leave to= out"))
        to = _cell_targets(s, onto, cell, level, model)
    if isinstance(onto, list) and len(onto) == 1 and not to and not align and slide_to is None and hang is None and \
            seat == 0 and \
            offset is None and angle is None and cell is None and near is None and _neck_wear(s, part) is not None:
        # a backpack, airtanks or a cape onto a figure's torso with its head on: between the two, as the sets have it
        try:
            worn_ = _wear_on_neck(s, part, color, onto[0], model, step)
        except Exception:
            worn_ = None
        if worn_ is not None:
            return _j(worn_)
    if align and onto and len(onto) == 1 and not to and slide_to is None and hang is None and seat == 0:
        # a thing in a figure's hand, turned as asked: the hand turned in its wrist, the arm raised where it must be
        try:
            held_ = _hold_aligned(s, part, color, onto[0], align, using, model, step)
        except ValueError as e:
            return _j(dict(error=str(e)))
        except Exception:
            held_ = None
        if held_ is not None:
            return _j(held_)
    if align:
        try:
            align = [[[float(x) for x in a_], [float(x) for x in b_]] for a_, b_ in _align_pairs(align)]
        except ValueError as e:
            return _j(dict(error=str(e)))
    last = _S.get("last_seats")
    key = _seat_key(part, onto, using, to, near, within, color, model, holes, align, to_all, prefer, only, pair)
    if last and last[0] == key and last[2] == s.rev and seat < len(last[1]):
        ss = last[1]
    else:
        ss = _find_seats(s, part, onto, using, to, near, within, color, model, holes, align, to_all,
                         max(limit, seat + 1), prefer, only, pair)
    holes_only = bool(_S.get("holes_with_holes")) and bool(ss)
    ball_first = bool(_S.get("ball_first")) and bool(ss) and seat == 0
    if seat >= len(ss):
        info_ = getattr(s, "seats_info", {})
        # (all that seats() would say about why: what the nearest candidates run into and by how much, what
        # else could be tried - a second call to learn the reason is a call wasted)
        more_ = {k_: info_[k_] for k_ in ("blocked", "next", "nearer_blocked", "note") if info_.get(k_)}
        # (the reason is in the error itself where there is no seat at all: two designers running printed
        # `error` and never saw `why` - "only 0 seats", thirty times over, for holes that were axle holes,
        # were not in line, or had an axle in them already)
        why_ = info_.get("why", "")
        if not ss and why_ == "the part has no free connectors here":
            try:
                none_at_all = not s.connectors(s._part_name(part))
            except Exception:
                none_at_all = False
            if none_at_all:
                # (a book 33009-f1 and a violin 69947 put in a figure's hand: "no free connectors here" sent a town
                # square's designer looking for what was in the way - round 32)
                why_ = (f"{part} has no connector at all: nothing of its shape is a stud, a hole, a bar or a clip that "
                        f"brickcad knows" + (f" - {_HOLD_INSTEAD[_base_part(part)]}"
                                             if _base_part(part) in _HOLD_INSTEAD else ""))
        if not ss and slide_to is not None:
            # slide_to past the end of the shaft it is to go on: said first - "all 8 candidate seats collide, most
            # often with p17" sent a fire station's designer looking for what was in the way of a hand wheel
            # whose axle was too short (round 34)
            pe_ = _past_shaft_end(s, part, onto, to, slide_to, model)
            if pe_:
                more_["past_its_end"] = pe_[0]
                why_ = pe_[1] + (f" (the seats it has: {why_})" if why_ else "")
        err_ = f"only {len(ss)} seats" + (f": {why_}" if why_ and not ss else "")
        if ss:
            # (seat=1 taken for the part's second pin: "only 1 seats" said nothing of what the one seat was - a
            # station's designer wanted a 4600's other wheel pin; round 31)
            err_ += (f" - seat= numbers the places this listing found, 0 to {len(ss) - 1}, best first, not the "
                     f"connectors of either part: seat 0 joins {', '.join(_seat_row(0, ss[0], part).get('to') or []) or 'nothing'}; "
                     f"to=['<id>:c<k>'] names the connector it should go to")
        if info_.get("close_loop"):
            return _j(dict(error=err_, why=why_, close_loop=info_["close_loop"], **more_))
        return _j(dict(error=err_, why=why_ or (
            "seat numbers belong to the listing made with the same arguments (onto/to/using/...): list seats with "
            "exactly these arguments and pick from that list"), **more_))
    if slide_to is not None and offset is None and seat == 0 and prefer is None and len(ss) >= max(int(limit), 1):
        # the seats looked at were the first `limit` of the part's - the one nearest slide_to may be past them: a
        # round plate put under a slab by slide_to went on studs 40 to 140 LDU away, one over a wall top in the
        # storey below (a post office's designer, round 34). Where none of them comes within 10 LDU, all are
        # looked at, nearest first
        try:
            P_ = np.asarray(slide_to, float)

            def od_(st0):
                o = s.offset_toward(part, st0, slide_to)
                q = st0.pick(o, angle) if o is not None else st0
                return float(np.linalg.norm(q.m[:3, 3] - P_))
            best_ = min(od_(x) for x in ss[:12])
            if best_ > 10.0:
                ss2 = _find_seats(s, part, onto, using, to, near, within, color, model, holes, align, to_all,
                                  400, [float(v) for v in slide_to], only, pair)
                d2_ = [od_(x) for x in ss2[:12]]
                if d2_ and min(d2_) < best_ - 2.0:
                    k2_ = int(np.argmin(d2_))
                    ss = [ss2[k2_]] + [x for i_, x in enumerate(ss2) if i_ != k2_]
        except Exception:
            pass
    switched = None
    if slide_to is not None and offset is None and seat == 0 and len(ss) > 1:
        # slide_to names where the part's origin should be: the seat that brings it nearest is taken (the default
        # seat may not reach the point at all; two seats one hole apart differ only in this)
        P_ = np.asarray(slide_to, float)
        def origin_d(st0):
            o = s.offset_toward(part, st0, slide_to)
            q = st0.pick(o, angle) if o is not None else st0
            return float(np.linalg.norm(q.m[:3, 3] - P_))
        try:
            od = [origin_d(x) for x in ss[:12]]
            k2 = int(np.argmin(od))
            if k2 != 0 and od[0] > od[k2] + 2.0:
                switched = (k2, round(od[0], 1))
                seat = k2
        except Exception:
            pass
    if slide_to is not None and offset is None:
        offset = s.offset_toward(part, ss[seat], slide_to)
    slid_near, want_near = False, None
    near_ = near if near is not None else prefer
    if near_ is not None and slide_to is None and offset is None and getattr(ss[seat], "free_slide", False):
        # near= says where the part is wanted: on a seat that slides (a rim on its axle, a gear on a shaft) it is
        # slid as near that point as it goes, not left where the seat happens to be listed (a rim asked for at
        # the axle's end went on at its middle, 76 LDU away). prefer= the same (a station's coach wheel asked for
        # at z=50 on its axle went on at z=0: prefer= only ordered the seats; round 31)
        try:
            o_ = s.offset_toward(part, ss[seat], near_)
            want_near = o_
            if o_ is not None and abs(float(o_) - float(getattr(ss[seat], "offset0", 0.0))) > 0.5:
                offset, slid_near = o_, True
        except Exception:
            pass
    if near_ is not None and angle is None and open is None and slide_to is None and align is None and hang is None:
        # ... and of its turns about the seat's axis (a 157.5-degree bend on a cross axle has four), the one that
        # brings the part's middle nearest the point: a bouquet's bends leaned the way they were listed, toward -z
        # or +z, asked toward +x (round 37)
        try:
            sp_ = sorted({float(a_) for _, a_, _ in (getattr(ss[seat], "members", None) or [])})
            if len(sp_) > 1 and not getattr(ss[seat], "keep_turn", False):
                f_ = s.doc().scope.flat(s._part_name(part))
                lo_, hi_ = f_.bbox()
                c_ = (np.asarray(lo_, float) + np.asarray(hi_, float)) / 2
                p_ = np.asarray(near_, float)
                dist_ = lambda st_: float(np.linalg.norm(st_.m[:3, :3] @ c_ + st_.m[:3, 3] - p_))
                d0_ = dist_(ss[seat].pick(offset, None))
                best_ = min(((dist_(ss[seat].pick(offset, a_)), a_) for a_ in sp_), key=lambda t: t[0])
                if best_[0] < d0_ - 0.5:
                    angle = best_[1]
        except Exception:
            pass
    opened, open_way, open_note = None, None, ""
    if open is not None and angle is None:
        a0_ = float(getattr(ss[seat], "angle0", 0.0) or 0.0)
        ways_ = _fold_ways(ss[seat])
        if ways_:
            room_, sign_, _end = ways_[0] if float(open) >= 0 else ways_[1]
            open_way = (sign_, room_)
            angle = (a0_ + sign_ * abs(float(open))) % 360
            opened = float(open)
        elif getattr(ss[seat], "free_spin", False):
            angle = (a0_ + float(open)) % 360
            opened, open_way = float(open), (1, 360.0)
        else:
            open_note = "this seat does not turn: open was ignored"
    st = ss[seat].pick(offset, angle)
    from .session import _joint_dicts
    st.owners = getattr(ss[seat], "owners", None)
    _joint_dicts(st)
    rid = s.add(part, color, m=st.m, step=step or None, model=model or None)
    _S.pop("last_seats", None)
    row = _seat_row(seat, ss[seat])                 # the seat as listed, then where it was placed in it
    row["at"] = [round(float(v), 2) for v in st.m[:3, 3]]
    row["rot"] = _rot(st.m)
    if angle is not None:
        row["angle"] = angle
    if row.get("ends"):                             # where the shaft's ends are after offset/angle
        s._annotate_ends(part, [st])
        if getattr(st, "ends", None):
            row["ends"] = st.ends
    ax = getattr(ss[seat], "axis", None)
    if ax is not None and getattr(ss[seat], "free_slide", False):
        row["offset"] = round(float(getattr(ss[seat], "offset0", 0.0)) +
                              float((st.m[:3, 3] - ss[seat].m[:3, 3]) @ ax), 2)
    out = dict(id=rid, rev=s.rev, at=row.get("at"), seat=row, verdict=s.verdict(rid, model or None, scene=True))
    if holes_only:
        out["holes_with_holes"] = _HOLES_WITH_HOLES
    if ball_first:
        out["ball_joint"] = _BALL_FIRST
    if _S.get("to_were_parts"):
        out["to_were_parts"] = _to_were_parts(_S["to_were_parts"], to_all)
    if (to or onto) and not only:
        # the seat with most joints is taken: said when it goes into a part nobody named (an axle pin asked
        # into one hole of a lip went on into the beam behind it - no end was left for what was to go on it)
        named_ = {str(x).split(":")[0].split(".")[0] for x in list(to or []) + ([onto] if isinstance(onto, str) else list(onto or []))}
        extra_ = sorted({str(x).split(".")[0] for x in (row.get("to") or [])} - named_)
        if extra_ and offset is None and not slide_to and ax is not None and getattr(ss[seat], "free_slide", False):
            # a bar slid on down the hollow of a column of round bricks, into every brick under the one named, and
            # stood out of its top by 12 LDU - no room left for the sign to go on it (round 32's street block). A
            # bar held by friction holds at any depth: slid back along its axis to where it goes into the parts
            # named and no others, as deep as that allows (pins and axles going on into the next beam are left)
            try:
                kinds_ = {str(j_.get("kind")) for j_ in st.joints if isinstance(j_, dict)}
                if kinds_ and kinds_ <= {"bar"}:
                    ref_ = s.find(rid, model or None)
                    m0_ = np.asarray(ref_.m, float).copy()
                    u_ = np.asarray(ax, float) / max(float(np.linalg.norm(ax)), 1e-9)
                    got_ = None
                    for d_ in sorted({k * 0.5 for k in range(-240, 241) if k}, key=abs):
                        ref_.m = m0_.copy()
                        ref_.m[:3, 3] = m0_[:3, 3] + u_ * d_
                        s._doc_cache = None
                        v_ = s.verdict(rid, model or None)
                        j_ = {str(k).split(".")[0] for k in (v_.get("joined") or {})}
                        if j_ and j_ <= named_ and not v_.get("collisions"):
                            got_ = d_
                            break
                    if got_ is None:
                        ref_.m = m0_
                        s._doc_cache = None
                    else:
                        out["kept_to_the_parts_named"] = dict(
                            slid_ldu=got_, would_have_gone_into=extra_,
                            what=f"it slides in its hole and went on into {', '.join(extra_[:4])} too: slid back "
                                 f"{abs(got_):g} LDU along its axis, it goes into the parts named only (offset= or "
                                 f"slide_to= puts it elsewhere along it)")
                        out["at"] = [round(float(v), 2) + 0.0 for v in ref_.m[:3, 3]]
                        row["at"] = out["at"]
                        if "offset" in row:
                            row["offset"] = round(float(row["offset"]) + float(got_), 2)
                        row["to"] = [x for x in (row.get("to") or []) if str(x).split(".")[0] in named_]
                        out["verdict"] = s.verdict(rid, model or None, scene=True)
                        extra_ = []
            except Exception:
                pass
        if extra_:
            out["also_into"] = extra_
    # a hole that grips its shaft by a sliver: a gear slid onto the stub of an axle behind a wall holds, by the
    # numbers - say how little
    try:
        own_ = {c_["i"]: c_ for c_ in s.connectors(part) if not isinstance(c_["i"], str)}
        weak_ = []
        for j_ in st.joints:
            if isinstance(j_, dict) and j_.get("kind") in ("axle", "pin") and isinstance(j_.get("conn"), int):
                oc_ = own_.get(j_["conn"], {})
                if ":M" in str(oc_.get("spec", "")):
                    continue                    # the new part is the shaft: a hole it passes through holds it by
                                                # the hole's own length, however long the shaft (the crane run
                                                # was warned for every axle through a brick)
                L_ = float(oc_.get("length", 0.0))
                e_ = float(j_.get("engage", L_))
                if L_ >= 8.0 and e_ < 0.5 * min(L_, 40.0) - 1e-6:
                    weak_.append(f"{j_['to']} holds it by {e_:.1f} LDU of its {L_:g} LDU")
        if weak_:
            out["barely_on"] = ("; ".join(weak_[:3]) + ": the shaft ends inside it. Slide it further on (offset= / "
                                "slide_to=, which names where the part's ORIGIN goes) or use a longer shaft")
    except Exception:
        pass
    if getattr(s, "seats_info", {}).get("tight"):
        out["tight"] = s.seats_info["tight"]
    nb = getattr(s, "seats_info", {}).get("nearer_blocked") if near is not None and seat == 0 else None
    if nb:
        shallow_ = all(float(b_["depth"]) < 0.9 for b_ in nb["blocked_by"])
        out["warning"] = (f"the seat nearest near= ({nb['from_near']} LDU from it, part at {nb['at']}) is not free: it "
                          f"collides with " + ", ".join(f"{b_['part']} ({b_['depth']} LDU)" for b_ in nb["blocked_by"]) +
                          (" - less than 0.9 LDU, which check() calls tight: the seat search takes such a seat only "
                           "when none is clear (add_part() or place_on_grid() there is judged as check() judges)"
                           if shallow_ else "") +
                          f". The part went to another seat, {nb['offered_from_near']} LDU from near=, at {row.get('at')}: "
                          f"undo() unless that is where you want it")
    pb = getattr(s, "seats_info", {}).get("prefer_blocked") \
        if near is None and prefer is not None and seat == 0 and offset is None and slide_to is None else None
    if pb and "warning" not in out:
        # (a windscreen asked for over a car's cowl went on turned round over its bonnet, the driver's helmet
        # 0.9 LDU into the pose asked for, and nothing said so - found in the pictures; round 37)
        shallow_ = all(float(b_["depth"]) < 0.9 for b_ in pb["blocked_by"])
        out["warning"] = (f"the pose that puts the part's middle nearest prefer= ({pb['from_prefer']} LDU from it, the "
                          f"part at {pb['at']}, joining {pb['joints']}) is not free: it collides with " +
                          ", ".join(f"{b_['part']} ({b_['depth']} LDU)" for b_ in pb["blocked_by"]) +
                          (" - less than 0.9 LDU: move that part a little, or the one this joins" if shallow_ else "") +
                          f". The part went to another seat, its middle {pb['offered_from_prefer']} LDU from prefer=, "
                          f"at {row.get('at')}: undo() unless that is where you want it")
    po_ = getattr(s, "seats_info", {}).get("prefer_off") \
        if near is None and prefer is not None and seat == 0 and offset is None and slide_to is None else None
    if po_ and "warning" not in out:
        out["warning"] = (f"its middle is {po_['across']:g} LDU across from prefer= (at {po_['middle']}): no seat that "
                          f"joins as much puts it nearer - connectors() of the part shows where its holes are (a 2 x 2 "
                          f"round tile has none in its middle: on one stud it goes on by a corner). undo() unless that "
                          f"is where you want it")
    if want_near is not None and "warning" not in out and "offset" in row and \
            abs(float(row["offset"]) - float(want_near)) > 2.5:
        # (a gear asked for near a point on an axle "landed at the axle's end": as near as it goes, and
        # nothing said how far that was from the point)
        # (the argument asked by: a dormitory's builder gave prefer= and heard of near= - round 35)
        nw_ = "near=" if near is not None else "prefer="
        out["warning"] = (f"it stands {abs(float(row['offset']) - float(want_near)):.1f} LDU along its shaft from "
                          f"{nw_} (at offset {float(row['offset']):g}; {nw_} is at offset {float(want_near):.1f}, and "
                          f"the shaft is free at {row.get('slide')}): the shaft ends before that place or something on "
                          f"it is in the way. undo() unless this is where you want it")
    notes = []
    if onto and not isinstance(onto, str) and len(onto) >= 2:
        # onto=[a, b] takes a seat on any of them: said when the seat taken leaves one of them out (a plate
        # asked onto a guide and a pole went under the deck on three other plates' tubes, "ok")
        tops_ = lambda xs: {str(x).split(".")[0] for x in xs}
        left_ = [o for o in onto if str(o).split(".")[0] not in tops_(row.get("to") or [])]
        if left_:
            notes.append(f"this seat joins {sorted(tops_(row.get('to') or []))}: not {left_}, which onto= also named. "
                         f"onto= takes a seat on any of the parts named - to_all=True keeps only the seats that "
                         f"join every one of them (or name the connectors: to=[...], to_all=True)")
    if slid_near:
        notes.append("slid along its seat to as near `near` as it goes (offset= or slide_to= say otherwise)")
    why_not_there = ""
    if offset is not None and "offset" in row and abs(row["offset"] - float(offset)) > 0.5 and not slid_near:
        why = ""
        try:
            # what is in the way at the asked place: try the part there for a moment (no undo step)
            ref_ = s.find(rid, model or None)
            keep_ = ref_.m.copy()
            ref_.m = keep_.copy()
            ref_.m[:3, 3] = keep_[:3, 3] + np.asarray(ax, float) * (float(offset) - row["offset"])
            s._doc_cache = None
            cols_ = s.verdict(rid, model or None).get("collisions", [])
            ref_.m = keep_
            s._doc_cache = None
            ids_, deep_, stud_ = [], {}, {}
            for c_ in cols_:
                o_ = c_["b"] if c_["a"] == rid else c_["a"]
                if o_ not in ids_:
                    ids_.append(o_)
                deep_[o_] = max(deep_.get(o_, 0.0), float(c_.get("depth") or 0.0))
                if "'s stud at" in str(c_.get("why", "")) and str(c_.get("why", "")).startswith(str(o_)):
                    stud_[o_] = True
            if ids_:
                def nm(i_):
                    try:
                        n_ = f"{i_} ({s.find(i_.split('.')[0], model or None).name[:-4]})"
                    except Exception:
                        n_ = i_
                    # (how far, and a stud standing up into it: a fire station's worm was sent 80 LDU out of the
                    # gap between its supports by a plate's stud 0.9 LDU into it - round 34)
                    return n_ + (f" by {deep_[i_]:.1f} LDU" if deep_.get(i_) else "") + \
                        (" - a stud of it runs into the part: a tile there instead leaves the place free" if stud_.get(i_) else "")
                why = "; at the asked offset it would collide with " + ", ".join(nm(i_) for i_ in ids_[:3])
                why_not_there = "there it would collide with " + ", ".join(nm(i_) for i_ in ids_[:3])
        except Exception:
            pass
        notes.append(f"asked offset {offset}, placed at {row['offset']} (the nearest free position: see slide)" + why)
    if offset is not None and "offset" not in row and ax is not None:
        offs = row.get("offsets")
        if offs:
            # discrete positions (a pin's depths): the one taken is the member nearest the asked offset
            near_ = min(offs, key=lambda o: abs(o - float(offset)))
            if abs(near_ - float(offset)) > 0.5:
                notes.append(f"asked offset {offset}; this seat's positions are {offs}: took {near_}")
        else:
            notes.append("this seat does not slide: offset was ignored")
    if open_note:
        notes.append(open_note)
    if angle is not None:
        if ax is None:
            notes.append("this seat does not turn: angle was ignored")
        else:
            from scipy.spatial.transform import Rotation
            rv = Rotation.from_matrix(st.m[:3, :3] @ ss[seat].m[:3, :3].T).as_rotvec()
            got = float(np.degrees(rv @ np.asarray(ax, float))) + float(getattr(ss[seat], "angle0", 0.0) or 0.0)
            if opened is not None:
                # open= counts from the pose the seat shows, the way it has room
                d_ = ((got - float(getattr(ss[seat], "angle0", 0.0) or 0.0) + 180) % 360 - 180) * open_way[0]
                row["opened"] = round(d_ if opened >= 0 else -d_, 1)
                if abs(abs(d_) - abs(opened)) > 1.0:
                    notes.append(f"asked open={opened:g}: it turns only {open_way[1]:g} degrees that way from the pose "
                                 f"shown (folds), and stands {abs(d_):.1f} open")
            elif abs((got - float(angle) + 180) % 360 - 180) > 1.0:
                notes.append(f"asked angle {angle}: not free there, placed at {round(got % 360, 1)}, the nearest that is "
                             f"(free: {row.get('angles', 'none')})")
            if "angle" in row:
                row["angle"] = round(got % 360, 2)
            if align:
                # angle= turns the part about the seat's axis after align= chose the seat: does it still point
                # the way that was asked?
                try:
                    pairs_ = [align] if isinstance(align[0][0], (int, float)) else list(align)
                    for own_d, world_d in pairs_:
                        a_ = st.m[:3, :3] @ (np.asarray(own_d, float) / np.linalg.norm(own_d))
                        w_ = np.asarray(world_d, float) / np.linalg.norm(world_d)
                        off_ = float(np.degrees(np.arccos(np.clip(float(a_ @ w_), -1.0, 1.0))))
                        if off_ > 10.0:
                            notes.append(f"align asked the part's {list(own_d)} toward {list(world_d)}, but with angle={angle} "
                                         f"it points {[round(float(v), 2) for v in a_]} ({off_:.0f} degrees off): angle= turns it "
                                         f"about the seat's axis after align= chose the seat - leave angle out to keep the "
                                         f"alignment (this seat's free angles: {row.get('angles', 'one')})")
                            break
                except Exception:
                    pass
    if notes:
        out["note"] = "; ".join(notes)
    if offset is not None and "offset" in row and abs(row["offset"] - float(offset)) > 10.0 and not slid_near:
        # a part that ends up far from where it was asked is rarely what was meant (a gear sent to the other
        # end of an axle with ok: true and only a note): say it where it cannot be missed. (Not for near=:
        # that names a neighbourhood, and the seat it found there is the answer - a knob seated on the hole
        # asked for was told "placed 24 LDU from where you asked ... undo()")
        pe_ = _past_shaft_end(s, part, onto, to, slide_to, model) if slide_to is not None and not why_not_there \
            else None
        if pe_:
            out["past_its_end"] = pe_[0]
        out["warning"] = (f"placed {abs(row['offset'] - float(offset)):.0f} LDU along its axis from where you asked "
                          f"({why_not_there or (pe_[1] if pe_ else 'the asked place is not free')}): undo() unless "
                          f"this is what you want")
    t = _ties(ss)
    if switched:
        out["note"] = (out.get("note", "") + "; " if out.get("note") else "") + (
            f"seat {switched[0]} taken: the first seat brings the part's origin no nearer than {switched[1]} LDU "
            f"to slide_to")
    if slide_to is not None and not out.get("error"):
        try:
            across_ = _off_slide_to(s, rid, row, slide_to, out, model)
        except Exception:
            across_ = None
        if across_:
            out["off_slide_to"] = across_
    if prefer is not None and seat == 0 and len(ss) > 1:
        # prefer orders only seats with as many joints: say when a seat with fewer is much nearer the point
        p_ = np.asarray(prefer, float)
        dd = [float(np.linalg.norm(x.m[:3, 3] - p_)) for x in ss[:12]]
        k_ = int(np.argmin(dd))
        if k_ != 0 and dd[0] - dd[k_] > 10.0:
            out["note"] = (out.get("note", "") + "; " if out.get("note") else "") + (
                f"seat 0 joins more parts but sits {dd[0]:.0f} LDU from prefer; seat {k_} "
                f"({len(ss[k_].joints)} joints) sits {dd[k_]:.0f} LDU from it: seat={k_} takes that one "
                f"(prefer only orders seats with as many joints)")
    if onto and angle is None and slide_to is None and align is None and not out.get("error"):
        try:
            held_ = _hang_in_hand(s, rid, model, want=hang)
        except Exception:
            held_ = None
        if held_:
            out["held"] = held_
            ref_ = s.find(rid, model or None)
            out["at"] = row["at"] = [round(float(v), 2) + 0.0 for v in ref_.m[:3, 3]]
            row["rot"] = _rot(ref_.m)
            out["verdict"] = s.verdict(rid, model or None, scene=True)
    if (angle is None and not out.get("error") and not out.get("held") and getattr(ss[seat], "free_spin", False)
            and isinstance(row.get("angles"), list)):
        # (a ladder clipped to a chimney's handle lay flat at the seat's own angle and the reply's top said
        # nothing of it - its designer had wanted it hanging down, round 35): which way it points, and the turns
        try:
            fo_ = _folds(part, ss[seat]) or []
            now_ = _far_end_now(part, ss[seat])
            ways_ = "; ".join(f"open={x['open']:g} swings its far end {x['its_far_end_goes']}" for x in fo_
                              if x.get("its_far_end_goes"))
            out["turns"] = (f"it turns on this seat and stands at the seat's own angle {row.get('angle', 0):g}"
                            + ((f", its far end {'pointing ' + now_ if now_ in ('up', 'down') else 'toward ' + now_}")
                               if now_ else "")
                            + (f" - {ways_}" if ways_ else "")
                            + " (open= places it turned; turn_joint() turns it after)")
        except Exception:
            pass
    _renumbered_note(s, part, out)
    _closure_note(s, rid, out, model)
    if seat == 0 and t > 1 and prefer is None and near is None and not slide_to:
        # only when the first of several equal seats was taken by default (a seat picked by number is a choice)
        out["tied"] = (f"seat 0 of {t} equally good seats was taken: seats(...) shows how the others differ "
                       f"(vs_seat0); prefer=[x,y,z] or seat=k chooses")
    return _j(out)


def _off_slide_to(s, rid, row, slide_to, out, model):
    """slide_to across the seat's axis from where the part went: no seat of it comes nearer, said with how far
    (a clock's dish asked to the middle of a 2 x 2 plate went on one of its studs, 14 LDU off, and the face over it
    was off centre - a post office's designer found it in a render; a jumper there was the mend, round 34)."""
    at_ = np.asarray(out.get("at") or row.get("at"), float)
    v_ = np.asarray(slide_to, float) - at_
    ax_ = row.get("axis")
    if ax_ is not None:
        a_ = np.asarray(ax_, float)
        a_ = a_ / max(float(np.linalg.norm(a_)), 1e-9)
        v_ = v_ - a_ * float(v_ @ a_)
    d_ = float(np.linalg.norm(v_))
    if d_ <= 5.0:
        return None
    got_ = dict(ldu=round(d_, 1), what=f"its origin is {d_:.0f} LDU across from slide_to: no seat of it comes nearer "
                                       f"(slide_to slides it along its seat's axis, and chooses among seats)")
    j_ = (out.get("verdict") or {}).get("joined") or {}
    if len(j_) == 1:
        (tid_, kinds_), = j_.items()
        if sum(int(n_) for n_ in kinds_.values()) == 1:
            try:
                n_up = sum(1 for r_ in s.connectors(tid_, model or None) if r_.get("what") == "stud")
            except Exception:
                n_up = 0
            if n_up >= 2:
                got_["what"] += (f" - it is held by one stud of {tid_}, and the middle between its studs has none: a "
                                 f"jumper there (87580 on 2 x 2, 15573 on 1 x 2) gives it a stud in the middle")
    return got_


_HOLD_INSTEAD = {
    "33009": "the book a figure holds is 24324 (its base: the spine a bar the hand takes) with a cover 24093 on its "
             "hinge - attach('24324', onto=[<hand>]), then attach('24093', onto=[<the base>])",
}
_HOLD_INSTEAD["61976"] = ("the satchel has nothing a hand or a stud can hold: a bag a figure carries by its handle is "
                          "93092 (a basket), 4449 (a briefcase) or 37178-f1 (a suitcase) - attach('93092', "
                          "onto=[<hand>]); set down, 61976 can lie loose (loose_on_purpose)")
_HOLD_INSTEAD["33009-f1"] = _HOLD_INSTEAD["33009-f2"] = _HOLD_INSTEAD["33009"]


def _base_part(part):
    p_ = str(part).lower()
    return p_[:-4] if p_.endswith(".dat") else p_


def _hang_in_hand(s, rid, model="", want=None):
    """A thing a figure holds by a bar across it - a case's handle, a bag's, a lantern's, a bucket's - hangs by its
    own weight: it is turned about that bar in the hand's clip until its middle is lowest, or as near that as it is
    clear of what is round it (a case whose bottom meets the floor tilts back from it: a case pulled along). A
    shaft held along its length - a sword, a torch, a violin's neck - has its middle on the bar: nothing turns.
    (A station's suitcase was held straight up over its traveller's head, and nothing said how to turn it in the
    hand - round 32.) Returns the reply's `held`, or None where rid is not in a hand by a bar alone.
    want: degrees from straight down to hang it at instead, toward the way the figure looks (attach(hang=); round
    33's block B: "control over which way a held item hangs" - its most missed)."""
    from .shape import _title
    mn = model or None
    joined = s.verdict(rid, mn).get("joined") or {}
    if len(joined) != 1:
        return None
    (hid, kinds), = joined.items()
    if set(kinds) != {"clip"}:
        return None
    scope = s.doc().scope
    if "Minifig Hand" not in _title(s, scope, s.find(hid, mn).name):
        return None
    ref = s.find(rid, mn)
    clips = [c for c in s.connectors(hid, mn) if c.get("what") == "clip"]
    bars = [c for c in s.connectors(rid, mn) if c.get("what") == "bar"]
    if not clips or not bars:
        return None
    cp = np.asarray(clips[0]["at"], float)

    def off_(c):
        a, d = np.asarray(c["at"], float), np.asarray(c["axis"], float)
        d = d / np.linalg.norm(d)
        w = cp - a
        return float(np.linalg.norm(w - d * (w @ d)))
    bar = min(bars, key=off_)
    if off_(bar) > 2.0:
        return None
    ax = np.asarray(bar["axis"], float)
    ax = ax / np.linalg.norm(ax)
    w0 = cp - np.asarray(bar["at"], float)
    p0 = np.asarray(bar["at"], float) + ax * (w0 @ ax)            # the grip's point on the bar, in the clip
    fl = scope.flat(ref.name) if scope.file(ref.name) is not None else s.lib.flat(ref.name)
    if fl is None:
        return None
    lo, hi = fl.bbox()
    M0 = ref.m.copy()
    c0 = M0[:3, :3] @ ((lo + hi) / 2) + M0[:3, 3] - p0              # the part's middle from the grip
    # held by a handle well away from its middle (a case 0.44 of its size from it, a briefcase 0.31), not along a
    # shaft or at its middle (a shield 0.20, a radio 0.14, a violin's neck 0.08, a torch 0.04): those stay as placed
    if float(np.linalg.norm(c0 - ax * (c0 @ ax))) < max(8.0, 0.25 * float(max(hi - lo))):
        return None
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    rot_ = lambda t: np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * (K @ K)
    degs = list(range(0, 360, 5))
    ys = [float((rot_(np.radians(d)) @ c0)[1]) for d in degs]     # +y is down
    best = degs[int(np.argmax(ys))]

    def pose(d):
        R_ = rot_(np.radians(d))
        M = M0.copy()
        M[:3, :3] = R_ @ M0[:3, :3]
        M[:3, 3] = R_ @ (M0[:3, 3] - p0) + p0
        ref.m = M
        s._doc_cache = None
    if want is not None:
        # the way the figure looks: its torso's front, the torso on the arm the hand is on
        fwd = None
        try:
            for x in (s.verdict(hid, mn).get("joined") or {}):
                for y in (s.verdict(x, mn).get("joined") or {}):
                    if "Minifig Torso" in _title(s, scope, s.find(y, mn).name):
                        fwd = s.find(y, mn).m[:3, :3] @ np.array([0.0, 0.0, -1.0])
                        break
                if fwd is not None:
                    break
        except Exception:
            fwd = None
        if fwd is None:
            fwd = np.array([0.0, 0.0, -1.0])
        sg = 1.0 if float((rot_(np.radians(best + 10)) @ c0) @ fwd) >= float((rot_(np.radians(best - 10)) @ c0) @ fwd) \
            else -1.0
        d_ = (best + sg * float(want)) % 360
        pose(d_)
        hits_ = sorted({c["b"] if c["a"] == rid else c["a"] for c in s.verdict(rid, mn).get("collisions", [])})[:4]
        return dict(turned=float(d_ if d_ <= 180 else d_ - 360), unit="degrees about the bar in the hand",
                    hangs=f"{float(want):g} degrees from straight down, toward the way the figure looks"
                          + (" (negative: back)" if float(want) < 0 else ""),
                    **({"runs_into": hits_} if hits_ else {}))
    clear_ = lambda: not s.verdict(rid, mn).get("collisions")
    order = [best] + [d % 360 for k in range(5, 185, 5) for d in (best - k, best + k)]
    took, stopped = None, []
    for d in order:
        pose(d)
        if clear_():
            took = d
            break
        if d == best:
            stopped = sorted({c["b"] if c["a"] == rid else c["a"] for c in s.verdict(rid, mn).get("collisions", [])})[:3]
    if took is None:
        ref.m = M0
        s._doc_cache = None
        return None
    if took == 0:
        return dict(hangs="it hangs from the hand as it was placed",
                    turn_it=f"turn_joint('{rid}', about='{hid}', angle=<degrees>) turns it in the hand")
    off = min(abs(took - best), 360 - abs(took - best))
    fig_ = lambda x: _title(s, scope, s.find(x, mn).name).startswith("Minifig")
    own_ = [x for x in stopped if fig_(x)]
    other_ = [x for x in stopped if not fig_(x)]
    what_ = "; ".join(([f"what is round it ({', '.join(other_)}): it rests against it, as a case pulled along"]
                       if other_ else []) +
                      ([f"the figure's own {', '.join(_title(s, scope, s.find(x, mn).name).replace('Minifig ', '').lower() for x in own_)}"]
                       if own_ else []))
    got = dict(turned=float(took if took <= 180 else took - 360), unit="degrees about the bar in the hand",
               hangs=("straight down from the hand, by its own weight" if off == 0 else
                      f"{off} degrees short of straight down, the nearest that is clear - in the way straight "
                      f"down: {what_ or 'what is round it'}"),
               turn_it=(f"turn_joint('{rid}', about='{hid}', angle=<degrees>) turns it further in the hand; "
                        f"until_contact=True turns it until it rests on what is below; attach(..., angle=) or "
                        f"align= places it as you give instead"))
    return got


_ALIGN_WORDS = {"up": (0.0, -1.0, 0.0), "down": (0.0, 1.0, 0.0), "+x": (1.0, 0.0, 0.0), "-x": (-1.0, 0.0, 0.0),
                "+y": (0.0, 1.0, 0.0), "-y": (0.0, -1.0, 0.0), "+z": (0.0, 0.0, 1.0), "-z": (0.0, 0.0, -1.0),
                "forward": (0.0, 0.0, -1.0), "front": (0.0, 0.0, -1.0), "back": (0.0, 0.0, 1.0)}


def _past_shaft_end(s, part, onto, to, slide_to, model):
    """slide_to past the end of the one shaft a part is to go on (onto=[it], or to= its connectors): (row, words),
    or None - where the end is, how much of the part's axle hole would be on it there, how many studs longer an
    axle would have to be."""
    try:
        tg_ = sorted({str(x).split(":")[0] for x in (onto or [])} or {str(x).split(":")[0] for x in (to or [])})
        if len(tg_) != 1 or slide_to is None:
            return None
        P_ = np.asarray(slide_to, float)
        hl_ = max([float(c.get("length") or 0.0) for c in s.connectors(s._part_name(part))
                   if c.get("what") == "axle hole"] or [0.0])
        for c in s.connectors(tg_[0], model or None):
            if c.get("what") != "axle" or not c.get("length"):
                continue
            A_, ax_ = np.asarray(c["at"], float), np.asarray(c["axis"], float)
            ax_ = ax_ / max(float(np.linalg.norm(ax_)), 1e-9)
            t_, L_ = float(np.dot(P_ - A_, ax_)), float(c["length"]) / 2.0
            if float(np.linalg.norm((P_ - A_) - t_ * ax_)) > 3.0:
                continue                                   # (slide_to is not on this shaft's line)
            short_ = abs(t_) + hl_ / 2.0 - L_
            if short_ <= 0.5:
                return None
            end_ = [round(float(v), 1) for v in A_ + ax_ * (1.0 if t_ >= 0 else -1.0) * L_]
            on_ = max(0.0, min(hl_, L_ - (abs(t_) - hl_ / 2.0)))
            row = dict(shaft=tg_[0], its_end=end_, short_by_ldu=round(short_, 1), on_it_ldu=round(on_, 1),
                       longer_by_studs=int(np.ceil(short_ / 20.0 - 1e-9)))
            return row, (f"slide_to is past the end of {tg_[0]}, the shaft it is to go on: its end is at {end_}, and "
                         f"there {round(on_, 1)} of the {hl_:g} LDU of {part}'s axle hole would be on it - an axle "
                         f"{row['longer_by_studs']} stud(s) longer reaches, or slide_to nearer its middle")
    except Exception:
        return None
    return None


def _align_vecs(align, fwd=None) -> list:
    """align= as vectors: [x, y, z] as given (made unit), or a word - up, down, +x ... -z, forward / back (the way
    the figure looks, where there is one; else -z / +z)."""
    out = []
    for v in align or []:
        if isinstance(v, str):
            k = v.strip().lower()
            if k not in _ALIGN_WORDS:
                raise ValueError(f"align: {v!r} - a direction [x, y, z], or up, down, forward, back, +x, -x, +z, -z")
            if fwd is not None and k in ("forward", "front", "back"):
                out.append(np.asarray(fwd, float) * (1.0 if k != "back" else -1.0))
            else:
                out.append(np.array(_ALIGN_WORDS[k], float))
        else:
            a = np.asarray(v, float)
            out.append(a / max(float(np.linalg.norm(a)), 1e-12))
    return out


def _align_pairs(align, fwd=None) -> list:
    """align= as given - one pair [its own, the world's], pairs [[own, world], ...], or directions and words in turn
    (own, world, own, world: ["up", "up", "-z", "forward"]) - as a list of pairs of unit vectors. (Read as a flat
    list, pairs given as pairs - [[[0, 1, 0], [0, 0, 1]], [[0, 0, 1], [0, -1, 0]]], a winch crane's crank - were an
    error, "only 0-dimensional arrays can be converted"; and four words were read as one pair, the second left out.)"""
    if isinstance(align, str):              # '[[0, -1, 0], [0, -1, 0]]' or "up, up" as one string
        try:
            align = json.loads(align)
        except ValueError:
            align = [x.strip() for x in align.split(",") if x.strip()]
    flat = []
    for v in list(align or []):
        if isinstance(v, (list, tuple)) and v and isinstance(v[0], (list, tuple, str)):
            flat.extend(v)
        else:
            flat.append(v)
    vecs = _align_vecs(flat, fwd)
    if len(vecs) % 2:
        raise ValueError("align: directions in pairs - [its own, the world's], e.g. [[0, -1, 0], [0, -1, 0]] or "
                         "[\"up\", \"up\", \"-z\", \"forward\"]")
    return [[vecs[i], vecs[i + 1]] for i in range(0, len(vecs), 2)]


# what a figure wears round its neck, between its torso and its head, and how the sets stand it - (how far the
# head, and what is on it, goes up on it; how far up the piece is from the torso's origin), from 1,300 official
# figures: a backpack 2524 2 LDU (9 of 11), airtanks 3838 3 (149 of 187), a quiver 4498 3, a vest 3840 3, a life
# jacket 2610 none, a cape 4524 or 522 2 with the cape itself 2 up. Others of the kind (`_NECKWEAR`'s words): 2
_NECK_WEAR = {"2524": (2.0, 0.0), "3838": (3.0, 0.0), "4498": (3.0, 0.0), "2610": (0.0, 0.0), "3840": (3.0, 0.0),
              "4524": (2.0, -2.0), "522": (2.0, -2.0)}


def _neck_wear(s, part) -> tuple | None:
    """(lift of the head, height of the piece) for a part a figure wears round its neck; None for any other."""
    from .analysis import _NECKWEAR
    try:
        nm = s._part_name(part)
    except (KeyError, ValueError):
        return None
    stem = str(nm).lower().removesuffix(".dat")
    if stem in _NECK_WEAR:
        return _NECK_WEAR[stem]
    try:
        t_ = str(s.lib.file(nm).title).lower().lstrip("~_= ")
    except Exception:
        return None
    if t_.startswith("minifig") and "torso" not in t_ and any(w in t_ for w in _NECKWEAR):
        return (2.0, 0.0)
    return None


def _commonest_colour(s, part) -> str:
    """The colour a part came in most often in the sets (its name), or Black."""
    from .catalog import Catalog
    cat = s.__dict__.get("_cat")
    if cat is None:
        cat = s.__dict__["_cat"] = Catalog(s.lib)
    try:
        made = cat.colours_of(str(s._part_name(part))[:-4]) or {}
    except Exception:
        made = {}
    return s.lib.colours.name(max(made, key=lambda c: (made[c], -c))) if made else "Black"


def _wear_on_neck(s, part, color, torso, model, step):
    """A backpack, airtanks, a cape put on a figure whose head is on: worn between its torso and its head as the
    sets have it - the head, and what is on it, stood so many LDU up on the piece (`_NECK_WEAR`). attach() onto
    the torso found its neck filled by the head: a campus's planner took 30 heads off, put the backpacks on and
    tried hair after hair on each (round 35). None: not a figure's torso with its head on, or not such a piece."""
    mn = model or None
    wear = _neck_wear(s, part)
    if wear is None or "." in str(torso):
        return None
    from .shape import _title
    scope = s.doc().scope
    tl = lambda x: str(_title(s, scope, s.find(x, mn).name)).lower().lstrip("~_= ")
    try:
        if not tl(torso).startswith("minifig torso"):
            return None
        T = np.asarray(s.find(torso, mn).m, float)
    except (KeyError, ValueError):
        return None
    R, o = T[:3, :3], T[:3, 3]
    loc = lambda x: R.T @ (np.asarray(s.find(x, mn).m, float)[:3, 3] - o)
    joined = lambda x: [j for j in (s.verdict([x], mn).get("joined") or {}) if "." not in j]
    try:
        heads = [j for j in joined(torso) if tl(j).startswith("minifig head") and
                 -31.0 < loc(j)[1] < -20.0 and abs(loc(j)[0]) < 3.0 and abs(loc(j)[2]) < 3.0]
    except (KeyError, ValueError):
        return None
    if not heads:
        return None
    group, todo = [heads[0]], [heads[0]]
    while todo and len(group) < 10:
        for j in joined(todo.pop()):
            if j in group or j == torso:
                continue
            try:
                l_ = loc(j)
            except (KeyError, ValueError):
                continue
            if l_[1] < -18.0 and abs(l_[0]) < 40.0 and abs(l_[2]) < 40.0:
                group.append(j)
                todo.append(j)
    before = {tuple(sorted((c_["a"], c_["b"]))) for c_ in s.verdict(group, mn).get("collisions", [])}
    lift, at = wear
    try:
        name, col = s._part_name(part), s._color(color)
    except (KeyError, ValueError) as e:
        return dict(error=str(e))
    s._snapshot()
    try:
        by = R @ np.array([0.0, -lift, 0.0])
        for x in group:
            ref = s.find(x, mn)
            M_ = np.asarray(ref.m, float).copy()
            M_[:3, 3] += by
            ref.m = M_
        M = T.copy()
        M[:3, 3] = o + R @ np.array([0.0, at, 0.0])
        nid = s._add_raw(name, col, M, mn, step or None)
        v = s.verdict([nid] + group, mn)
    except Exception:
        s.undo()
        raise
    new_ = [c_ for c_ in v.get("collisions", []) if tuple(sorted((c_["a"], c_["b"]))) not in before]
    if new_:
        s.undo()
        mine_ = set([nid] + group)
        hit_ = sorted({c_["b"] if c_["a"] in mine_ else c_["a"] for c_ in new_} - mine_)
        return dict(error=f"worn round the neck of {torso}, the piece or the head stood up on it would run into "
                          f"{', '.join(hit_[:6]) or 'the figure itself'}: nothing was changed",
                    collisions=new_[:6])
    return dict(id=nid, part=str(name)[:-4], color=s.lib.colours.name(col), verdict=v,
                worn=dict(on=torso, head_raised=dict(parts=group, by_ldu=lift),
                          what=f"worn round the neck, between the torso and the head, as the sets have it: the head "
                               f"and what is on it stood {lift:g} LDU up on it" +
                               (f", the piece {-at:g} LDU up from the torso's origin" if at else "")))


def _hold_aligned(s, part, color, hand, align, using, model, step):
    """A thing put in a minifig's hand turned as align= asks - [its own direction, the world's] once or twice: its
    up up, its front where the figure looks: the hand turned in its wrist and, where that is not enough, the arm
    raised or lowered, so that the bar it is held by lies in the hand's clip that way (round 34's sports day: a
    trophy held 45 degrees off upright, a loudhailer askew - align= gave "candidate poses made no joint").
    None: not a hand of a figure, or no pose of its arm and wrist holds it so clear of what is round it."""
    from .shape import _title
    from .session import _rot_axis
    mn = model or None
    scope = s.doc().scope
    tl = lambda x: _title(s, scope, s.find(x, mn).name)
    try:
        if "Minifig Hand" not in tl(hand):
            return None
    except (KeyError, ValueError):
        return None
    joined_ = lambda x: list((s.verdict(x, mn).get("joined") or {}).keys())
    on_hand = joined_(hand)
    arm = next((x for x in on_hand if "Minifig Arm" in tl(x)), None)
    if arm is None or len(on_hand) > 1:
        return None                      # (a hand that holds something already: attach's own seats say so)
    torso = next((x for x in joined_(arm) if "Minifig Torso" in tl(x)), None)
    if torso is None:
        return None
    fwd = np.asarray(s.find(torso, mn).m, float)[:3, :3] @ np.array([0.0, 0.0, -1.0])
    vs = [v_ for pr_ in _align_pairs(align, fwd) for v_ in pr_]
    if len(vs) not in (2, 4):
        return None
    hand_cs = s.connectors(hand, mn)
    clips = [c for c in hand_cs if c.get("what") == "clip"]
    pegs = [c for c in hand_cs if c.get("what") == "pin"]
    pname = s._part_name(part)
    own_cs = s.connectors(pname)
    if using:
        want_ = {str(u).lstrip("c") for u in using}
        own_cs = [c for c in own_cs if str(c["i"]) in want_]
    bars = [c for c in own_cs if c.get("what") == "bar"]
    # (a thing held on the hand itself: its stud hole over the outside of the hand's C, which goes into it as a
    # stud would - a serving tray carried level, a round plate; a seaside restaurant's waiter took 665 calls of
    # arm, wrist and turn tried in turn, round 34)
    # (and a square socket - under a surfboard 90397, what the hand holds it by: a lifeguard's board would not
    # stand up in the hand, round 34)
    sockets = [c for c in own_cs if c.get("what") in ("stud hole", "square socket")]
    grips = ([(clips[0], bars, False)] if clips and bars else []) + \
        ([(pegs[0], sockets, True)] if pegs and sockets else [])
    if not grips:
        return None
    ax_s, pt_s, side_s = s._turn_side(arm, torso, mn)
    ax_w, pt_w, side_w = s._turn_side(hand, arm, mn)
    ax_s, ax_w = ax_s / np.linalg.norm(ax_s), ax_w / np.linalg.norm(ax_w)
    pt_s, pt_w = np.asarray(pt_s, float), np.asarray(pt_w, float)
    side_s = sorted(side_s)
    M0 = {x: np.asarray(s.find(x, mn).m, float).copy() for x in side_s}

    def fr(p, q):
        e1 = p / np.linalg.norm(p)
        e2 = q - (q @ e1) * e1
        if np.linalg.norm(e2) < 1e-6:
            return None
        e2 = e2 / np.linalg.norm(e2)
        return np.stack([e1, e2, np.cross(e1, e2)], 1)

    def frame_map(u1, u2, v1, v2):
        A, B = fr(u1, u2), fr(v1, v2)
        return None if A is None or B is None else B @ A.T

    def put(th, ph):
        Rs, Rw = _rot_axis(ax_s, np.radians(th)), _rot_axis(ax_w, np.radians(ph))
        for x in side_s:
            M = M0[x].copy()
            if x in side_w:
                M[:3, :3] = Rw @ M[:3, :3]
                M[:3, 3] = Rw @ (M[:3, 3] - pt_w) + pt_w
            M[:3, :3] = Rs @ M[:3, :3]
            M[:3, 3] = Rs @ (M[:3, 3] - pt_s) + pt_s
            s.find(x, mn).m = M
        s._doc_cache = None

    def in_world(th, ph, c_mid0, c_ax0):
        Rs, Rw = _rot_axis(ax_s, np.radians(th)), _rot_axis(ax_w, np.radians(ph))
        return Rs @ (Rw @ c_ax0), Rs @ (Rw @ (c_mid0 - pt_w) + pt_w - pt_s) + pt_s

    own_front = np.array([0.0, 0.0, -1.0])
    cands = []                       # (cost, arm turn, wrist turn, its connector, its turn, the hand's, a peg)
    for hc_, items_, peg_ in grips:
        c_mid0, c_ax0 = np.asarray(hc_["at"], float), np.asarray(hc_["axis"], float)
        c_ax0 = c_ax0 / np.linalg.norm(c_ax0)
        kappa = float(c_ax0 @ ax_w)
        # (a bar lies in the clip either way along it; a hole goes over the peg one way only)
        sgs = (1.0,) if peg_ else (1.0, -1.0)

        def clip_at(th, ph, c_ax0=c_ax0):
            Rs, Rw = _rot_axis(ax_s, np.radians(th)), _rot_axis(ax_w, np.radians(ph))
            return Rs @ (Rw @ c_ax0)

        def phis_to(th, t, c_ax0=c_ax0, kappa=kappa, sgs=sgs):
            # the wrist turns that lay the clip along +-t with the arm turned th: (degrees, the sign of t)
            Rs = _rot_axis(ax_s, np.radians(th))
            w, c0 = Rs @ ax_w, Rs @ c_ax0
            got = []
            for sg in sgs:
                tt = sg * t
                if abs(float(tt @ w) - kappa) > 0.02:
                    continue
                p0, pt = c0 - kappa * w, tt - float(tt @ w) * w
                if np.linalg.norm(p0) < 1e-6 or np.linalg.norm(pt) < 1e-6:
                    continue
                got.append((math.degrees(math.atan2(float(np.cross(w, p0) @ pt), float(p0 @ pt))), sg))
            return got

        def thetas_for(t, kappa=kappa, sgs=sgs):
            # the arm's turns at which some wrist turn lays the clip along +-t: t . w(th) = +-kappa
            roots = []
            for sg in sgs:
                g = lambda th: sg * float(t @ (_rot_axis(ax_s, np.radians(th)) @ ax_w)) - kappa
                prev = None
                for th in range(-180, 181, 3):
                    v = g(th)
                    if prev is not None and (prev[1] <= 0) != (v <= 0):
                        lo, hi = float(prev[0]), float(th)
                        for _ in range(40):
                            mid = (lo + hi) / 2
                            if (g(lo) <= 0) == (g(mid) <= 0):
                                lo = mid
                            else:
                                hi = mid
                        roots.append((lo + hi) / 2)
                    prev = (th, v)
            return sorted({round(r, 3) for r in roots}, key=abs)

        for b in items_:
            b_ax = np.asarray(b["axis"], float)
            b_ax = b_ax / np.linalg.norm(b_ax)
            if len(vs) == 4:
                R_ = frame_map(vs[0], vs[2], vs[1], vs[3])
                if R_ is None:
                    continue
                t = R_ @ b_ax
                for th in thetas_for(t):
                    for ph, _sg in phis_to(th, t):
                        cands.append((abs(th) + 0.25 * abs(ph), th, ph, b, R_, hc_, peg_))
                continue
            a1, w1 = vs[0], vs[1]
            cg = float(a1 @ b_ax)
            if abs(cg) > 0.999:
                # its own direction along the bar: the bar lies along w1, and the turn about it is free - its front
                # kept toward where the figure looks
                t = w1 * (1.0 if cg > 0 else -1.0)
                f_own = own_front if abs(float(own_front @ b_ax)) < 0.9 else np.array([1.0, 0.0, 0.0])
                f_w = fwd if abs(float(fwd @ t)) < 0.9 else np.cross(t, [0.0, -1.0, 0.0]) + 1e-9
                R_ = frame_map(b_ax, f_own, t, f_w)
                if R_ is None:
                    continue
                # (and turned about it a quarter at a time: a tray two by three held level runs into the head
                # one way round and not the other)
                tn_ = t / np.linalg.norm(t)
                for th in thetas_for(t):
                    for ph, _sg in phis_to(th, t):
                        for q_ in (0, 90, 270, 180):
                            cands.append((abs(th) + 0.25 * abs(ph) + 0.05 * min(q_, 360 - q_), th, ph, b,
                                          _rot_axis(tn_, np.radians(q_)) @ R_, hc_, peg_))
                continue
            for th in sorted(range(-180, 181, 5), key=abs):
                Rs = _rot_axis(ax_s, np.radians(th))
                w, c0 = Rs @ ax_w, Rs @ c_ax0
                A = float(c0 @ w1) - kappa * float(w @ w1)
                B = float(np.cross(w, c0) @ w1)
                C = kappa * float(w @ w1)
                Rr = math.hypot(A, B)
                if Rr < 1e-9:
                    continue
                for sgn in sgs:
                    r = (sgn * cg - C) / Rr
                    if abs(r) > 1.0:
                        continue
                    dl = math.atan2(B, A)
                    for ph in {round(math.degrees(dl + math.acos(r)), 4), round(math.degrees(dl - math.acos(r)), 4)}:
                        ph = (ph + 180.0) % 360.0 - 180.0
                        c = clip_at(th, ph)
                        R_ = frame_map(b_ax, a1, sgn * c, w1)
                        if R_ is not None:
                            cands.append((abs(th) + 0.25 * abs(ph), th, ph, b, R_, hc_, peg_))
    if not cands:
        return None
    cands.sort(key=lambda x: x[0])
    s._snapshot()
    rid = s._add_raw(pname, color, np.eye(4), mn, step or None)
    ref = s.find(rid, mn)
    far = np.eye(4)
    far[:3, 3] = [1e5, 1e5, 1e5]
    ref.m = far
    s._doc_cache = None
    try:
        ask = s.near_asker([rid] + side_s, mn)
    except Exception:
        ask = None
    if ask is None:
        ask = lambda x: s.verdict(x, mn)
    pair_ = lambda c: (min(c["a"], c["b"]), max(c["a"], c["b"]))
    base = {pair_(c) for c in ask(side_s).get("collisions", [])}
    # the nearest poses that are clear, when the exact ones run into the figure (a tray two by three held quite
    # level, under the waiter's chin, ran into the head by a plate - a few degrees off, it is clear): only where
    # its own direction is along what holds it, within 15 degrees, the nearest first
    near_ = []
    if len(vs) == 2:
        a1, w1 = vs[0], vs[1]
        for hc_, items_, peg_ in grips:
            c_ax0 = np.asarray(hc_["axis"], float)
            c_ax0 = c_ax0 / np.linalg.norm(c_ax0)
            for b in items_:
                b_ax = np.asarray(b["axis"], float)
                b_ax = b_ax / np.linalg.norm(b_ax)
                cg = float(a1 @ b_ax)
                if abs(cg) <= 0.999:
                    continue
                t = w1 * (1.0 if cg > 0 else -1.0)
                f_own = own_front if abs(float(own_front @ b_ax)) < 0.9 else np.array([1.0, 0.0, 0.0])
                for th in range(-180, 181, 5):
                    for ph in range(-180, 180, 10):
                        c = in_world(th, ph, np.zeros(3), c_ax0)[0]
                        for sg in ((1.0,) if peg_ else (1.0, -1.0)):
                            off = math.degrees(math.acos(max(-1.0, min(1.0, float((sg * c) @ t)))))
                            if off > 15.0:
                                continue
                            f_w = fwd if abs(float(fwd @ c)) < 0.9 else np.cross(c, [0.0, -1.0, 0.0]) + 1e-9
                            R_ = frame_map(b_ax, f_own, sg * c, f_w)
                            if R_ is None:
                                continue
                            for q_ in (0, 90, 270, 180):
                                near_.append((off + 0.02 * abs(th) + 0.005 * abs(ph) + 0.02 * min(q_, 360 - q_),
                                              th, ph, b, _rot_axis(sg * c, np.radians(q_)) @ R_, hc_, peg_))
        near_.sort(key=lambda x: x[0])
    took = None
    exact_hit = {}                    # (what the exact poses ran into, when one a little off was taken)
    for n_, (cost, th, ph, b, R_, hc_, peg_) in enumerate(cands[:48] + near_[:96]):
        put(th, ph)
        c_ax, c_mid = in_world(th, ph, np.asarray(hc_["at"], float),
                               np.asarray(hc_["axis"], float) / np.linalg.norm(hc_["axis"]))
        M = np.eye(4)
        M[:3, :3] = R_
        if peg_:
            # the hole over the peg as deep as the shorter of the two goes: a hole shallower than the hand's C is
            # long (4 to its 6.25) ends at the C's tip, the part clear of the hand's cuff (a surfboard held upright
            # ran 0.9 into the arm every way with its underside down at the C's foot, round 34). The hole opens on
            # the side away from where its axis points
            b_ax_ = np.asarray(b["axis"], float) / np.linalg.norm(b["axis"])
            h_len_, p_len_ = float(b.get("length") or 0.0), float(hc_.get("length") or 0.0)
            mouth_ = np.asarray(b["at"], float) - b_ax_ * h_len_ / 2.0
            tip_ = c_mid + c_ax * p_len_ / 2.0
            M[:3, 3] = tip_ - c_ax * min(h_len_, p_len_) - R_ @ mouth_
        else:
            M[:3, 3] = c_mid - R_ @ np.asarray(b["at"], float)
        ref.m = M
        s._doc_cache = None
        vi = ask([rid])
        if hand not in (vi.get("joined") or {}) or vi.get("collisions"):
            if n_ < min(len(cands), 48):
                for c_ in vi.get("collisions") or []:
                    o_ = c_["b"] if c_["a"] == rid else c_["a"]
                    exact_hit[o_] = max(exact_hit.get(o_, 0.0), float(c_.get("depth") or 0.0))
            continue
        if any(pair_(c) not in base and rid not in (c["a"], c["b"]) for c in ask(side_s).get("collisions", [])):
            continue
        took = (th, ph, b, R_, peg_)
        break
    if took is None:
        s.undo()
        if s._redo:
            s._redo.pop()
        return None
    th, ph, b, R_, peg_ = took
    hand0 = M0[hand][:3, 3]
    fwd_sense = float(np.cross(ax_s, hand0 - pt_s) @ fwd) >= 0
    err = max(math.degrees(math.acos(max(-1.0, min(1.0, float((R_ @ vs[k]) @ vs[k + 1])))))
              for k in range(0, len(vs), 2))
    v = s.verdict([rid], mn)
    row = dict(by=f"c{b['i']}", arm_raised_deg=round(th if fwd_sense else -th, 1), hand_turned_deg=round(ph, 1),
               off_by_deg=round(err, 1),
               what=(f"held {'as align= asks' if err < 1.0 else f'{err:.0f} degrees off what align= asks (the nearest pose clear of the figure and what is round it)'}: its arm {arm} raised {abs(round(th, 1)):g} degrees "
                     f"{'forward' if (th >= 0) == fwd_sense else 'back'} and its hand {hand} turned "
                     f"{round(ph, 1):g} in the wrist so that "
                     f"{'its hole goes over the outside of the hand that way' if peg_ else 'the bar lies in the clip that way'}"
                     f" - one undo() takes them back with the part" if abs(th) > 0.05 or abs(ph) > 0.05 else
                     "held as align= asks, the arm and hand as they were"))
    if err >= 1.0 and exact_hit:
        row["exactly_so_runs_into"] = [dict(id=k_, what=s._named(k_, mn), by_ldu=round(d_, 1))
                                       for k_, d_ in sorted(exact_hit.items(), key=lambda kv: -kv[1])[:4]]
    return dict(id=rid, part=part, rev=s.rev, held=row,
                verdict=dict(joined=v.get("joined") or {}, collisions=v.get("collisions") or [],
                             ok=bool(v.get("joined")) and not v.get("collisions")))


def _brief(v):
    """The verdict without the full joint list (it is in the seat row already)."""
    v = dict(v)
    v.pop("joined", None)
    return v


def _pose(s, id: str, model: str = "") -> np.ndarray:
    """A placed part's 4x4 in the model shown - one inside a placed submodel ("p94.p12") too."""
    _, r, F = s.locate(id, model or None)
    return F @ np.asarray(r.m, float)


def _inside(s, ids, model: str = "") -> dict:
    """{"in_submodel": {...}} for ids of parts inside placed submodels (what the change was a change of), or {}."""
    w = s.inside(ids, model or None)
    return {"in_submodel": w} if w else {}


def _turn_on_the_grid(s, id, model, R, M0):
    """Where a part turned by R about the up axis goes so that it stays on the stud grid: turned about the middle
    of what takes the studs under it (stud holes, a 1 x N brick's sockets; else its studs on top) where it stands
    on cells' middles, then moved the least that puts the first of them on a cell's middle again (a footprint
    1 x 2 turned a quarter is half a stud off its middle). None: nothing on the grid to go by."""
    try:
        cs_ = s.connectors(id, model or None)
    except Exception:
        return None
    on_ = lambda v: abs((v - 10.0) / 20.0 - round((v - 10.0) / 20.0)) < 1e-3
    up_ = lambda c: abs(abs(float(c["axis"][1])) - 1) < 1e-3
    # (what takes the studs under it - a 1 x N brick's are square sockets - else its own studs on top)
    hs = [np.asarray(c["at"], float) for c in cs_ if c.get("what") in ("stud hole", "square socket") and up_(c)]
    hs = [h for h in hs if on_(h[0]) and on_(h[2])]
    if hs:
        lo_y = max(h[1] for h in hs)                     # (the lowest: those under it, not a hole in a wall of it)
        hs = [h for h in hs if abs(h[1] - lo_y) < 1.0]
    else:
        hs = [np.asarray(c["at"], float) for c in cs_ if c.get("what") == "stud" and float(c["axis"][1]) < -0.999]
        hs = [h for h in hs if on_(h[0]) and on_(h[2])]
    if not hs:
        return None
    p = np.mean(hs, axis=0)
    p[1] = M0[1, 3]
    o = p + R @ (M0[:3, 3] - p)
    h0 = p + R @ (hs[0] - p)
    snap = lambda v: round((v - 10.0) / 20.0) * 20.0 + 10.0 - v
    d = np.array([snap(h0[0]), 0.0, snap(h0[2])])
    return dict(at=[round(float(v), 4) for v in o + d], about=[round(float(v), 2) for v in p],
                by=[round(float(v), 2) for v in d] if np.abs(d).max() > 1e-6 else None)


@mcp.tool()
def move_part(id: str | list, at: list[float] | None = None, rot: list[float] | None = None,
              by: list[float] | None = None, until_contact: bool = False, model: str = "",
              piece: bool = False, turn: list[float] | None = None, with_ids: list[str] | None = None) -> str:
    """Move a part: to `at`, by an offset `by`, and/or to rotation `rot` (9 numbers). until_contact: go
    along `by` and stop just before the part touches something (e.g. by=[0,200,0] lowers it onto what is
    below - +Y is down). A part inside a placed submodel ("p94.p12") is moved in that submodel - in every copy
    of it (`in_submodel` says how many); at/by/rot are in the shown model's axes all the same.
    piece=True: everything joined to the part moves with it as one rigid piece (a subassembly built apart
    from the model: turn it over, or bring it to where the book joins it); `turn`=[x, y, z, degrees] turns it
    about that world axis through the part's origin first (one part turned by quarter turns about the up axis:
    about the middle of the stud holes under it, onto the grid again - `turned_about`). with_ids=[...]: these
    parts move with it as one
    rigid body, whether or not they are joined to it (a minifigure's parts, a chassis not on the model yet, a
    floor's furniture) - at/rot/turn are the first part's, the rest keep their places relative to it; with
    until_contact the group goes along `by` until one of its parts touches a part outside the group. A list of
    ids as `id` is the first with the rest as with_ids. One undo step."""
    s = _sess()
    if isinstance(id, (list, tuple)):
        # (a list, as remove_part takes one: "no part ['p1337', ...]" - the first is the part, the rest go with
        # it; round 31)
        if not id:
            return _j(dict(error="no part given"))
        id, with_ids = str(id[0]), [str(x) for x in id[1:]] + list(with_ids or [])
        if not with_ids:
            with_ids = None
    if with_ids:
        try:
            got = s.move_piece(id, at=at, rot=rot, by=by, turn=turn, model=model or None, ids=list(with_ids),
                               until_contact=until_contact)
        except (KeyError, ValueError) as e:
            return _j(dict(error=str(e)))
        went = None
        if until_contact:
            got, went = got
        m_ = _pose(s, id, model)
        return _j(dict(id=id, at=m_[:3, 3], rot=_rot(m_), moved=got, **({"went": went} if went is not None else {}),
                       verdict=s.verdict(got, model or None, scene=True)))
    if piece or turn is not None:
        if until_contact:
            return _j(dict(error="until_contact moves one part: move the piece near with by=, then check()"))
        ids = s.move_piece(id, at=at, rot=rot, by=by, turn=turn, model=model or None) if piece else None
        if ids is None:                       # one part turned about an axis through its origin
            if turn is None:
                return _j(dict(error=f"{id}: nothing to move as a piece here"))
            ax = np.asarray(turn[:3], float); ax = ax / max(np.linalg.norm(ax), 1e-9)
            th = np.radians(float(turn[3]))
            K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
            R = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)
            M0 = _pose(s, id, model)
            to_ = None
            if at is None and abs(abs(ax[1]) - 1) < 1e-6 and abs(float(turn[3]) / 90 - round(float(turn[3]) / 90)) < 1e-6:
                # a quarter turn (two, three) about the up axis: about the middle of the stud holes under it that
                # stand on the grid, and onto the grid again after - turned about its origin, a horse turned round
                # ended off its studs, joined to nothing (the castle's #11)
                to_ = _turn_on_the_grid(s, id, model, R, M0)
            if to_ is not None:
                s.move(id, at=to_["at"], rot=(R @ M0[:3, :3]).reshape(-1).tolist(), model=model or None)
            else:
                s.move(id, rot=(R @ M0[:3, :3]).reshape(-1).tolist(), model=model or None)
            if at is not None or by is not None:
                s.move(id, at=at, by=by, model=model or None)
            ids = [id]
            if to_ is not None:
                m_ = _pose(s, id, model)
                return _j(dict(id=id, at=m_[:3, 3], rot=_rot(m_), moved=ids, turned_about=to_["about"],
                               **({"then_onto_the_grid_by": to_["by"]} if to_["by"] else {}),
                               verdict=s.verdict(ids, model or None, scene=True), **_inside(s, [id], model)))
        m_ = _pose(s, id, model)
        return _j(dict(id=id, at=m_[:3, 3], rot=_rot(m_), moved=ids, verdict=s.verdict(ids, model or None, scene=True),
                       **_inside(s, [id], model)))
    went = s.move(id, at=at, rot=rot, by=by, model=model or None, until_contact=until_contact)
    m_ = _pose(s, id, model)
    out = dict(id=id, at=m_[:3, 3], rot=_rot(m_), verdict=s.verdict(id, model or None, scene=True), **_inside(s, [id], model))
    if until_contact:
        out["moved"] = went
    return _j(out)


@mcp.tool()
def turn_joint(id: str, about: str, angle: float, until_contact: bool = False, toward: list[float] | None = None,
               model: str = "", dry_run: bool = False) -> str:
    """Pose a mechanism: turn part `id`, and everything joined to it on its side, by `angle` degrees about
    its hinge/pin/ball joint with part `about`. Positive = counter-clockwise about the reported axis - which
    points up for an upright joint, else toward +x, else toward +z, the same sense drive() and travel() use (so
    a door on an upright hinge opens the same way with either) - or about `toward` (a world direction) if
    given. On a ball joint `toward` is the axis itself: any direction through the ball ([0, 1, 0] turns a head
    to the side, [1, 0, 0] nods it) - without it the ball's own stem is the axis. Two parts that both sit on
    one pin (a leg and the body it hangs on) are turned about that pin. until_contact: stop just before the
    first collision.
    The reply lists where the turned part's connectors are afterwards (`connectors_now`), so you can see which
    way positive went and where a far hole landed. dry_run=True reports the same and leaves the model as it
    was - try +10 that way before committing to an angle."""
    try:
        s = _sess()
        if toward is None and "." not in id:
            # the same sense as drive() and travel(): the axis points up, toward +x or toward +z
            try:
                from .kinematics import upright
                toward = [float(v) for v in upright(s._turn_side(id, about, model or None)[0])]
            except Exception:
                toward = None
        r = s.turn(id, about, angle, model or None, until_contact, toward=toward)
        if isinstance(r, dict) and getattr(s, "_turn_is_ball", False):
            r["on_a_ball"] = "toward=[x, y, z] turns it about any other axis through the ball"
        if isinstance(r, dict) and not r.get("error"):
            try:
                top = id.split(".")[0]
                mname = s._model_name(model) if model else s.main
                r["connectors_now"] = {f"c{c['i']}": dict(what=c["what"], at=c["at"])
                                       for c in s.connectors(top, mname)[:12]} if "." not in id else {}
            except Exception:
                pass
            mname = s._model_name(model) if model else s.main
            total = len(s.models[mname].refs)
            if len(r.get("moved", [])) > max(4, total // 2):
                r["warning"] = (f"this turned {len(r['moved'])} of the model's {total} parts - the larger side of the "
                                f"joint. If a linkage should have followed {id} instead, undo() and use "
                                f"drive('{id}', by={angle}, about='{about}', apply=True)")
            if dry_run:
                s.undo()
                r["dry_run"] = "nothing was changed"
        return _j(r)
    except ValueError as e:
        return _j(dict(error=str(e)))


@mcp.tool()
def animate_turn(id: str, about: str, angle: float, frames: int = 24, toward: list[float] | None = None,
                 model: str = "") -> str:
    """Watch a mechanism move: an animated GIF of part `id` (and everything on its side) turning about its
    joint with `about` through `angle` degrees; it stops at the first collision. The model is not changed."""
    from .session import animate_turn as _anim
    s = _sess()
    p = _out_dir() / f"turn_{id}_{about}.gif"
    try:
        return _j(_anim(s, id, about, angle, p, frames, model or None, toward=toward))
    except ValueError as e:
        return _j(dict(error=str(e)))


@mcp.tool()
def swing_to(id: str, about: str, target: str, model: str = "", solution: int = 0, distance: float = 0.0) -> str:
    """Close a loop: turn part `id` (and what is on its side) about its joint with `about` until a pin, axle or
    hole on that side lines up with connector `target` (like "p5:c1"), e.g. a strut on a pivot whose far pin must
    reach a hole. Works on a part inside a placed submodel: id like "p40.p8" (part p8 of the submodel placed as
    p40), about a part of that submodel; the submodel itself is changed. Reports the turn, which connector
    lined up, and how far along the axis it still is (slide it in with move_part if it is a pin). A linkage often
    closes two ways: `other_solutions` lists them; undo and pass solution=k for another.
    distance > 0: for a linkage closed by a link between two balls (towballs and a ball-socket link):
    turn until the ball on that side is `distance` LDU from ball `target` (the link's socket spacing, e.g.
    160 for a 9L link), then put the link on both: seats(link, to=[ball1, ball2], to_all=True)."""
    return _j(_sess().swing_to(id, about, target, model or None, solution, distance or None))


@mcp.tool()
def open_connectors(near: list[float] | None = None, within: float = 40.0, kind: str = "", model: str = "",
                    axis: list[float] | None = None, limit: int = 60) -> str:
    """Free room near a point (or in the whole model when near is left out): connectors of placed parts within
    `within` LDU of `near` that are not filled -
    holes with no pin (or one only part way in), pin and axle ends sticking out free, open ball sockets. kind:
    keep only those whose description contains it ("pin hole", "axle hole", "hole", "pin", "axle"). Each row:
    id ("p12:c3", usable in seats(to=[...])), what, at (its middle), axis, free length of length, distance.
    axis=[x,y,z]: only connectors along that direction (e.g. [0,1,0] for upright pin holes).
    limit: rows listed, the nearest first (`more`: how many are not; limit=0 lists them all)."""
    rows = _sess().open_connectors(near, within, kind, model or None, axis, limit=None)
    many = int(limit) if limit and int(limit) > 0 else len(rows)
    # (the list was cut at sixty without a word: a designer who asked for the free holes of a car's whole side
    # took the sixty for all there were)
    return _j(dict(n=len(rows), **({"more": len(rows) - many} if len(rows) > many else {}), connectors=rows[:many]))


@mcp.tool()
def snap_part(id: str, within: float = 30.0, model: str = "") -> str:
    """Move a roughly placed part (e.g. add_part at a position read off a picture) to the nearest pose where
    it joins the model without collisions; reports how far it moved.
    An axle whose cross stands at the wrong turn for what sits on it ("axle turned 20 degrees from the cross
    of the hole it is in") is turned about its own line until it fits, with the bushes and gears that ride
    on it alone: name the axle. Two parts held elsewhere that ask for turns not a quarter turn apart cannot
    both sit on one cross axle - the reply says which."""
    s = _sess()
    r = s.snap(id, within, model or None)
    if isinstance(r, dict) and "error" not in r:
        r.update(_inside(s, [id], model))
    return _j(r)


@mcp.tool()
def duplicate(ids: list[str], by: list[float], times: int = 1, model: str = "") -> str:
    """Copy parts `times` times, each copy shifted by `by` (LDU) from the previous; copies that would
    collide are dropped and listed. Parts inside one placed submodel ("p94.p12", "p94.p13") are copied in that
    submodel: every copy of it gets them. Reply: `ids` - the copies, in order (also as `made`) -,
    `dropped_copies`."""
    s = _sess()
    ids = [ids] if isinstance(ids, str) else list(ids)
    r = s.duplicate(ids, by, times, model or None)
    if isinstance(r, dict) and r.get("made"):
        # (the copies' ids were under `made` alone: a treehouse's designer looked for `ids`, as other tools name
        # them, found nothing and went looking for the copies by their box)
        r = dict(ids=list(r["made"]), **r)
        r.update(_inside(s, ids[:1], model))
    return _j(r)


@mcp.tool()
def mirror(ids: list[str], axis: str = "x", at: float = 0.0, model: str = "", into: str = "",
           step: int = 0, steps: dict | None = None) -> str:
    """Mirrored copies of parts across the plane axis=at (e.g. the other side of a car): the same part
    turned to match, or its counterpart (Left/Right, Side A/B as the library declares). into: a submodel
    to put the copies in (default: the same model). Lists parts that have no mirror image.
    step=N gives every copy that booklet step; steps={"73": 79, "74": 80} maps the sources' steps (default: the
    copies keep their sources' steps). The reply: `ids` of the copies (also as `made`) and their verdict (joints,
    collisions)."""
    s = _sess()
    st_ = {int(k): int(v) for k, v in steps.items()} if steps else (step or None)
    r = s.mirror(ids, axis, at, model or None, into or None, step=st_)
    if r.get("made"):
        r = dict(ids=list(r["made"]), **r)
    if r.get("made") and not into:
        r["verdict"] = s.verdict(r["made"], model or None, scene=True)
    return _j(r)


@mcp.tool()
def make_submodel(ids: list[str], name: str, model: str = "") -> str:
    """Move parts into a new submodel and leave one reference to it in their place (reuse it with attach)."""
    return _j(_sess().make_submodel(ids, name, model or None))


@mcp.tool()
def flatten_submodel(id: str, step: int = 0, model: str = "") -> str:
    """The opposite of make_submodel: dissolve the placed submodel `id` into the model it sits in. Its parts
    keep their world poses and become that model's own parts (new ids, listed in the reply; step = the placed
    submodel's step, or `step`). For a subassembly built as a submodel, placed with attach, and wanted flat in
    the main model with its booklet step. One undo step."""
    try:
        s = _sess()
        r = s.flatten(id, model or None, step or None)
        r["verdict"] = s.verdict(list(r["ids"].values()), model or None, scene=True)
        return _j(r)
    except (KeyError, ValueError) as e:
        return _j(dict(error=str(e)))


@mcp.tool()
def move_into(ids: list[str], into: str, model: str = "") -> str:
    """Move parts of a model into a submodel placed in it - a porch built in the main model into the storey it
    belongs to, a lamp into its street block - where they stand: each keeps its place in the scene and its id
    (seen from the model it was in: "<into>.<id>", `inside`); a part's stickers go with it; their steps go after
    the submodel's own (`steps`). The submodel must stand once (own_copy(into) first). One undo step."""
    s = _sess()
    try:
        r = s.move_into(ids, into, model or None)
    except (KeyError, ValueError) as e:
        return _j(dict(error=_msg(e)))
    try:
        r["verdict"] = s.verdict(list(r["inside"].values())[:200], model or None, scene=True)
    except Exception:
        pass
    return _j(r)


@mcp.tool()
def own_copy(id: str, name: str = "", model: str = "") -> str:
    """A placed submodel that stands more than once (two bays with one door submodel, a row of houses) takes a
    submodel of its own for this placement: a copy of the one it placed, under a new name (bay_door_2.ldr, or
    name=), its parts under the same ids - "p432.p49" still names the same hand wheel. What is done in it after
    is done to this placement alone: drive(<a part in it>, by=, apply=True) poses one door open in the scene
    (`posed_inside`), recolour, add or remove parts with model=<its new name>. A submodel that stands once is
    its own already (`already_its_own`). One undo step."""
    try:
        return _j(_sess().own_copy(id, model or None, name or None))
    except (KeyError, ValueError) as e:
        return _j(dict(error=e.args[0] if isinstance(e, KeyError) and e.args else str(e)))


@mcp.tool()
def tread(around: list[str], link: str = "57518", color: str = "Black", links: int = 0, step: int = 0,
          model: str = "") -> str:
    """Lay a tread or a chain round its wheels, link by link. `around`: the ids of the wheels of ONE loop, on
    parallel axles in one plane - sprockets (57519: 10 teeth, 57520: 6, 42529: 14) for the wide tread links
    (link="57518", or "88323", the one with pin holes), gears with an even number of teeth for the chain link
    ("3711") and the narrow tread link ("3873"; a link takes two teeth). A tracked vehicle has two treads: one
    call for each side. The loop runs the short way round all the wheels named (`runs_over`: those a straight
    run lies on, like the rollers under a track; `not_touched`: those inside the way) and gets the fewest links
    that go round, or links=N.
    The reply: `id` - the loop is a submodel placed once, its links parts like any other: remove_part(id) takes
    it off again (after a wheel was moved: take it off and lay it anew); `links`; `way_round_ldu`; `slack_ldu`,
    what the loop is longer than its way. A tread wants little slack: with more than a few LDU `hangs_loose`
    says so and `tight` names the distance between two axles at which a loop goes round with none (two equal
    sprockets: a whole number of links - 30 LDU, 1.5 studs - between their axles; steps of 3 studs keep both
    on the stud grid). `verdict`: what the links run into, such as a frame beam that reaches past the
    sprockets' rims.
    From then on mechanism() lists the wheels among the gear meshes (kind "chain or tread": they turn rim for
    rim - a 10-tooth and a 6-tooth sprocket 3 to 5), drive() and travel() turn them together, physics() stands
    the model on the lower run, the parts list counts the links. In drive()'s own result the links stay where
    they are drawn while the wheels turn (the studio's Motion tab shows them running round). A wheel the loop
    only touches (fewer than three links on it) is not driven."""
    s = _sess()
    try:
        out = s.tread(around, link, color, links or None, model or None, step or None)
    except (KeyError, ValueError, IndexError) as e:
        return _j(dict(error=e.args[0] if isinstance(e, KeyError) and e.args else str(e)))
    out["verdict"] = s.verdict(out["id"], model or None, scene=True)
    out["rev"] = s.rev
    return _j(out)


@mcp.tool()
def flex(kind: str, start: str | list, end: str | list, color: str = "Black", model: str = "") -> str:
    """Lay a flexible hose/cable between two ends: start/end = "p3:2" (connector 2 of part p3; the hose
    leaves along it) or [[x,y,z],[dx,dy,dz]]. kind: ribbed_hose, hose_12l, hose_11_5l, hose_10l. Returns
    its length (LDU and studs, to pick the part length) and the generated submodel.
    A flexible axle bent between two holes: kind flex_axle_7 (32580), flex_axle_11 (32199), flex_axle_12,
    flex_axle_14, flex_axle_16, flex_axle_19; start/end = the holes its tips go into (e.g. a 1/2 pin's hole);
    the path is made exactly as long as the axle (an error if the holes are too far apart). A part that hangs
    on a flexible axle alone is held by it: check() still lists it as joined to nothing; mechanism(), drive()
    and travel() take it to stay where it is, and what meets it stops there.
    A rigid 3 mm hose (Flex-System hose; parts lists call it 75cNN): kind rigid_hose_<N> for its length in
    studs (rigid_hose_9 = 75c09, LDraw 76324), start/end = the holes its ends push into (axle holes, pin holes);
    it leaves each hole by the mouth facing the other end and is exactly N studs long. It counts as one piece
    of its step and as its part in the BOM; give it its step with set_step."""
    try:
        return _j(_sess().flex(kind, start if isinstance(start, str) else tuple(start),
                               end if isinstance(end, str) else tuple(end), color, model or None))
    except (KeyError, ValueError, IndexError) as e:
        return _j(dict(error=str(e)))


@mcp.tool()
def bunting(a: str, b: str, length: int = 0, flags: int = -1, flag: str = "44676a",
            colors: list | str = "Red,Yellow,Blue,White", color: str = "Black", model: str = "",
            dry_run: bool = False) -> str:
    """A string of flags hung between two free studs - over a street from lamp post to lamp post, along a fair's
    booths, from a facade to a tree. a, b: a stud ("p3:c0") or a part (its free stud nearest the other end - a
    round 1 x 1 plate's on top of a pole too); each end of the string - a round 1 x 1 end stud with a stud on top -
    sits on it. Where another string's end sits there already (two strings from one pole), this one's end goes on
    the stud on top of that end, as the sets tie them (`on_a_string_end`). The string is a braided string
    with end studs as made, 11, 21, 31 or 41 studs long (length=; 0: the shortest that reaches), hanging as a
    string of that length hangs between those two points (`sag_ldu`: how far its middle drops), drawn out of
    LDraw's own flexible sections and counted in the parts list as its part (76384, 75924, 14225, 71149); like a
    hose it takes no part in the checks. flags: how many hang on it by their clips (-1: as many as fit a stud
    apart; 0: none), flag: which (44676a the 2 x 2 trapezoid, 80324 with a flared edge, 2335 square), colors: in
    turn along it. The flags are parts in a submodel of their own (`flags_id`), noted as meant to hang loose -
    `collisions` says what they run into; `why_this_length` why a string longer than the ends' distance hangs (a
    21-stud string reaches 20 studs). dry_run=True hangs nothing and says the same (the string, its sag, the flags
    and what they would run into). One undo step."""
    s = _sess()
    rev0 = s.rev
    try:
        out = s.bunting(a, b, length, None if flags < 0 else flags, flag, colors, color, model or None)
    except (KeyError, ValueError) as e:
        return _j(dict(error=_msg(e)))
    if out.get("flags_id"):
        try:
            v = s.verdict(out["flags_id"], model or None, scene=True)
            out["collisions"] = (v.get("collisions") or [])[:12]
        except Exception as e:
            out["check"] = f"not checked: {e}"
    if dry_run:
        # (a planner tried strings in a scratch model to see how one would hang - round 34)
        if s.rev != rev0:
            s.undo()
            if s._redo:
                s._redo.pop()
        out = dict(dry_run="nothing was hung: this is what hanging it would give (the ids it would get)", **out)
    out["rev"] = s.rev
    return _j(out)


@mcp.tool()
def mosaic(image: str, width: int = 32, tiles: bool = False, model: str = "") -> str:
    """Turn a picture (path) into a mosaic of 1xN plates (tiles=True: smooth tiles) `width` studs wide, on
    16x16 plates, colours matched perceptually to LEGO's solid colours. Returns the part counts."""
    return _j(_sess().mosaic(image, width, tiles, model or None))


@mcp.tool()
def sculpture(mesh: str, width: int = 16, hollow: int = 0, color: str = "Light_Bluish_Grey", up: str = "y",
              model: str = "") -> str:
    """Build a 3D model file (OBJ/STL path) out of plates, `width` studs across (up: "y" or "z").
    hollow=N keeps a shell N studs thick. Plates alternate direction layer by layer; reports floating
    pieces (overhangs that need support) and whether it stands."""
    return _j(_sess().sculpture(mesh, width, hollow, color, up, model or None))


def _sticker_view(n) -> tuple[float, float]:
    """lat, lon of a camera that looks at a face with outward normal n a little from its front-left and above."""
    n = np.asarray(n, float)
    lat = math.degrees(math.asin(max(-1.0, min(1.0, -float(n[1])))))
    lon = math.degrees(math.atan2(float(n[0]), -float(n[2]))) if abs(lat) < 85 else 0.0
    lat = max(-70.0, min(70.0, lat + (12.0 if abs(lat) < 60 else 0.0)))
    return lat, lon - 18.0


def _sticker_picture(s, ids, n, model, name) -> str:
    """Two views side by side: the part with its stickers alone, straight at the face; the same in the model."""
    from PIL import Image, ImageDraw
    p = _out_dir() / name
    lat, lon = _sticker_view(n)
    tmp = [p.with_name(p.stem + f"__{k}.png") for k in range(2)]
    render(s, tmp[0], model=model or None, highlight=ids, others="normal", only=ids, frame=ids, lat=lat, lon=lon,
           size=(480, 360), ambient=0.6)
    render(s, tmp[1], model=model or None, highlight=ids, others="normal", frame=ids, lat=lat, lon=lon,
           size=(480, 360), zoom=0.55, ambient=0.6)
    from . import stickers as _stk
    ims = [Image.open(t).convert("RGB") for t in tmp]
    out = Image.new("RGB", (966, 382), "white")
    dr = ImageDraw.Draw(out)
    fnt = _stk.font_for("the part and its stickers in the model", "sans", False, 14)[0]
    for k, (im, lab) in enumerate(zip(ims, ("the part and its stickers", "in the model"))):
        out.paste(im, (k * 486, 22))
        dr.text((k * 486 + 6, 3), lab, fill=(0, 0, 0), font=fnt)
    out.save(p)
    for t in tmp:
        t.unlink()
    return str(p)


@mcp.tool()
def sticker_faces(id: str, model: str = "") -> str:
    """The faces of a placed part a sticker can go on - before sticker(): for each its `face` id ("f1") and
    `name` ("front", "top", "slope front", "back 2"), `free` (the flat area on it that nothing of the part
    stands on, [width, height] LDU as one reads a sticker there), `sticker` (the largest sticker it takes, a
    little in from the edges), `looks` (its outward direction in the model, a vector; `facing`: "-z", "+x" ...
    for a face square to the axes, as placement replies name directions), `middle` (its middle in the
    model), and `covered_by`: parts of the model standing on it (a sticker there would be hidden). On a wall or
    a slope "up" is up the model; on a face that looks up the sticker is read from the model's front.
    `between_studs`: studs stand on it - only a thin strip between them is free. `default`: the face sticker()
    takes when none is named. A round face ("round front": a round brick's side, a tank, a curved slope) has
    `round` - its radius and axis, how much of it is free all round: a sticker there is bent round it, `free`
    measured round it (at most 150 degrees of it; `free_all_round` all of it)."""
    return _j(_sess().sticker_faces(id, model or None))


@mcp.tool()
def sticker(on: str, text: str = "", face: str = "", size: list[float] | None = None,
            at: list[float] | None = None, turn: int = 0, background: str = "", ink: str = "Black",
            draw: list[dict] | None = None, image: str = "", font: str = "sans", bold: bool = True,
            align: str = "center", vertical: bool = False, border: str | list = "", padding: float = -1.0,
            fit: str = "contain", film: str = "", part: str = "", model: str = "", dry_run: bool = False,
            picture: bool = True, replace: str | bool = "") -> str:
    """Put a sticker on a face of a placed part: a shop's name over its door, a house number, a dial on a
    dashboard, a number plate, a road sign. brickcad draws it - `text` (lines split by "\n", as large as fits;
    Chinese, Japanese and Korean too), `draw` (shapes), `image` (a picture file) on a `background` colour
    (default White; "clear": none - the part shows through; a background alone: a plain coloured sticker) - and carries it in the model's own file (other LDraw programs
    that read TEXMAP show it); or part="<number>" puts one of LDraw's stickers of official sets (stickers()
    finds them). The sticker goes with its part wherever it is moved, and out with it when it is removed.
    on: the part's id. face: an id or name sticker_faces() gives ("f2", "front", "top", "slope front", "round
    front"), or the way it looks ("-x", "+z": its `facing`); none: the largest free face (a tile's top, a brick's
    front, a slope's slope, a round brick's or a tank's side). The names are the model's (its front looks toward
    -z) - but on a minifig's torso or head "front" and "back" are its own: a runner's chest wherever it looks
    (`its_own`). On a round face the sticker is bent round it (the
    reply's `round`: how many degrees it wraps) - its size as printed, flat, and `at` measured round it; on an
    upright one its width goes round (turn=1: its height, the lettering up the axis), on one that lies (a curved
    slope, a tank on its side) its height. LDraw's stickers (part=) are flat: flat faces only.
    size: [width, height] LDU as the sticker is read (1 stud = 20; default: as large as the face takes, 1 LDU in
    from its edges). at: [right, up] LDU from the middle of the face's free area. turn: quarter turns
    anticlockwise as one looks at it (1: its top to the left - lettering up a tall narrow face).
    Colours: LDraw names ("Dark_Red", "Bright_Light_Orange") or "#RRGGBB". ink: the text's colour.
    font: "sans", "serif", "mono", "artistic", "formal", "playful" or a font file; align: left/center/right; vertical: one character under another
    (columns right to left, as Chinese signs are); border: a colour, or [colour, width LDU]; padding: LDU kept
    clear round the text (default an eighth of the smaller side). fit (image): contain, cover or stretch.
    draw: shapes in LDU from the sticker's top left (x right, y down), in order, before the text -
      {"rect": [x, y, w, h], "fill": c, "outline": c, "width": lw, "radius": r}, {"circle": [cx, cy, r], ...},
      {"ellipse": [x, y, w, h], ...}, {"line": [x1, y1, x2, y2, ...], "color": c, "width": lw},
      {"polygon": [x1, y1, ...], "fill": c}, {"arc": [cx, cy, r, from_deg, to_deg], "color": c, "width": lw},
      {"text": "...", "box": [x, y, w, h], "color": c, "size": letter height LDU (a capital's; a Chinese
       character's whole height - smaller where the box is too small: the reply's `text_shrunk_to_fit`),
       "align": a, "font": f},
      {"image": path, "box": [x, y, w, h], "fit": "contain"}.
    film: the film's colour at its edges (default the background's). dry_run: say where it would go, change
    nothing. replace: the sticker it takes the place of - an id ("p482": where face, size and at are not given
    it goes where that one was, as large) or "over" (those on the face it would lie over) - in one change (undo
    puts the old one back); without it a second sticker is put over the first (`over_stickers`).
    The reply: `id` (the sticker's, as every placing tool says it; `sticker` too), the face, size, `covered_by`
    (parts standing on it), `overhang`
    (how far it reaches past the free area), `over_stickers` (stickers on that face it lies over),
    `characters_no_font_has` (with dry_run: no font on the machine has them - put on, it is refused: they would
    print as boxes), and `picture`: the part with its stickers straight on, and in the
    model. sticker_sheet() prints the model's stickers at their true size."""
    s = _sess()
    design = dict(background=background or None, ink=ink, draw=draw or None, image=image or None, font=font, bold=bold,
                  align=align, vertical=vertical, border=border or None, padding=None if padding < 0 else padding,
                  fit=fit)
    if part:
        design = {}
    over = replace is True or str(replace).strip().lower() == "over"
    rep = [] if over or replace in (None, False, "") else [x.strip() for x in str(replace).split(",") if x.strip()]
    for x in rep:
        info = s.sticker_info(x, model or None)            # (a KeyError or "is no sticker" for anything else)
        if x == rep[0] and info.get("on") == str(on) and info.get("face"):
            # where the old one was, as large, unless said otherwise
            face = face or info["face"]
            size = size if size is not None else info["size"]
            at = at if at is not None else info.get("at")
            turn = turn or info.get("turn", 0)
    with s.one_step():
        if rep and not dry_run:
            for x in rep:
                s.remove(x, model or None)
        out = s.stick(on, face=face or None, text=text, size=size, at=at, turn=turn, part=part or None,
                      film=film or None, model=model or None, dry_run=dry_run, **design)
        if over and out.get("over_stickers"):
            if not dry_run:
                for x in out["over_stickers"]:
                    s.remove(x, model or None)
            out["replaced" if not dry_run else "would_replace"] = out.pop("over_stickers")
    if rep:
        out["replaced" if not dry_run else "would_replace"] = rep
    if not dry_run and out.get("sticker"):
        # (its id as `id`, as every placing tool says it: a city centre's site planner read r["id"] and got None,
        # round 33)
        out = dict(id=out["sticker"], **out)
    if not dry_run:
        out["rev"] = s.rev
        if picture:
            try:
                out["picture"] = _sticker_picture(s, [on, out["sticker"]], out["face"]["looks"], model,
                                                  f"sticker_{out['sticker'].replace('.', '_')}.png")
            except Exception as e:
                out["picture_error"] = str(e)[:200]
    return _j(out)


@mcp.tool()
def stickers(query: str = "", size: list[float] | None = None, limit: int = 12, picture: bool = False) -> str:
    """LDraw's stickers of official sets (2,700 of them) by words of their titles and keywords ("police",
    "number 7", "taxi"), nearest a size [width, height] LDU first when one is given (sticker_faces() says
    what a face takes). Each row: part, title, size (LDU), studs. picture=True draws them, numbered.
    sticker(on, part=<part>) puts one on a part. A sticker of one's own - any text, shapes, a picture - is
    sticker(on, text=...)."""
    s = _sess()
    from . import stickers as _stk
    rows = _stk.search_library(s.lib, query, size=size, limit=max(1, min(int(limit), 40)))
    for r in rows:
        if "size" not in r:
            fl = s.lib.flat(r["part"] + ".dat")
            if fl is not None and len(fl.tris):
                w, h = _stk.size_of(fl)
                r["size"] = [round(w, 1), round(h, 1)]
        r.pop("keywords", None)
    out = dict(found=len(rows), stickers=rows)
    if not rows:
        out["hint"] = "nothing found: fewer words, or draw one's own - sticker(on, text=...)"
    if picture and rows:
        from PIL import Image, ImageDraw
        from .session import _renderer
        sc = s.doc().scope
        cell = 220
        cols = min(4, len(rows))
        sheet = Image.new("RGB", (cols * cell, ((len(rows) + cols - 1) // cols) * (cell + 18)), "white")
        dr = ImageDraw.Draw(sheet)
        fnt = _stk.font_for("0123456789. abcdefghijklmnopqrstuvwxyz", "sans", False, 13)[0]
        for k, r in enumerate(rows):
            sz = r.get("size") or [40, 40]
            sc_ = (cell - 20) / max(sz[0], sz[1], 1)
            w_px, h_px = max(8, int(sz[0] * sc_)), max(8, int(sz[1] * sc_))
            try:
                im = _stk.flat_picture(_renderer(s), sc, r["part"] + ".dat", 15, w_px, h_px)
            except Exception:
                continue
            x, y = (k % cols) * cell, (k // cols) * (cell + 18)
            sheet.paste(im.convert("RGB"), (x + (cell - w_px) // 2, y + 18 + (cell - 20 - h_px) // 2))
            dr.text((x + 4, y + 2), f"{k + 1}. {r['part']}", fill=(0, 0, 0), font=fnt)
        p = _out_dir() / f"stickers_{abs(hash(query)) % 10 ** 6}.png"
        sheet.save(p)
        out["picture"] = str(p)
    return _j(out)


@mcp.tool()
def sticker_sheet(model: str = "", name: str = "stickers", dpi: int = 300) -> str:
    """The model's stickers on a printable sheet (A4, PNG pages and one PDF), each at its true size (1 LDU =
    0.4 mm), numbered as the building instructions number them, with how many of each and a line round each to
    cut along - for sticker paper. Print at 100% (no scaling): the bar on the sheet is 50 mm. Also the list:
    number, part, size (mm), count, the parts they go on. LDraw's own stickers of official sets are drawn too."""
    s = _sess()
    from . import stickers as _stk
    return _j(_stk.sheet(s, _out_dir() / name, model=model or None, dpi=int(dpi)))


def _held_piece(s, mname: str) -> tuple[set, set] | None:
    """(the parts of the model's main piece - the one its base is in, else the biggest -, every part there is) by
    their ids - or None."""
    try:
        insts, owners, rep = s._report(mname, True)
        _i, _o, lo, hi = s._boxes(mname)
    except Exception:
        return None
    if not rep.pieces:
        return None
    ok = np.isfinite(lo).all(1)
    main = None
    if ok.any() and len(lo) == len(owners):
        bottom = hi[ok, 1].max()                              # (y down: the lowest point is the largest y)
        base = [k for k in range(len(insts)) if ok[k] and hi[k, 1] >= bottom - 0.5
                and hi[k, 0] - lo[k, 0] >= 159.0 and hi[k, 2] - lo[k, 2] >= 159.0]
        if base:
            main = next((p_ for p_ in rep.pieces if base[0] in p_), None)
    if main is None:
        main = rep.pieces[0]
    return {owners[k] for k in main}, set(owners)


def _left_loose(s, mname: str, before, out: dict):
    """Say which parts taking parts out has left in no piece with the rest - the leaves of a tree whose trunk went,
    a door whose frame went (two designers of round 30 found them loose, in the way of what they built next)."""
    after = _held_piece(s, mname)
    if before is None or after is None:
        return
    now_loose = sorted(x for x in before[0] - after[0] if x in after[1])
    if now_loose:
        out["left_loose"] = dict(ids=now_loose[:30], n=len(now_loose),
                                 what="held to the rest only through what was taken out: loose now - remove_part "
                                      "them too, or hold them; undo() puts it all back")


@mcp.tool()
def remove_part(id: str | list | dict, model: str = "") -> str:
    """Delete a part. One inside a placed submodel ("p94.p12") is taken out of that submodel: out of every copy
    of it (`in_submodel` says how many). id: one id, or a list of them ("p3,p7" too) - or the `ids` minifig()
    replied with, the whole figure -: all taken out as one change (one undo puts them back); `not_found`
    names any that were not there (a box search missed a figure's two hands, and they were left loose)."""
    s = _sess()
    if isinstance(id, dict) or isinstance(id, (list, tuple)) or (isinstance(id, str) and "," in id):
        vals = list(id.values()) if isinstance(id, dict) else (id.split(",") if isinstance(id, str) else list(id))
        ids_ = []
        for v_ in vals:
            for x_ in (v_ if isinstance(v_, (list, tuple)) else [v_]):
                x_ = str(x_).strip()
                if x_ and x_ not in ids_:
                    ids_.append(x_)
        if not ids_:
            return _j(dict(error="id: a part's id, or a list of them"))
        gone, missing, with_, went_ = [], [], [], set()
        note = _inside(s, ids_, model)
        mname_ = s._model_name(model) if model else s.main
        held0 = _held_piece(s, mname_)
        with s.one_step():
            for x_ in ids_:
                try:
                    s.remove(x_, model or None)
                    gone.append(x_)
                    pre_ = x_.rsplit(".", 1)[0] + "." if "." in x_ else ""
                    w_all = [pre_ + w_ for w_ in getattr(s, "removed_with", []) or []]
                    went_.update(w_all)
                    with_ += [w_ for w_ in w_all if w_ not in ids_]
                except KeyError:
                    if x_ in went_:
                        gone.append(x_)          # (a sticker that went already, with the part it was on)
                        continue
                    missing.append(x_)
        out = dict(removed=gone, n=len(gone), **note, rev=s.rev)
        if with_:
            out["stickers_too"] = with_
        if missing:
            out["not_found"] = missing
            # (said where it is read: a garage's floors were laid twice - the ids of a floor's parts, given
            # without model=, removed nothing, and `not_found` went unread)
            hint = s._inner_hint(missing[0], model or None)
            msg = (f"{len(missing)} of the {len(ids_)} ids are no part of {mname_}" +
                   (hint or ": list_parts() names its parts - a part of a placed submodel goes by its dotted id "
                             "(\"p94.p12\"), or give model= the submodel's name"))
            if not gone:
                return _j(dict(error="nothing was removed: " + msg, not_found=missing, rev=s.rev))
            out = dict(warning=msg, **out)
        if gone:
            _left_loose(s, mname_, held0, out)
        return _j(out)
    note = _inside(s, [id], model)
    mname_ = s._model_name(model) if model else s.main
    held0 = _held_piece(s, mname_)
    try:
        was_ = s.locate(id, model or None)[1].name
    except KeyError:
        was_ = None
    left0 = set(s.unplaced()) if was_ in s.models else None
    s.remove(id, model or None)
    out = dict(removed=id, **note)
    if getattr(s, "removed_with", None):
        pre_ = str(id).rsplit(".", 1)[0] + "." if "." in str(id) else ""
        out["stickers_too"] = [pre_ + w_ for w_ in s.removed_with]       # (stuck on it: they went with it)
    if left0 is not None:
        left = {k: v for k, v in s.unplaced().items() if k not in left0}
        if left:
            # (its definition stays in the file, and with it its parts in bom(): said, with what takes it out)
            out["placed_nowhere_now"] = dict(submodels=left, what="still in the file, placed nowhere: bom() lists "
                                             "their parts apart; remove_submodel(name) deletes one for good")
    _left_loose(s, mname_, held0, out)
    return _j(out)


@mcp.tool()
def remove_submodel(name: str) -> str:
    """Delete a submodel's definition from the file: one that nothing places any more (bom() and
    describe_model() name them - what is left when every placing of a submodel was removed). One still placed
    is refused, with where: remove_part those placings first, or flatten_submodel to keep its parts.
    One undo step."""
    return _j(_sess().remove_submodel(name))


@mcp.tool()
def swap_part(id: str | list, part: str, color: str = "", model: str = "", face: str = "") -> str:
    """Another part in the place of a placed one - a tyre of another size on the same rim, a 5-long beam for
    a 7-long, a plain tile for a printed one: the part keeps its id, position, turn and building step (and
    its colour unless `color` is given), where remove_part + add_part give a new id at the end of the build
    order and want the pose worked out again. A part inside a placed submodel ("p94.p12") is swapped in that
    submodel - in every copy of it. The new part sits with ITS origin and axes where the old one's were: for
    parts of one family (tyres, beams, plates from the same corner) that is the same place; `verdict` says
    what it is joined to now and what it collides with - look at it, and undo() if it is not what was meant.
    One undo step.
    id: one id, or a list of them ("p3,p7" too): all swapped as one change - one undo, one check at the end
    (`verdict` of them all; `no_longer_joined_to`: {id: the parts it held and holds no more}) - not a call and
    two checks a part (72 bricks took 45 s).
    face="+x" (or "-x", "+z", "-z"): the new part turned about the upright through the middle of its base so
    that what it offers sideways - side studs, a clip, a ball - (else its slope's face, its glass, its tall
    side) points that way: a brick with studs on one side swapped into a wall keeps the old brick's turn, which
    may point its studs into the house. A base longer one way than the other turns only half round (its cells
    stay the ones the old part took); one that would have to turn a quarter is left as it is and said
    (`not_turned`)."""
    s = _sess()
    num = lambda n: n[:-4] if n.lower().endswith(".dat") else n
    ids = [i_.strip() for i_ in (id.split(",") if isinstance(id, str) else id) if str(i_).strip()]
    if not ids:
        return _j(dict(error="id: a placed part's id, or a list of them"))
    want = None
    if face:
        want = _face_vector(face)
        if want is None or abs(want[0]) > 1e-6 and abs(want[2]) > 1e-6:
            return _j(dict(error="face is one of \"+x\", \"-x\", \"+z\", \"-z\": the way the new part's side studs "
                                 "(or clip, ball, slope's face, glass) should point"))
    single = isinstance(id, str) and len(ids) == 1
    if single:
        before = {ids[0]: set(s.verdict(ids[0], model or None).get("joined", {}))}
    else:
        try:
            before = _partners(s, ids, model)
        except KeyError as e:
            return _j(dict(error=_msg(e)))
    done, not_turned, turned = [], [], {}
    with s.one_step():
        for i_ in ids:
            try:
                r = s.swap(i_, part, color or None, model or None)
            except KeyError as e:
                if single:
                    return _j(dict(error=_msg(e)))
                not_turned.append(dict(id=i_, error=_msg(e)))
                continue
            done.append((i_, r))
            if want is not None:
                t_ = _turn_to_face(s, i_, want, model)
                if isinstance(t_, str):
                    not_turned.append(dict(id=i_, why=t_))
                elif t_:
                    turned[i_] = t_
    if not done:
        return _j(dict(error="nothing swapped", not_swapped=not_turned, rev=s.rev))
    if single:
        i_, r = done[0]
        v = s.verdict(i_, model or None, scene=True)
        lost = sorted(before[i_] - set(v.get("joined", {})))
        out = dict(id=i_, was=num(r["was"]), now=num(r["now"]), color=s.lib.colours.name(r["color"]),
                   at=_pose(s, i_, model)[:3, 3], verdict=v, rev=s.rev, **_inside(s, [i_], model))
        if lost:
            out["no_longer_joined_to"] = lost
    else:
        got = [i_ for i_, _ in done]
        v = s.verdict(got, model or None, scene=True)
        after = _partners(s, got, model)
        lost = {i_: sorted(before.get(i_, set()) - after.get(i_, set())) for i_ in got}
        lost = {k_: v_ for k_, v_ in lost.items() if v_}
        was = {}
        for _, r in done:
            was[num(r["was"])] = was.get(num(r["was"]), 0) + 1
        out = dict(swapped=len(got), ids=got, was=was, now=num(done[0][1]["now"]),
                   **({"color": s.lib.colours.name(done[0][1]["color"])} if color else {}),
                   verdict=v, rev=s.rev, **_inside(s, got, model))
        if lost:
            out["no_longer_joined_to"] = lost
    if turned:
        out["turned"] = turned
    if not_turned:
        out["not_turned" if want is not None else "not_swapped"] = not_turned
    return _j(out)


def _partners(s, ids, model) -> dict:
    """{id: the ids of the parts it is joined to} for the given placed parts, from one look at the model."""
    mname = s._model_name(model) if model else s.main
    insts, owners = s._parts(mname)
    want = set(ids)
    mine = lambda o: o if o in want else (o.split(".")[0] if o.split(".")[0] in want else None)
    sub = {k for k, o in enumerate(owners) if mine(o)}
    missing = sorted(want - {mine(owners[k]) for k in sub})
    if missing:
        raise KeyError(f"no part {missing[0]!r} in {mname}")
    rep = s._report_about(mname, insts, sub)
    out = {i_: set() for i_ in ids}
    for j in rep.joints:
        a_, b_ = mine(owners[j.a]), mine(owners[j.b])
        if a_ and a_ != b_:
            out[a_].add(owners[j.b])
        if b_ and b_ != a_:
            out[b_].add(owners[j.a])
    return out


def _turn_to_face(s, rid: str, want, model):
    """Turn placed part `rid` about the upright through the middle of its base so that its side studs (clip,
    ball; else its slope's face, glass, tall side) point along `want`. The degrees turned (0: it already did),
    or why not (a string)."""
    _, ref, F = s.locate(rid, model or None)
    name = ref.name
    fl = s.doc().scope.flat(name) if s.doc().scope.file(name) is not None else s.lib.flat(name)
    if fl is None or not len(fl.tris):
        return "it has no shape to turn by"
    lo, hi = fl.bbox()
    h_ = _orientation(s, name, s.doc().scope.file(name) or s.lib.file(name), fl, lo, hi, s.connectors(name))
    v_ = None
    for key_ in ("sideways", "slope_faces", "glass_or_door_side", "tall_side"):
        if h_.get(key_):
            v_ = np.asarray(h_[key_]["toward"] if key_ == "sideways" else h_[key_], float)
            break
    if v_ is None:
        return "nothing on it points one way sideways (no side studs, clip, ball, slope, glass or tall side)"
    M = F @ np.asarray(ref.m, float)
    w = M[:3, :3] @ v_
    w[1] = 0.0
    if np.linalg.norm(w) < 0.5:
        return "what it offers sideways does not point sideways as it lies"
    w = w / np.linalg.norm(w)
    for t_ in (0, 90, 180, 270):
        a_ = np.radians(t_)
        Ry = np.array([[np.cos(a_), 0, np.sin(a_)], [0, 1, 0], [-np.sin(a_), 0, np.cos(a_)]]).round(9)
        if float((Ry @ w) @ np.asarray(want, float)) > 0.9:
            break
    else:
        return "no quarter turn points it that way"
    if t_ == 0:
        return 0
    # the middle of its base: of its upright studs (else its stud holes) - its box takes in the side studs, and a
    # brick turned half round about the box's middle stood 4 LDU off its cells
    cs_ = s.connectors(name)
    up_ = [c["at"] for c in cs_ if c["what"] == "stud" and c["axis"][1] < -0.9] or \
        [c["at"] for c in cs_ if c["what"] == "stud hole" and abs(c["axis"][1]) > 0.9]
    if up_:
        U = np.asarray(up_, float) @ M[:3, :3].T
        mid_ = np.append((np.asarray(up_, float).min(0) + np.asarray(up_, float).max(0)) / 2, 1.0)
        span = np.ptp(U, axis=0)
    else:
        mid_ = np.append((np.asarray(lo, float) + np.asarray(hi, float)) / 2, 1.0)
        span = np.abs(M[:3, :3] @ (np.asarray(hi, float) - np.asarray(lo, float)))
    if t_ in (90, 270) and abs(float(span[0]) - float(span[2])) > 1.0:
        return (f"it would have to turn {t_} degrees, and its base is longer one way than the other: it would no "
                f"longer take the cells the old part took")
    c_ = M @ mid_
    T = np.eye(4)
    T[:3, :3] = Ry
    T[:3, 3] = c_[:3] - Ry @ c_[:3]
    T[1, 3] = 0.0
    s.move(rid, m=(T @ M).tolist(), model=model or None)
    return t_


@mcp.tool()
def seats_by_book(part: str, pdf: str, step: int, color: str = "16", onto: list[str] | None = None,
                  using: list[int | str] | None = None, to: list[str] | None = None,
                  near: list[float] | None = None, within: float = 40.0, holes: bool = False,
                  align: list[list[float]] | None = None, to_all: bool = False, limit: int = 8,
                  only: bool = False, pair: bool = False, page: int = 0, picture: int = -1,
                  lat: float | None = None, lon: float | None = None, book_offset: int = 0,
                  model: str = "") -> str:
    """The seats that seats(...) lists for these arguments (same numbering), ranked by how well the model with the
    part in each seat matches the book's picture of `step`: one camera and one picture for all of them (found
    from the model as it stands, or lat/lon; page=N for a step whose finished picture is on a later page), so the
    numbers compare. For a part or subassembly with several clean seats nothing else tells apart - which way
    round it sits, which of two holes. Nothing is placed: attach(...same arguments..., seat=k) takes one.
    `fit` is the outline overlap, `colour_fit` the colour layout; a clear lead (0.9 against 0.7) is a result,
    a narrow one is not. If the reply carries `drawn_apart`, the book draws pieces apart with arrows - a part
    drawn apart cannot be placed by this."""
    from .booklet import rank_poses
    s = _sess()
    if align:
        try:
            align = [[[float(x) for x in a_], [float(x) for x in b_]] for a_, b_ in _align_pairs(align)]
        except ValueError as e:
            return _j(dict(error=str(e)))
    ss = _find_seats(s, part, onto, using, to, near, within, color, model, holes, align, to_all, limit, None, only,
                     pair)
    if not ss:
        return _j(dict(n=0, why=getattr(s, "seats_info", {}).get("why", "")))
    key_, cached, rev_ = _S["last_seats"]
    def joint_points(st):
        pts = []
        for j in st.joints:
            try:
                pts.append(s.conn_row(f"{j['to']}:c{j['to_conn']}", model or None)["at"])
            except Exception:
                pass
        return pts
    r = rank_poses(s, pdf, _book(pdf, book_offset), step, _out_dir(), part, color, [st.m for st in ss[:limit]],
                   page, picture, lat, lon, model or None, points=[joint_points(st) for st in ss[:limit]])
    _S["last_seats"] = (key_, cached, s.rev)        # the trial placements were undone: the listing still stands
    if "rows" not in r:
        return _j(r)
    rows = []
    for row in r["rows"]:
        st = ss[row["k"]]
        rows.append(dict(seat=row["k"], joints=len(st.joints), at=[round(float(v), 1) for v in st.m[:3, 3]],
                         **{k_: v for k_, v in row.items() if k_ != "k"}))
    rows.sort(key=lambda x: -(0.5 * x.get("fit", 0) + 0.5 * x.get("colour_fit", 0)))
    warn = {}
    if r.get("drawn_apart"):
        warn["warning"] = ("this picture draws some pieces apart from the model (arrows). If the part you are "
                           "placing is one of them, fit means nothing for it (on a test the right hole came "
                           "last by fit): go by `arrow_px` - how far, in the book's pixels, the holes each seat "
                           "joins lie from the heads of the arrows (smallest = where the arrows point); "
                           "`by_arrow` lists the seats in that order")
        if any("arrow_px" in x for x in rows):
            order = sorted((x for x in rows if "arrow_px" in x), key=lambda x: x["arrow_px"])
            warn["by_arrow"] = [x["seat"] for x in order]
            if order[0]["arrow_px"] > 40:
                warn["by_arrow_note"] = (f"every seat's holes lie far from the arrows' heads (nearest "
                                         f"{order[0]['arrow_px']:.0f} px): the camera or the model's outline is "
                                         f"off here, so this order is weak evidence")
            elif len(order) > 1 and order[1]["arrow_px"] - order[0]["arrow_px"] < 4:
                warn["by_arrow_note"] = "the first two seats are about as near the arrows: not decided by them"
    if r.get("note"):
        warn["note"] = r["note"]
    return _j(dict(**warn, camera=dict(lat=r["lat"], lon=r["lon"]), picture=r["picture"],
                   fit_without=r["fit_without"], ranked=rows))


@mcp.tool()
def close_loop(a: str, b: str, solution: int = -1, dry_run: bool = False) -> str:
    """Bring connector a ("p55:c2") and connector b ("p53.p39:c0") onto one line by turning the parts they are on
    about their joints - one side or both: a four-bar linkage the book closes with an axle through both holes (a
    strut hanging from one pivot, an upright on another). Turns found automatically (a part locked on an axle turns
    with the axle about the round hole it sits in); solutions ordered by total turn - the two branches of a
    linkage are mirror images: when two turn about as far, nothing is turned until solution=0 or 1 says which the
    book's picture shows (dry_run=True only lists). Ways that collide or pull the model apart are left out. Then
    attach the shaft with seats(to=[a, b], to_all=True)."""
    s = _sess()
    try:
        return _j(s.close_loop(a, b, apply=not dry_run, solution=None if solution < 0 else solution))
    except (ValueError, KeyError, IndexError) as e:
        return _j(dict(error=str(e)))


@mcp.tool()
def undo() -> str:
    """Undo the last change (a call that failed changed nothing, so it is not that one): says what it undid."""
    s = _sess()
    def state():
        return {(mn, r.id): (r.name, r.m.round(3).tobytes(), r.color) for mn, md in s.models.items()
                for r in md.refs}
    before = state()
    ok = s.undo()
    after = state()
    lab = lambda k: k[1] if k[0] == s.main else f"{k[1]} in {k[0]}"
    out = dict(undone=ok)
    if ok:
        gone = [lab(k) for k in before if k not in after]
        back = [lab(k) for k in after if k not in before]
        moved = [lab(k) for k in before if k in after and before[k] != after[k]]
        out.update({k: v[:20] for k, v in (("removed", gone), ("restored", back), ("moved_back", moved)) if v})
        if not (gone or back or moved):
            out["note"] = "the undone change left the parts as they are (a model or step edit)"
    return _j(out)


@mcp.tool()
def new_submodel(name: str) -> str:
    """Create a submodel (built in its own frame with model=name, then attached as one unit)."""
    s = _sess()
    n = s.new_model(name)
    d_ = s.models[n].display
    return _j(dict(model=n, **({"in_the_file": d_} if d_ and d_ != n else {})))


@mcp.tool()
def theme(name: str = "", kind: str = "", part: str = "", colour: str = "", since: int = 0, until: int = 0,
          top: int = 25) -> str:
    """What the official sets of a LEGO theme are made of, in numbers, from Rebrickable's tables of every set's
    parts. name: "City", "Technic", "Speed Champions", "Architecture", "Botanicals", "Star Wars", "Train",
    "Modular Buildings" ... - or the names fans in China use (城市组, 机械组, 超级赛车, 建筑组, 植物, 星球大战, 火车,
    街景) - a sub-theme by its path ("City / Fire"), several joined by "+". No name: the themes with the most sets.
    It answers how many sets the theme has, their years and sizes; its palette (colours by their share of the
    pieces); the kinds of parts it is built of (plates, tiles, slopes, curved, brackets that turn the studs,
    Technic ...); the parts most of its sets use (`in_sets`: the share of its sets that have the part; `lift`: how
    many times more often than in LEGO's sets at large; the colours they come in here); and the parts that mark it
    (in many of its sets, and far more than elsewhere).
    kind="slope" (or words of a part's name: "wedge plate", "bracket", "windscreen"): only such parts.
    colour="Dark_Bluish_Grey": the parts it uses most in that colour. part="93606": how the theme uses one part -
    the share of its sets, its colours, its years, the sets with most of it. since=2020 / until=: sets of those
    years only (Speed Champions cars went 8 studs wide in 2020; LEGO's trains are City's since 2006).
    Where the theme has a skill (`skill`: lego-city, lego-technic ...), read it: it says how the theme builds,
    and these numbers back it. Parts are given by Rebrickable's numbers; most are LDraw's too (`ldraw`: the number
    LDraw draws it as, where that differs - the bogie plate 4025 is 4092b; `in_ldraw`: false where brickcad's
    library has no part of that number - parts_search by its name)."""
    from . import themes as _themes
    s = _sess()

    def cn(c):
        try:
            return s.lib.colours.name(int(c))
        except Exception:
            return str(c)

    def has(p):
        try:
            if s.lib.has(p + ".dat"):
                return True
            alt_ = _themes.RB_LDRAW.get(str(p).lower())
            return alt_ if alt_ and s.lib.has(alt_ + ".dat") else False
        except Exception:
            return None
    try:
        top_ = max(1, min(int(top or 25), 100))
    except (TypeError, ValueError):
        top_ = 25
    return _j(_themes.describe(name, kind=kind, part=part, colour=colour, since=int(since) or None,
                               until=int(until) or None, top=top_, colour_name=cn, colour_code=s._color,
                               has_part=has))


@mcp.tool()
def colours(query: str = "", limit: int = 0, part: str = "") -> str:
    """LDraw colours matching a name ("red", "bluish grey", "trans"), most used in official sets first:
    {n, colours: [{code, name, rgb, used}]} - the first 20 (`of`: how many there are; limit= for more).
    Pass the name or the code as `color` to the other tools.
    part: only the colours that part has been made in, with the number of sets each (`sets`) - all of them
    unless limit= is given. Ask this before giving a part a colour: a model in colours its parts never came
    in cannot be bought. Several parts, by commas: the colours all of them came in (`sets`: the fewest of
    theirs) - parts that take one colour together: a figure's torso and arms "973,3818,3819" (minifig(torso=)
    gives the three the one colour), its legs and hips "3815b,3816c,3817c". A figure's arms (3818, 3819) take
    the torso's colours too: sets list a torso with its arms on as the torso alone. Several parts and a colour
    (query="Dark_Green", part="973,3901,2423"): which of them came in it, each on its own (`each`), and what
    the others came in - ask before building with them. parts_search("minifig hair", color=...) lists the
    parts of a kind made in a colour."""
    import json as _json
    from pathlib import Path as _P
    s = _sess()
    use = _json.loads((_P(__file__).parent / "data" / "colour_use.json").read_text(encoding="utf-8"))
    if query and not part and any(ch.isdigit() for ch in query):
        # (colours("3062b") is a part's number, not a colour's name: a fair's designer got {"n": 0} - round 31.
        # A number that is a colour's code stays one)
        try:
            known_code = s._color(query) is not None and query.strip().isdigit() and int(query) < 1000
        except Exception:
            known_code = False
        if not known_code:
            try:
                s._part_name(query)
                part, query = query, ""
            except Exception:
                pass
    q = query.lower().replace(" ", "_").replace("gray", "grey")
    made = None
    if part and "," in part:
        # (the colours several parts all came in: a city centre's site planner crossed the lists of a torso and its
        # two arms by hand, its first try having turned torsos white in silence - round 33)
        if "cat" not in _S:
            _S["cat"] = Catalog(s.lib)
        names_, mades_ = [], []
        for x_ in [y_.strip() for y_ in part.split(",") if y_.strip()]:
            try:
                nm_ = s._part_name(x_).removesuffix(".dat")
            except KeyError as e:
                return _j(dict(error=_msg(e)))
            m_ = _S["cat"].colours_of(nm_)
            if not m_:
                return _j(dict(parts=[x_], colours=[], note=f"no set inventory lists {x_} as a part of its own (a new, "
                                                             f"printed or renumbered part, or one listed only inside an "
                                                             f"assembly): ask colours(part=\"{x_}\")"))
            names_.append(nm_)
            mades_.append(m_)
        both_ = set(mades_[0]).intersection(*mades_[1:])
        made = {c_: min(m_[c_] for m_ in mades_) for c_ in both_}
        part_list = names_
        if query:
            # one colour asked of several parts that need not go together (a figure's hair, its torso, a tree's
            # leaves): which of them come in it, each on its own - and what the others come in (a town square's
            # designer found each one out after the call that used it; round 33)
            try:
                code_q = s._color(query)
            except Exception:
                code_q = None
            if code_q is not None:
                by_ = s.lib.colours.by_code
                nm_q = by_[code_q].name if code_q in by_ else str(code_q)
                each_ = [dict(part=n_, made=bool(m_.get(code_q)), sets=int(m_.get(code_q, 0)),
                              **({} if m_.get(code_q) else
                                 {"comes_in": [by_[c_].name if c_ in by_ else str(c_)
                                               for c_, _ in sorted(m_.items(), key=lambda kv: -kv[1])[:6]]}))
                         for n_, m_ in zip(names_, mades_)]
                return _j(dict(color=nm_q, each=each_,
                               what=f"each part on its own in {nm_q}: `made` (in how many sets), and the commonest "
                                    f"colours of those that were not (`comes_in`). With no colour asked, the colours all "
                                    f"of them came in"))
    elif part:
        part_list = None
        if "cat" not in _S:
            _S["cat"] = Catalog(s.lib)
        try:
            made = _S["cat"].colours_of(s._part_name(part).removesuffix(".dat"))
        except KeyError as e:
            return _j(dict(error=str(e)))
        if not made:
            try:
                within = _S["cat"].listed_within(s._part_name(part).removesuffix(".dat"))
            except Exception:
                within = {}
            if within:
                by = s.lib.colours.by_code
                most_ = sorted(within.items(), key=lambda x_: -sum(x_[1].values()))
                return _j(dict(part=part, colours=[],
                               listed_within=[dict(assembly=a_, colours=[dict(code=c_, name=by[c_].name if c_ in by else str(c_), sets=n_)
                                                                         for c_, n_ in sorted(cs_.items(), key=lambda x_: -x_[1])])
                                              for a_, cs_ in most_[:6]],
                               **({"more_assemblies": len(most_) - 6} if len(most_) > 6 else {}),
                               note="set inventories list this part only inside an assembly (the two halves of a "
                                    "turntable as the turntable): the colours are the assembly's as the inventories "
                                    "name it - one of its parts may be in another colour"))
            return _j(dict(part=part, colours=[], note="no set inventory lists this part number (a new, printed or "
                                                       "renumbered part): its colours are not known"))
    rows = []
    for code, c in s.lib.colours.by_code.items():
        if q and q not in c.name.lower():
            continue
        if made is not None and code not in made:
            continue
        rows.append(dict(code=code, name=c.name, rgb="#%02X%02X%02X" % c.rgb, used=use.get(str(code), 0),
                         **({"sets": made[code]} if made is not None else {})))
    rows.sort(key=lambda r: -(r.get("sets", 0) * 10 ** 9 + r["used"]))
    limit = int(limit) if limit and int(limit) > 0 else (len(rows) if part else 20)
    return _j(dict(**({"parts": part_list} if part and part_list else {}), n=len(rows[:limit]), colours=rows[:limit],
                   **({"of": len(rows)} if len(rows) > limit else {})))


@mcp.tool()
def recolour(ids: list[str], color: str, model: str = "") -> str:
    """Give placed parts another colour, where they are: id, place, joints and building step stay as they were
    (remove_part and add_part give a new id at the end of the build order). `ids`: one id or several; `color`: a
    name or a code. The reply says for each kind of part whether it was ever made in that colour (`sets`: how
    many sets had it so; `never_made_in`: it cannot be bought - colours(part=...) lists the ones it came in).
    A part inside a placed submodel ("p94.p12", as list_parts(single=True) and check() name it) is recoloured
    in that submodel - in every copy of it (`in_submodel` says how many). A placed submodel's own id gives its
    colour to the parts in it that have none of their own (colour 16), no others. One undo step."""
    s = _sess()
    ids = [ids] if isinstance(ids, str) else list(ids)
    refs = [s.locate(i, model or None)[1] for i in ids]             # (all found before anything is changed)
    refs = list({id(r): r for r in refs}.values())                  # (one part of a submodel named in two copies)
    code = s._color(color)
    s._snapshot()
    for r in refs:
        r.color = code
    s._doc_cache = None
    if "cat" not in _S:
        _S["cat"] = Catalog(s.lib)
    kinds, never = {}, []
    for r in refs:
        nm = r.name.removesuffix(".dat")
        if nm in kinds or r.name in s.models:
            continue
        try:
            made = _S["cat"].colours_of(nm)
        except KeyError:
            made = None
        kinds[nm] = made.get(code, 0) if made else None
        if made and code not in made:
            never.append((nm, made))
    cname = s.lib.colours.by_code[code].name if code in s.lib.colours.by_code else str(code)
    out = dict(recoloured=ids, color=cname, code=code, rev=s.rev,
               sets={k: v for k, v in kinds.items() if v}, **_inside(s, ids, model))
    kept_ = [i for i, r in zip(ids, [s.locate(i, model or None)[1] for i in ids]) if r.name in s.models]
    if kept_:
        # a placed submodel: only what has no colour of its own in it takes the new one
        n16 = {i: sum(1 for x in s.models[s.locate(i, model or None)[1].name].refs if x.color == 16) for i in kept_}
        out["submodels"] = {i: (f"{n} of its parts have no colour of their own and take this one" if n else
                                "every part in it has a colour of its own: nothing changes to the eye - recolour "
                                "its parts (list_parts(inside=id) names them)") for i, n in n16.items()}
    if never:
        # (rows as every other reply has them - part, colour, comes_in: a list of names here made the tool's own
        # wrapper fail on its way out, "'str' object has no attribute 'get'", after the colour had gone in - a
        # seaside town's planner, round 34)
        out["never_made_in"] = dict(
            parts=[dict(part=nm, colour=cname, comes_in=[s.lib.colours.name(c) for c, _ in
                                                         sorted(made.items(), key=lambda kv: -kv[1])[:5]])
                   for nm, made in never],
            what=f"never made in {cname}: `comes_in` its commonest colours (colours(part=...) lists them all)")
    unknown = [k for k, v in kinds.items() if v is None]
    if unknown:
        out["colours_not_known_for"] = unknown
    return _j(out)


@mcp.tool()
def fix_moved_parts(ids: list[str] | None = None, model: str = "") -> str:
    """For files made before LDraw renumbered a part with a turn (e.g. 32531 -> 32531a, turned 90 degrees):
    use the new number at the same pose. No ids: every such part whose collisions this removes (check()
    names them). One undo step."""
    return _j(_sess().fix_moved_parts(ids, model or None))


def _book(pdf: str, offset: int = 0) -> dict:
    from .booklet import booklet_steps, offset_book
    books = _S.setdefault("books", {})
    if pdf not in books:
        books[pdf] = booklet_steps(pdf)
    return offset_book(books[pdf], offset)


@mcp.tool()
def booklet_steps(pdf: str, book_offset: int = 0) -> str:
    """Read a LEGO instruction PDF (its text layer): every numbered step's page and the pieces its parts box
    lists (total and kinds). Steps with 0 pieces join subassemblies. Books that print the counts as pictures
    give pages only. A step spread over several pages (`pages`, `last_page`; listed in multi_page_steps)
    usually builds a callout subassembly first: read all its pages, build the callout on its own, then put it
    in place - in tests most wrong parts were in such steps.
    book_offset: only for a set's later book whose steps start again at 1 (most second books go on numbering):
    model step = printed step + book_offset, e.g. 24 after a 24-step book 1; pass the same to check_steps and
    compare_step, and step=<printed + offset> to add_part/attach."""
    b = _book(pdf, book_offset)
    extra = {k: b[k] for k in ("note", "multi_page_steps") if b.get(k)}
    steps = [{k: v for k, v in s.items() if not k.startswith("_")} for s in b["steps"]]
    return _j(dict(pages=b["pages"], pieces=b.get("pieces"), steps=steps, **extra))


@mcp.tool()
def check_steps(pdf: str, book_offset: int = 0) -> str:
    """The model against the book step by step: for every step, the pieces its parts box lists and the parts the
    model gives that step (step= on add_part/attach, in any submodel). Lists the steps that differ: a part
    missing, one too many, or put in another step. Use with bom(compare_to=parts.csv) for which part it is.
    book_offset: as in booklet_steps (a later book that numbers from 1 again). With a parts.csv beside the PDF it also lists
    `more_than_the_set`: parts the model uses more often than the whole set has - a part taken for a look-alike
    (counts alone pass a wrong part) - and `look_alikes`: steps whose parts-box icon clearly shows a part the
    model's step lacks while the model has a same-colour part no icon shows (2780 taken for a 32054, a bush for a
    half bush: within the set's counts, so the BOM passes them; parts_box(pdf, step) shows the icons)."""
    from pathlib import Path
    from .booklet import compare_steps
    b = _book(pdf, book_offset)
    if b.get("note"):
        return _j(dict(note=b["note"]))
    out = compare_steps(_sess(), b)
    pc = Path(pdf).parent / "parts.csv"
    if pc.exists():
        try:
            cmp_ = _sess().bom_compare(str(pc))
            over = [d for d in cmp_.get("lines_that_differ", []) if d["model"] > d["official"]]
            out["more_than_the_set"] = over[:12]
        except Exception:
            pass
        try:
            from .partsbox import swaps
            sw = swaps(_sess(), pdf, b, _out_dir() / "partsbox")
            if sw:
                out["look_alikes"] = sw[:10]
            # the wider test: any step whose parts box clearly shows a part the step lacks while the step has a
            # part the box does not show (a 32039 taken for a 6536, a part given the wrong step); steps the
            # look-alike test already names are not repeated
            from .partsbox import kinds
            named = {x["step"] for x in sw}
            kd = [x for x in kinds(_sess(), pdf, b, _out_dir() / "partsbox") if x["step"] not in named]
            if kd:
                out["kinds_differ"] = kd[:10]
        except Exception as e:                         # identification is a hint: never break check_steps
            out["look_alikes_error"] = str(e)[:200]
    return _j(out)


@mcp.tool()
def parts_box(pdf: str, step: int, book_offset: int = 0) -> str:
    """The parts box of booklet step `step`, each icon identified against the set's parts list (parts.csv beside
    the PDF): its count, the icon picture, and the three best candidates with score (outline overlap at the
    best view, less size and colour misfit), outline, size_ratio (1.0 = the book's scale) and colour_off. The
    icons are small: a clear lead (score well above the second) is reliable; close scores mean look at the
    picture."""
    from pathlib import Path
    from .booklet import step_icons
    from .partsbox import book_icons
    b = _book(pdf, book_offset)
    if not (Path(pdf).parent / "parts.csv").exists():
        return _j(dict(error="no parts.csv beside the PDF: nothing to identify the icons against"))
    if not step_icons(pdf, b, step, _out_dir() / "partsbox" / "book"):
        return _j(dict(step=step, icons=[], note="no parts box found for this step (0 pieces, or counts printed "
                                                 "as pictures)"))
    res, k = book_icons(_sess(), pdf, b, _out_dir() / "partsbox")
    icons = [dict(count=r["count"], picture=r["picture"], best=r["best"]) for r in res if r["step"] == step]
    return _j(dict(step=step, icons=icons, book_scale_pt_per_ldu=round(k, 3) if k else None))


@mcp.tool()
def compare_step(pdf: str, step: int, picture: int = -1, lat: float | None = None, lon: float | None = None,
                 model: str = "", name: str = "", book_offset: int = 0, parts: list[str] | None = None,
                 explode: dict | None = None, page: int = 0) -> str:
    """The model up to `step` against the book's picture of that step. Look at `difference` first: the book's
    picture faded, painted RED where the model draws something the book does not and BLUE where the book draws
    something the model does not (both scaled to the same box); a part placed elsewhere shows as a solid red
    patch with a solid blue one of its shape nearby, thin fringes along edges are only the views being a few
    pixels apart. Also `compare` (side by side) and `overlay` (the render's edges in red). Rendered
    from the camera whose outline overlaps the picture most (searched, or pass lat/lon); that overlap is `fit`
    (0..1). The fit is coarse: simple steps reach 0.85-0.94, but on a subassembly's steps a
    correct build and a wrong one scored alike - look at the image, do not take the number as a verdict. Book
    pictures of callouts or of parts drawn apart score low whatever the model: picture=k takes the page's k-th
    picture in the order `picture_index` counts in (this step's own pictures first, nearest its number first;
    `pictures_on_page`). A subassembly built in its own steps is drawn on its own (one
    put in place in the same step is drawn in its model); model= picks the model to draw. name: a prefix for
    the pictures (default "step<N>"), so comparing several poses does not overwrite them. parts: draw only these
    ids - a callout's sub-steps share their step's number, so compare sub-step k's picture (picture=) with
    parts=[the ids built up to it]. explode={"p63": [-100, 0, 0]}: a step drawn pulled apart along its red
    arrows - those parts are shifted that much for the comparison only (the model is not changed).
    page=N: compare against that page's pictures instead (picture=k counts largest first) - a step running over
    several pages (booklet_steps' last_page) shows the finished step on its last page; a later page that shows
    the model again also works. new_parts_outside_book (only when the fit is decent): this step's parts whose
    drawing falls mostly where the book draws nothing - look at those first; a hint, since a part hidden behind
    others or shifted along the line of sight does not show."""
    from .booklet import compare_step as _cmp
    return _j(_cmp(_sess(), pdf, _book(pdf, book_offset), step, _out_dir(), lat, lon, picture, model or None, name,
                   parts or None, explode or None, page))


@mcp.tool()
def set_step(ids: list[str], step: int, model: str = "", insert: bool = False) -> str:
    """Move parts into building step `step` (instructions and render_model(step=) follow it). A part inside a
    placed submodel ("p94.p12"): the step of that submodel's own building. insert=True: a step of their own,
    the others keeping their order - every other part at that step or later goes one step on first (a step too
    big split in two: set_step(the parts to go first, its step, insert=True); to go after the rest, its step + 1)."""
    s = _sess()
    ids = [ids] if isinstance(ids, str) else list(ids)
    # (one id that is gone - taken out a call before - made the whole call fail, and the others kept their step:
    # the ids that are there are set, the others said; round 31)
    gone_ = []
    for i_ in ids:
        try:
            s.locate(i_, model or None)
        except (KeyError, ValueError, IndexError):
            gone_.append(i_)
    if gone_ and len(gone_) == len(ids):
        return _j(dict(error=f"no part {', '.join(map(str, gone_[:8]))} in this model", not_found=gone_[:40]))
    r = s.set_step([i_ for i_ in ids if i_ not in gone_], step, model or None, insert=bool(insert))
    r.update(_inside(s, r["ids"], model))
    if gone_:
        r = dict(not_found=dict(ids=gone_[:40], what="no such part in this model (taken out?): the others were set"), **r)
    return _j(r)


@mcp.tool()
def measure(a: str, b: str = "", model: str = "") -> str:
    """Distance between two parts (ids, box centres) or two connectors ("p3:c2"): LDU, the offset, and the
    same in studs (horizontal) and plates (vertical, up positive); for two parts also the `gap` - the free space
    between their surfaces (travel(..., watch=[[a, b]]) follows it through a motion). With one part only (b empty): where it reaches,
    its world box (min, max, size, centre) - e.g. how far an axle sticks out."""
    try:
        if not b:
            return _j(_sess().extent(a, model or None))
        out = _sess().measure(a.replace(":c", ":"), b.replace(":c", ":"), model or None)
        if ":" not in a and ":" not in b:
            g = _sess().gap(a, b, model or None)
            if g is not None:
                out["gap"] = dict(ldu=g, studs=round(g / 20, 2), what="free space between their surfaces at the nearest point")
        return _j(out)
    except (KeyError, IndexError) as e:
        return _j(dict(error=str(e)))


@mcp.tool()
def describe_model(model: str = "", like: str = "") -> str:
    """Overview of a model: size (LDU, studs, bricks), parts by kind, submodels and where each is used,
    number of steps. Start here after open_model.
    like="modular" | "architecture" | "landmark" | "ideas": for a display model - a building, a street, a
    scene - `style` sets it against the official sets of that family (the 14 modular buildings; the 27
    Architecture sets; 5 large landmark buildings; 14 Ideas models) in fourteen measures taken from the parts
    alone - and like="city" | "technic" | "speed_champions" | "star_wars" | "train" | "botanicals" against a
    theme's official models the same way (37 City sets, 102 Technic sets since 2005, 6 Speed Champions cars, 37
    Star Wars sets, 46 trains, 3 Botanicals sets; theme(name) has what all of a theme's sets are made of, and
    skills/lego-* how it builds): how many different shapes and lots per 100 parts, how many colours carry weight, the shares of
    tiles, plates, bricks, slopes, round parts, windows, parts that turn the studs, parts lying on their
    side, small parts, and how densely the footprint is built. `outside_what_any_of_them_does` lists the
    measures beyond every one of those sets, each with what the sets do there (and part numbers to start
    from); `toward_an_end_of_their_range` those within, but outside the middle half;
    `their_parts_little_used_here` the parts at least half of those sets use (1 x 2 plates, 1 x 1 round plates,
    headlight bricks, cheese slopes, corner plates ...) that this model uses a quarter as much of or less, per
    1,000 parts, the commonest first, with how much of each lies on its side in theirs. A second of work: ask
    while the model grows, not only at the end. It counts parts - it does not look. `every_measure`: all
    fourteen, here and the middle half of theirs (the commonest colour by name). A street or a square that
    places two buildings or more (submodels of 150 parts or more): `each_placed` sets each against the family
    alone - how many measures within, which not.
    like="car": the body of a Technic car against 12 official ones (8880, 8448, 42039, 42056, 42077, 42083,
    42093, 42096, 42111, 42115, 42123, 42125), in ten measures with the wheel as the unit: how much of the
    length is as high as the roof, how high the lower and the higher end stand and the roof (in wheel
    diameters), the share of parts at an angle to the grid, the share of panels and the number of ways they
    face, how much of the side view and of the plan is filled, the studs of air over the tyres (once
    something is over them). `top_line`: the height of the top along the middle of the car at 16 places
    from one end to the other, with the lines of four of theirs beside it - a bonnet as high as the roof, a
    tail that does not fall, show here before any render does. Where room(keep=True) has noted the chassis:
    `top_line.floor` - the line of the chassis' top when it was noted - and `above_the_floor_studs`, how
    far the top stands above it now, place by place; `wheels`: for each tyre the air over it
    (`studs_over_it`, up to `lowest_over_it`), how far it comes up over its noted travel
    (`comes_up_studs`: lock and bump together) and `more_than_it_needs` - the air beyond that and a stud."""
    s = _sess()
    out = s.describe(model or None)
    if like:
        from . import style
        out["style"] = style.profile(s, like, s._model_name(model) if model else None)
    return _j(out)


import re as _re_mod
_re_ids = _re_mod.compile(r"p\d+(\.p\d+)*")


@mcp.tool()
def list_parts(model: str = "", box: list | None = None, near: str | list | None = None, within: float = 40.0,
               part: str | list | None = None, color: str = "", inside: str = "", single: bool = False,
               joins: bool = False, limit: int = 0, offset: int = 0, whole: bool = False) -> str:
    """Parts of a model: id, part, colour, position, step; and the model revision (see changes). `part` is the
    part number as part_info, bom and add_part have it ("3001", no ".dat"); a placed submodel keeps its name
    ("cabin.ldr"). Every one is listed - limit=<n> lists n (`more` says how many are not, `next_offset` where
    they begin: offset=<that> lists on from there - with the filters below too).
    What is where - with any of the filters below the reply lists SINGLE parts (those inside placed submodels
    too, by their dotted ids "p94.p12"), each with what it is (`what`), its colour and the box it takes up as it
    lies in the model (`low`, `high`: LDU, y is down), in one call for the whole model - do not loop
    inspect_part over a model to find the parts of a region:
    box=[[x0, y0, z0], [x1, y1, z1]]: the parts whose box reaches into that box - `reaches_out` on a row: only
    a part of it is in the box (`wholly_in_the_box`: how many lie in it altogether); whole=True lists those
    alone - a part whose studs alone stand over the box's top is in it (a box drawn to a course's top face
    takes the course). Before removing "what is in this box", ask with whole=True - a figure only partly in it
    (an arm reaching out) has the rest of its parts named, `figures_cut_by_the_box`.
    near=<id> or [x, y, z], within=<LDU>: the parts whose box comes that close to the part (a placed submodel:
    to any of its parts) or the point, nearest first (`away`: 0 = touching or overlapping boxes).
    part="3024" (or a list), color="Red", inside=<id of a placed submodel>: only those (an id given as
    `part` - "p519.p133.p161" - is taken as that part: `taken_as_ids`; a submodel's name - "tram.ldr" - as
    the parts of every place it is put, `placed_as` naming those places' ids). Each row also has `at`, the
    part's own origin in the model (LDraw's: for a brick, plate or tile the middle of its TOP face, under the
    studs - not its underside), `levels`: [bottom, top] in plates as place_on_grid counts them (a brick put at
    level 4 is [4, 7.5]: its studs' tops half a plate over its face), and `step`, the step of the model it
    comes in. Without a filter the rows are the model's own parts and the submodels it places, by their ids,
    each with its `low`, `high` and `levels` too (a placed submodel's: of all its parts).
    single=True: every single part, no other filter. joins=True: what each is joined to and how, on its row as
    `joined` ({"p7": {"pin": 2}}). limit: rows listed (`more`: how many are not; `they_take_up`: the box of all
    found).
    How a part lies, on its row: nothing as drawn in its file; `turn` (degrees about the upright, as a turntable
    turns it) and `upside_down`; `rot` (its 3 x 3 rotation, row by row) when it lies at any other angle."""
    s = _sess()
    # (every row unless a limit is given: with the first 400 or 200 by default, three designers in one round
    # looped over them as the whole model - steps given, parts removed, sections looked for - and the rest
    # went untouched without a word)
    limit = int(limit) if limit and int(limit) > 0 else 10 ** 9
    if isinstance(part, str) and "," in part:
        part = [p_.strip() for p_ in part.split(",") if p_.strip()]              # ("p403,p404": two, not one)
    cells_box_ = None
    try:
        if box is not None and len(box) == 2 and all(len(c_) == 2 for c_ in box):
            # two cells, as the placing tools take them: the cells between them, every height (a cafe's builder
            # asked box=[[158, 136], [161, 139]] and heard "cannot reshape array of size 4" - round 35)
            (i0_, k0_), (i1_, k1_) = box
            i0_, i1_ = sorted((int(i0_), int(i1_)))
            k0_, k1_ = sorted((int(k0_), int(k1_)))
            cells_box_ = [[i0_, k0_], [i1_, k1_]]
            box = [[i0_ * 20.0, -1e6, k0_ * 20.0], [(i1_ + 1) * 20.0, 1e6, (k1_ + 1) * 20.0]]
    except (TypeError, ValueError):
        pass
    if box is not None or near is not None or part or color or inside or single or joins:
        try:
            got_ = s.parts_in(box=box, near=near, within=within, part=part, color=color or None,
                              inside=inside or None, joins=joins, model=model or None, limit=int(limit),
                              offset=int(offset), whole=bool(whole))
        except KeyError as e:
            return _j(dict(error=_msg(e)))
        # an old number asked for: the rows say the part's number now (a station's designer picked the rows of
        # part "4073" out of a list_parts(part="4073") and found none - they said 6141; round 31)
        ren_ = {}
        for p_ in ([part] if isinstance(part, str) else list(part or [])):
            p_ = str(p_)
            if _re_ids.fullmatch(p_) or p_.lower().endswith((".ldr", ".mpd")):
                continue
            try:
                n_ = s._part_name(p_)
            except Exception:
                continue
            n_ = n_[:-4] if n_.lower().endswith(".dat") else n_
            if n_.lower() != p_.lower().removesuffix(".dat"):
                ren_[p_] = n_
        if ren_ and isinstance(got_, dict):
            got_ = dict(renumbered=dict(parts=ren_, what="asked for by an old number: the rows say the part's "
                                                         "number now"), **got_)
        if cells_box_ is not None and isinstance(got_, dict):
            got_ = dict(box_in_cells=dict(cells=cells_box_, what="two cells: the parts over the cells between them, "
                                                               "at every height (a box in LDU: [[x0, y0, z0], "
                                                               "[x1, y1, z1]])"), **got_)
        # the id of a placed submodel asked for: where it is placed comes first - the rows are the parts in it,
        # and a harbour's designer took the first of them for the lamp's own place, eight lamps 168 LDU up in
        # the air (round 33)
        asked_ = [str(p_) for p_ in ([part] if isinstance(part, str) else list(part or [])) if _re_ids.fullmatch(str(p_))]
        if asked_ and isinstance(got_, dict) and "error" not in got_:
            pl_ = _placed_rows(s, model, asked_)
            if pl_:
                n_asked_ = len([part] if isinstance(part, str) else list(part or []))
                if (len(pl_) == len(asked_) == n_asked_ and limit == 10 ** 9 and not single and box is None and
                        near is None and not color and not inside and not joins and
                        len(got_.get("parts") or []) > 400):
                    # (blocks of a scene asked for by their ids: their places, not every part in them - a seaside
                    # town's merge asked for its six blocks and was sent their 17,500 parts, 668 KB; round 34)
                    n_in_ = len(got_["parts"])
                    got_ = {k_: v_ for k_, v_ in got_.items() if k_ != "parts"}
                    got_["parts_inside"] = dict(n=n_in_, how="list_parts(inside=<id>) lists them, single parts by "
                                                             "their dotted ids (limit= and offset= a page at a time)")
                got_ = dict(placed_submodel=dict(rows=pl_, what="as placed: `at` is where the origin of its own "
                                                                "model stands here (its own place - add_part(..., "
                                                                "at=) puts another there); the rows under `parts` "
                                                                "are the parts in it"), **got_)
        return _j(got_)
    mdl = s.model(model or None)
    num = lambda n: n[:-4] if n.lower().endswith(".dat") else n
    off, many = max(0, int(offset)), int(limit)
    # (each row with its box too, as the filtered rows have it - a placed submodel's the box of all its parts:
    # a farm's designer took the rows for the filtered ones and found no `low` on them)
    box_of = {}
    try:
        _, owners_, lo_, hi_ = s._boxes(s._model_name(model) if model else s.main)
        for k_, o_ in enumerate(owners_):
            if np.isfinite(lo_[k_]).all():
                t_ = o_.split(".")[0]
                if t_ in box_of:
                    box_of[t_] = (np.minimum(box_of[t_][0], lo_[k_]), np.maximum(box_of[t_][1], hi_[k_]))
                else:
                    box_of[t_] = (lo_[k_], hi_[k_])
    except Exception:
        box_of = {}

    def boxed(r):
        if r.id not in box_of:
            return {}
        lo1, hi1 = box_of[r.id]
        return dict(low=[round(float(v), 1) for v in lo1], high=[round(float(v), 1) for v in hi1],
                    levels=[round(-float(hi1[1]) / 8.0, 2) + 0.0, round(-float(lo1[1]) / 8.0, 2) + 0.0])
    # (what is not listed comes before the rows: after four hundred of them it was not read, and a designer
    # took the four hundred for the whole car)
    on_ = s.stuck(model or None)          # (a sticker: the part it is stuck on)
    deep_ = {}
    if any(r.name in s.models for r in mdl.refs):
        # (each placed submodel is one row: a harbour's designer looked for a door two submodels down in
        # these rows, and put its dotted id together by hand from two more calls - round 33)
        try:
            n_in_ = len(s._instances_of(s._model_name(model) if model else s.main)[0]) - \
                sum(1 for r in mdl.refs if r.name not in s.models)
        except Exception:
            n_in_ = None
        if n_in_:
            deep_ = dict(in_placed_submodels=dict(parts=n_in_, what="the parts inside the placed submodels, at any "
                                                                    "depth, are no rows here (each placed submodel is "
                                                                    "one): single=True lists every part by its dotted "
                                                                    "id (p94.p12), as part=, color=, box= and near= do"))
    # (the box of the whole model, as a filtered list says it of what it found: a campus block's builder read
    # list_parts()['they_take_up'] and its script fell over - round 35)
    whole_ = {}
    if box_of:
        lo_a = np.min([v_[0] for v_ in box_of.values()], axis=0)
        hi_a = np.max([v_[1] for v_ in box_of.values()], axis=0)
        whole_ = dict(they_take_up=dict(low=[round(float(v), 1) for v in lo_a],
                                        high=[round(float(v), 1) for v in hi_a],
                                        levels=[round(-float(hi_a[1]) / 8.0, 2) + 0.0,
                                                round(-float(lo_a[1]) / 8.0, 2) + 0.0]))
    return _j(dict(rev=s.rev, n=len(mdl.refs), **deep_,
                   **({"offset": off} if off else {}),
                   **({"more": len(mdl.refs) - off - many, "next_offset": off + many}
                      if len(mdl.refs) > off + many else {}),
                   **whole_,
                   parts=[dict(id=r.id, part=num(r.name), color=s.lib.colours.name(r.color),
                               at=r.m[:3, 3].round(1), step=r.step, **boxed(r), **_turn_of(r.m),
                               **({"on": on_[r.id]} if r.id in on_ else {}))
                          for r in mdl.refs[off:off + many]]))


def _placed_rows(s, model, ids) -> list:
    """Rows for ids of placed submodels (at any depth, "p1664.p936"): as placed in the model shown - where its
    origin stands, how it is turned, the box of all its parts."""
    mname = s._model_name(model) if model else s.main
    try:
        _, owners_, lo_, hi_ = s._boxes(mname)
    except Exception:
        owners_, lo_, hi_ = [], None, None
    rows = []
    for x in ids:
        try:
            _, r_, F_ = s.locate(x, model or None)
        except Exception:
            continue
        if s._model_name(r_.name) not in s.models:
            continue
        M_ = np.asarray(F_, float) @ np.asarray(r_.m, float)
        row = dict(id=x, part=r_.name, color=s.lib.colours.name(r_.color), at=M_[:3, 3].round(1), step=r_.step)
        ks = [k for k, o in enumerate(owners_) if o.startswith(x + ".") and np.isfinite(lo_[k]).all()]
        if ks:
            lo, hi = lo_[ks].min(0), hi_[ks].max(0)
            row.update(low=[round(float(v), 1) for v in lo], high=[round(float(v), 1) for v in hi],
                       levels=[round(-float(hi[1]) / 8.0, 2) + 0.0, round(-float(lo[1]) / 8.0, 2) + 0.0])
        row.update(_turn_of(M_))
        rows.append(row)
    return rows


def _turn_of(m) -> dict:
    from .session import turn_of
    try:
        return turn_of(m)
    except Exception:
        return {}


@mcp.tool()
def inspect_part(id: str, model: str = "") -> str:
    """One placed part in full: part, colour, step, world position and 3x3 rotation, each connector with what
    it joins ("p93:c1 (pin hole, pin)") or "free", and its verdict. id may be "p94.p87" (a part in a placed
    submodel). `box`: the space it takes up as it lies in the model - its lowest and highest corner in LDU
    (y is down: the smaller y is the top), its size, and the same in the grid's cells and levels (a placed
    submodel: the box of all its parts)."""
    try:
        s = _sess()
        out = s.inspect(id, model or None)
        try:
            mname = s._model_name(model) if model else s.main
            _, owners, lo_, hi_ = s._boxes(mname)               # (kept for the state of the model)
            ks = [k for k, o in enumerate(owners) if (o == id or o.startswith(id + ".")) and np.isfinite(lo_[k]).all()]
            if ks:
                lo, hi = lo_[ks].min(0), hi_[ks].max(0)
                out["box"] = dict(low=[round(float(v), 1) for v in lo], high=[round(float(v), 1) for v in hi],
                                  size_ldu=[round(float(v), 1) for v in hi - lo],
                                  cells=dict(i=[int(np.floor(lo[0] / 20 + 1e-6)), int(np.ceil(hi[0] / 20 - 1e-6)) - 1],
                                             k=[int(np.floor(lo[2] / 20 + 1e-6)), int(np.ceil(hi[2] / 20 - 1e-6)) - 1]),
                                  levels=[round(float(-hi[1] / 8), 2), round(float(-lo[1] / 8), 2)])
        except Exception:
            pass
        return _j(out)
    except KeyError as e:
        return _j(dict(error=str(e)))


@mcp.tool()
def changes(since: int, model: str = "") -> str:
    """What changed since model revision `since` (e.g. edits the person made in the studio): added, removed,
    moved and recoloured parts. Every mutating tool and list_parts report the current revision."""
    return _j(_sess().changes(since, model or None))


@mcp.tool()
def check(model: str = "") -> str:
    """Collisions (with depth, LDU), connected pieces and parts joined to nothing. model: a submodel's name
    (default: the main model). Each collision names the connector of each part nearest the contact (`near`),
    e.g. which hole a pin was meant for. `loose`: the pieces but the largest; `floats_over`: a piece that stands
    a little over another and joins nothing under it - which, over what, the gap (a tower built a plate too high
    over its base is the piece that floats, though the base is the one in `loose`).
    `misaligned` / `approximate_joints`: two connectors that belong together and are drawn a little apart (up
    to 2.3 LDU sideways - `off`); further off than about 1 LDU the joint does not hold (`holds`: false) and the
    two count as separate pieces here: snap_part puts it right. (mechanism() and drive() read such a joint as
    it was meant - an official file's gear a step of the grid off its axle still turns with it.)
    A model opened from a file: what the file had already is told apart from what is new - `compared_with`
    (the file as opened, or open_model's made_from), counts under `new` and `already_there`, each old row
    marked "already_there" and listed after the new ones (the same two parts standing to each other as a
    faulty pair of the file does, wherever they now are). `drawn_twice`: the same part in the same place more
    than once (a build script run again on a saved stage) - whether the file had it already or not."""
    s = _sess()
    out = s.check(model or None)
    for c in out.get("collisions", [])[:20]:
        near = {}
        for side in ("a", "b"):
            try:
                rows = s.connectors(c[side], model or None)
            except Exception:
                continue
            p = np.asarray(c.get("at", [0, 0, 0]), float)
            best = min(rows, key=lambda r: float(np.linalg.norm(np.asarray(r["at"], float) - p)), default=None)
            if best is not None and np.linalg.norm(np.asarray(best["at"], float) - p) < 25:
                lab = best["i"] if isinstance(best["i"], str) else f"{c[side]}:c{best['i']}"
                near[c[side]] = f"{lab} ({best['what']})"
        if near:
            c["near"] = near
    twice = _drawn_twice(s, model or None)
    if twice:
        out["drawn_twice"] = twice
    return _j(out)


def _drawn_twice(s, model=None) -> list:
    """The same part twice in one place: a build script run a second time on a saved stage. The two collide,
    and in a model opened from the file that has them the collision is one "the file had already" - a body's
    designer filtered those out and kept sixteen axles twice. Told apart from every other collision."""
    seen = {}
    for r in s.model(model).refs:
        m_ = np.asarray(r.m, float)
        key = (str(r.name).lower(), tuple(np.round(m_[:3, 3] * 2).astype(int).tolist()),
               tuple(np.round(m_[:3, :3] * 100).astype(int).ravel().tolist()))
        seen.setdefault(key, []).append(r.id)
    return [dict(part=k[0].removesuffix(".dat"), ids=v, at=[x / 2 for x in k[1]],
                 how="the same part in the same place: remove_part() all but one")
            for k, v in seen.items() if len(v) > 1]


@mcp.tool()
def render_model(lat: float = 30.0, lon: float = 45.0, zoom: float = 1.0, highlight: list[str] | None = None,
                 step: int = 0, model: str = "", width: int = 800, height: int = 600, others: str = "dim",
                 frame: list[str] | None = None, name: str = "", views: list | None = None,
                 hide: list[str] | None = None) -> str:
    """Draw the model to a PNG; the reply is {"picture": <path>}. lat/lon: camera angles in degrees: lon 0 puts the camera on the
    model's -Z side (LDraw's front), lon 90 on its +X side, lon -90 on -X; lat > 0 looks down from above, lat < 0
    up from below (e.g. -30 for a booklet view of the underside). LEGO booklets look from above (about lat
    30-40); the longitude depends on how the model's first part was laid down - find it once and keep it.
    highlight: ids drawn solid; the rest washed out (others="dim"), see-through ("fade"), as is ("normal") or
    left out ("hide": only the highlighted ids are drawn).
    step: the model up to that step, its new parts highlighted. frame: ids to fit the picture to (or a box,
    [[x0, y0, z0], [x1, y1, z1]] in LDU: the parts wholly in it - or, none being, those that come into it;
    `framed` says how many) - zoom then
    goes on from that fit (zoom=1: the framed parts fill the picture; 1.9 is a crop of their middle; a part with
    what stands round it: zoom below 1 - 0.3 takes in some four times its width - a site planner's zoom=2.2 on
    one part drew a single stud filling the picture); what
    stands in front of them is drawn whole, and named (`in_front`: each with the share of the framed parts'
    outline it covers) - hide= those for a clear look at them.
    hide: ids, or names of submodels, left out of the picture - hide=["floor2", "roof"] draws the ground floor's
    rooms with the storeys above taken off (every placement of those submodels, and all in them). A submodel of
    the file not placed in the model yet hides nothing (`hide_not_placed` names it): one script draws every stage.
    name: a file name (in the output folder) or a path into a folder that exists.
    views=[[lat, lon], ...] (up to 6): several views in ONE picture, side by side and labelled - front, back,
    a side and from above in a single look instead of four (each panel `width` x `height`, default 560 x 420
    then, with a 20-pixel label strip over it; two or more panels go 2 a row - 3 a row for five or six - a thin
    line between them: two of width=450 make a picture 900 wide, `size` in the reply). A panel can leave out parts of its own and come nearer: [lat, lon, {"hide": ["roof", "p12"], "zoom":
    1.5}] - the town from the street beside the ground floor with its storeys off, in one picture; its hide= is
    as hide= above, added to it. name: file name (default render_<n>.png) in the output folder."""
    s = _sess()
    if others not in ("dim", "fade", "normal", "hide"):
        return _j(dict(error=f'others="{others}" is not one of "dim", "fade", "normal", "hide"'))
    box_n = None
    if isinstance(frame, (list, tuple)) and len(frame) == 2 and all(
            isinstance(c_, (list, tuple)) and len(c_) == 3 and all(isinstance(v_, (int, float)) for v_ in c_)
            for c_ in frame):
        # a box in LDU: the parts that come into it (a town square's designer wrote a helper for close-ups that
        # turned a box into ids with list_parts(box=) - round 33)
        try:
            # (those wholly in it first: a baseplate that only reaches into the box would frame the whole base)
            box_ = [list(map(float, c_)) for c_ in frame]
            got_ = s.parts_in(box=box_, model=model or None, limit=20000, whole=True)
            if not got_.get("parts"):
                got_ = s.parts_in(box=box_, model=model or None, limit=20000)
                lo_b, hi_b = np.minimum(*map(np.array, box_)), np.maximum(*map(np.array, box_))
                # (not what spans right across it - the baseplate under it)
                keep_ = [r_ for r_ in got_.get("parts", []) if "low" in r_ and not any(
                    r_["low"][a_] <= lo_b[a_] + 0.5 and r_["high"][a_] >= hi_b[a_] - 0.5 for a_ in (0, 2))]
                if keep_:
                    got_ = dict(got_, parts=keep_)
        except (KeyError, ValueError) as e:
            return _j(dict(error=f"frame (a box): {_msg(e)}"))
        frame = [r_["id"] for r_ in got_.get("parts", [])]
        if not frame:
            return _j(dict(error="frame: no part comes into that box ([[x0, y0, z0], [x1, y1, z1]] in LDU, y down)"))
        box_n = len(frame)
    for arg_, v_ in (("frame", frame), ("highlight", highlight), ("hide", hide)):
        bad_ = [x for x in (v_ or []) if not isinstance(x, str)]
        if bad_:
            # (a minifig's reply put in whole: "unhashable type: 'dict'" was all a designer got)
            return _j(dict(error=f"{arg_}: part ids or submodel names (strings) - got a {type(bad_[0]).__name__}"
                                 + (": a figure's ids are the values of minifig()'s `ids`" if isinstance(bad_[0], dict)
                                    else "")))
    if others == "hide" and not highlight:
        return _j(dict(error='others="hide" draws only the highlighted parts: pass highlight=[ids]'))
    fn = (name if name.endswith(".png") else name + ".png") if name else f"render_{len(os.listdir(_out_dir()))}.png"
    # a bare name goes into the output folder; a path with a folder in it is taken as given
    p = Path(fn).expanduser() if (os.sep in fn and Path(fn).expanduser().parent.is_dir()) else _out_dir() / Path(fn).name
    kw = dict(model=model or None, highlight=highlight, zoom=zoom, step=step or None,
              others="normal" if others == "hide" else others, frame=frame,
              only=list(highlight) if others == "hide" else None, ambient=0.6, glass=True, hide=hide or None)
    note_ = {} if box_n is None else {"framed": box_n}
    if hide:
        try:
            from .session import not_placed_in
            mn_ = s._model_name(model) if model else s.main
            np_ = not_placed_in(s, mn_, hide)
        except Exception:
            np_ = []
        if np_:
            note_ = dict(hide_not_placed=dict(names=np_, what=f"submodels of the file placed nowhere in {mn_} "
                                                            f"(yet): nothing of them to leave out"))
    if views:
        from PIL import Image, ImageDraw
        # (a panel of its own: one hide= for every panel made a city centre's merger draw its pictures one by one -
        # round 33's #6)
        try:
            vs, own_ = [], []
            for v in views[:6]:
                o_ = v if isinstance(v, dict) else (v[2] if len(v) > 2 and isinstance(v[2], dict) else {})
                la, lo_ = (float(v["lat"]), float(v["lon"])) if isinstance(v, dict) else (float(v[0]), float(v[1]))
                h_ = o_.get("hide") or []
                h_ = [h_] if isinstance(h_, str) else list(h_)
                if any(not isinstance(x, str) for x in h_) or set(o_) - {"hide", "zoom", "lat", "lon"}:
                    raise ValueError
                vs.append((la, lo_))
                own_.append((h_, float(o_.get("zoom", zoom))))
        except Exception:
            return _j(dict(error='views: a list of [lat, lon] pairs; a panel with parts of its own left out or nearer: '
                                 '[lat, lon, {"hide": [ids or submodel names], "zoom": 1.5}]'))
        size = (560, 420) if (width, height) == (800, 600) else (width, height)
        imgs = []
        for k, (la, lo_) in enumerate(vs):
            tmp = p.with_name(p.stem + f"__{k}.png")
            h_, z_ = own_[k]
            render(s, tmp, lat=la, lon=lo_, size=size, **dict(kw, zoom=z_, hide=(list(hide or []) + h_) or None))
            imgs.append(Image.open(tmp).convert("RGB"))
            tmp.unlink()
        cols = 1 if len(imgs) == 1 else 2 if len(imgs) <= 4 else 3
        rows = (len(imgs) + cols - 1) // cols
        w, h = size[0], size[1] + 20
        # (panels edge to edge, a line between them: the picture is cols x width wide, as asked - two panels of
        # width=450 made a picture 906 wide with a 6-pixel gap, and two designers resized it; round 37)
        sheet_ = Image.new("RGB", (cols * w, rows * h), "white")
        dr = ImageDraw.Draw(sheet_)
        for k, (im, (la, lo_)) in enumerate(zip(imgs, vs)):
            x, y = (k % cols) * w, (k // cols) * h
            sheet_.paste(im, (x, y + 20))
        for c_ in range(1, cols):
            dr.line([(c_ * w - 1, 0), (c_ * w - 1, rows * h)], fill=(190, 190, 190), width=2)
        for r_ in range(1, rows):
            dr.line([(0, r_ * h - 1), (cols * w, r_ * h - 1)], fill=(190, 190, 190), width=2)
        for k, (im, (la, lo_)) in enumerate(zip(imgs, vs)):
            x, y = (k % cols) * w, (k // cols) * h
            h_, z_ = own_[k]
            dr.text((x + 6, y + 4), f"lat {la:g}, lon {lo_:g}" + (f", zoom {z_:g}" if z_ != zoom else "")
                    + (f", without {', '.join(h_[:4])}" + (" ..." if len(h_) > 4 else "") if h_ else ""), fill=(0, 0, 0))
        sheet_.save(p)
        out_v = [list(v) + ([dict(({"hide": own_[k][0]} if own_[k][0] else {}),
                                  **({"zoom": own_[k][1]} if own_[k][1] != zoom else {}))]
                            if own_[k][0] or own_[k][1] != zoom else []) for k, v in enumerate(vs)]
        return _j(dict(picture=str(p), views=out_v, size=list(sheet_.size), **note_))
    out = dict(picture=render(s, p, lat=lat, lon=lon, size=(width, height), **kw), **note_)
    if frame:
        # what stands between the camera and the framed parts: drawn whole now, in front of them (a close-up of
        # one building of a town square had its neighbours cut through near the camera; round 32)
        try:
            from .session import in_front_of
            rows_ = in_front_of(s, frame, model or None, lat, lon, hide)
        except Exception:
            rows_ = []
        if rows_:
            out["in_front"] = rows_
            out["in_front_says"] = (f"{len(rows_)} placed part(s) or submodel(s) stand between the camera and the "
                                    f"framed parts, covering some of them in the picture: hide="
                                    f"{json.dumps([r_['id'] for r_ in rows_][:6])} draws it without them")
    return _j(out)


@mcp.tool()
def physics(drive: str = "", model: str = "") -> str:
    """Will it stand on a table (centre of mass over the parts touching the ground, tip margin, floating
    pieces) and where it is weak: stud joints whose overhanging load would pull them apart (an estimate:
    clutch calibrated so StableLego's stairs of 2x4 bricks hold at 19 steps and break at 20). Its `mechanism`
    is what mechanism() returns; with drive=<part id> also every body's turning speed per turn of that part,
    and `over_the_motion`: that part driven to both ends of its travel - does the model stand all the way, how
    near it comes to tipping and where (a crane with its boom right up, a jib swung out).
    The reply: {"stability": {"stands": true/false, "tip_margin_ldu" (how far the centre of mass is inside the
    footprint), "mass_g", "center_of_mass", "on_ground": [ids], "ground_parts", "pieces", "floating": [...],
    "tipping": [...], "weak_joints": [...]}, "mechanism": {...}} - the standing verdict is under "stability",
    not at the top. review() gives the same in one line as facts.stands.
    A model drawn a hair off the table - a car on its springs with two tyres a plate's fraction off the floor -
    is judged as it rests set down (it rocks less than a degree onto its feet): `stability.set_down` says so,
    with the verdict as drawn.
    A model on wheels also gets `stability.wheels`: tyre by tyre which are `on_the_floor` and how far
    `off_the_floor` each other one is as the model lies, and their `sizes` when they are not all one size - a
    car that "does not stand" because one tyre is bigger than the other three is told so here."""
    s = _sess()
    out = s.physics(model or None, drive or None)
    if out.get("stability", {}).get("stands") is False:
        # judged as it lies: where it would come to rest is another call's to say
        out["stability"]["hint"] = ("this is the model as it lies (posed: as posed). settle() sets it down and lets it "
                                    "tip to where it rests - on three paws, on its side - and says what it rests on")
    if drive:
        try:
            t = s.travel(drive, model=model or None)
            out["over_the_motion"] = {k: t[k] for k in ("range", "stands", "tips_over", "ends") if k in t} or \
                dict(note=t.get("error") or t.get("locked") or "nothing to say")
        except Exception as e:
            out["over_the_motion"] = dict(error=(s._now_in_pieces(drive) or _msg(e))[:400])
    return _j(out)


@mcp.tool()
def sturdiness(model: str = "", top: int = 8) -> str:
    """Will it hold together - a model of any size (a figure, a house, a city of 375,000 parts). Every place where
    something is held to the rest by studs alone is weighed: each course of a wall or a tower with all that stands
    on it, an overhang, a thing hanging below, a thing fixed on its side, each piece on the table - under its own
    weight, pushed at its top, and tilted. Run it before you call a model finished, and say what it says when you
    report on the model: its grade and its weakest places, not "it should be sturdy".
    The reply: `grade` - "sturdy" (every seam holds 3 times its weight, takes a 2 N poke at its top and a 15 degree
    tilt), "holds" (it stands and takes a light touch), "fragile" (a structure opens at a light touch or a small
    bump, or something barely carries its own weight), "falls apart" (something comes apart under its own weight);
    `summary` (with the worst place that sets the grade, and why); `grade_set_by` (those places, up to 3, each with
    `why`); `least_safety` (the fewest times its own weight any seam holds), `least_push_n` (the newtons at its
    top that open the easiest seam - 1 N is the weight of 100 g, a light touch 0.5 N), `least_tilt_deg`; `places`
    (how many of each kind); `falls_apart`, `weakest`, `easiest_to_push`, `first_to_tilt`: the places, worst first,
    each with `what` (stands on a seam / hangs below a seam / piece on the table), `how` it gives (overhangs, hangs
    on its studs, turns on its one stud, leans off its side, tips over on its studs - its weight over them, a push
    tips it - tips over on the table) and the `fix` for that, `size` (structure: 100 g and
    more; detail: a chimney, a tree, a lamp), parts, mass_g, the `studs` that hold it, safety, push_n, tilt_deg,
    seam_height_cm, `at`, `box`, `held` (its parts on the seam), `on` (what they stand on) and `unit` (the submodel
    it is in); `units` and `units_by_grade` (each building, block or vehicle the model places, its grade and its
    worst); `pieces` (on the table, and joined to nothing); `fixes` (what to do about each kind of weakness);
    `seams` when a piece tipping over on the table, or what slides, sets the grade (how its seams alone grade).
    `slides`: what moves though no seam opens, with a `summary` line - `shafts`: a part or an assembly held to the
    rest along one line only (an axle in round holes, a long smooth pin) that nothing stops within a stud: its
    `way_out`, its weight along it, `tilt_deg` (how far the model is tilted before its weight slides it out: 0 -
    as it stands; over 90 - only turned over) and a `verdict`; `resting`: a piece joined to nothing on another
    piece (not on the table), shifted each way - `stopped_within_ldu` each way, and the `push_n` at its foot and
    the `tilt_deg` that slide it away (flat on what it rests on: friction 0.4, 21.8 degrees) or, on wheels that
    turn, roll it away (the friction in its axles alone: a few degrees). What comes out as it stands is a place
    that falls apart; what a bump or a light touch moves is graded as the rest - but not what is marked
    loose_on_purpose (a parked car, a train on its rails: said, `loose_on_purpose`, not graded).
    A stud holds 2.68 N (calibrated on StableLego's stairs of 2x4 bricks: 19 steps hold, 20 do not), each by its
    distance from the edge the part turns about; pins, axles, clips and hinges are taken as holding (what slides
    along them is `slides`); a part that only rests on another bears on it and holds nothing. An estimate to find
    the weak places by, not a guarantee. A scene of 375,000 parts takes about as long as its check() and a few
    seconds more."""
    from . import sturdy as _sturdy
    s = _sess()
    try:
        return _j(_sturdy.sturdiness(s, model or None, top=max(1, min(int(top), 40))))
    except Exception as e:
        return _j(dict(error=_msg(e)[:400]))


@mcp.tool()
def keep_pose(name: str, model: str = "") -> str:
    """Remember how the model stands now under a name - "standing", "sitting", "canopy_open" - so that a model
    that is meant to be posed is delivered with its poses, not with one of them. Kept in the saved file (as
    comment lines other programs skip) with the parts' ids. Keep the pose it is built in first, then pose it
    (drive(..., apply=True), turn_joint, settle(apply=True)) and keep each pose; show_pose(name) puts the model
    back into any of them, and make_instructions() adds a page for each. A name used again is replaced."""
    try:
        return _j(_sess().keep_pose(name, model or None))
    except (KeyError, ValueError) as e:
        return _j(dict(error=str(e)))


@mcp.tool()
def show_pose(name: str = "", model: str = "") -> str:
    """Put the model into a pose kept with keep_pose(name) (one undo() takes it back; parts added since stay
    where they are) - or, without a name, list the poses the model has and for each how many parts stand
    elsewhere now. With two poses or more kept, only the parts the poses move are put back: a part that
    stands alike in every pose and was changed since by hand (a leaf turned) stays as it is now
    (`left_as_they_are_now`). Then render it, check it, ask physics() or take_out() of it."""
    try:
        return _j(_sess().show_pose(name or None, model or None))
    except (KeyError, ValueError) as e:
        return _j(dict(error=str(e)))


@mcp.tool()
def take_out(part: str, model: str = "", without: list[str] | None = None) -> str:
    """Can this part (or placed submodel: a whole figure) be taken out of the model as it stands, with
    everything else in place - and which way? A part of a minifig's body (its torso, its hips ...) asks it of the
    whole figure: its body and what it wears and holds, not the seat it sits on (`figure`: its parts). What comes out goes in the same way, so this is also "can it be
    put in last". For what a model is meant to let you do: take the battery out from behind its hatch, lift
    the pilot out of the cockpit, pull a cargo crate off the truck.
    `comes_out`: true with `way` (the straight push that frees it: along one of its joints' axes, up, down or
    to a side) - or true with `with_turned_aside`: barred as the model stands, but free with the named part
    swung or slid out of the way (tried: a hatch opened as far as it goes, a canopy lifted); pose it with
    drive(that part, by=..., apply=True) and ask again for the way. `comes_out`: false names what is
    `in_the_way` and what each way `tried` ran into or was held by. without=[ids]: these taken to be out
    already (the floors above it, the roof) - the model is not changed. lift_off() asks it of a building's
    floors top first."""
    try:
        return _j(_sess().take_out(part, model or None, without=without))
    except KeyError as e:
        return _j(dict(error=str(e)))


@mcp.tool()
def loose_on_purpose(ids: list[str] | None = None, why: str = "", clear: bool = False, model: str = "") -> str:
    """Mark parts or placed submodels that are meant to lie loose - a tram standing on its rails, a car parked
    on the street, a boat on its cradle, a figure's accessory - so that check() and review() do not count them
    as loose pieces: they are listed apart, under `loose_on_purpose`, with why= (kept in the file when it is
    saved). A loose piece is taken as meant only when every part of it is marked; an id of a placed submodel
    marks it as the one piece it is built as - a part loose inside it (a plate in a parked fire engine's cab,
    joined to nothing) is still told: mark that part's own id ("p5.p4") if it too is meant. A marked part that
    is joined to the rest is simply part of it. clear=True takes the marks
    off those ids (off all of them with ids left out); ids left out and clear=False: the marks there are."""
    s = _sess()
    mname = s._model_name(model) if model else s.main
    mdl = s.models.get(mname)
    if mdl is None:
        return _j(dict(error=f"no model {model!r}"))
    s._poses(mdl)
    marks = mdl.loose_ok
    if ids:
        _, owners = s._instances_of(mname)
        have = {o for o in owners if o} | {o.split(".")[0] for o in owners if o}
        missing = [i for i in ids if not any(o == i or o.startswith(i + ".") for o in have)]
        if missing and not clear:
            return _j(dict(error=f"no parts {missing} in {mname}"))
        s._snapshot()
        for i in ids:
            if clear:
                marks.pop(i, None)
            else:
                marks[i] = " ".join(str(why).split())
    elif clear:
        s._snapshot()
        marks.clear()
    c = s.check(model or None)
    return _j(dict(marked=[dict(id=k, why=v) for k, v in marks.items()], pieces=c["pieces"],
                   loose_on_purpose=c.get("loose_on_purpose", []), loose=c.get("loose", [])[:8], rev=s.rev))


@mcp.tool()
def lift_off(sections: list[str | list[str]], model: str = "") -> str:
    """A modular building's floors and roof come off one by one to show what is inside: check it. sections:
    top first - the roof, then each floor down (ids of placed submodels or parts, or the names of submodels
    placed once). A section given as a list is lifted as one: a train's coupled vehicles, [["loco", "coach1",
    "coach2"]] (each alone is held by its couplings). For each: does it come off straight up once the ones above are off (`comes_off_up`, else
    what is `in_the_way` - what stops it straight up, `going_up_runs_into` the same with after how far and
    which of its parts meets which part of it: `its_part`, `meets` - or the only way it comes out), does it
    hold together by itself
    (`pieces_by_itself`: 1), and what holds it to what is under it (`held_below_by`: studs is right for a
    floor; pins across the joint lock it on). `all_lift_off` sums it up. Build each floor as a submodel from
    the start - new_submodel("floor2.ldr"), build with model="floor2.ldr" in the building's own cells and
    levels, add_part("floor2.ldr", at=[0, 0, 0]) - so that each is one thing to lift. The model is not
    changed."""
    if isinstance(sections, str):
        # ("p673" was read one letter at a time: a section called "p", one called "6" ...)
        sections = [x.strip() for x in sections.split(",") if x.strip()]
    try:
        return _j(_sess().lift_off(sections, model or None))
    except KeyError as e:
        return _j(dict(error=str(e)))


@mcp.tool()
def drive_out(vehicle: str | list[str], toward: str | list[float] = "", studs: float = 0, model: str = "",
              apply: bool = False, path: list | None = None) -> str:
    """Can a vehicle in a scene drive out - a fire engine out of its bay, a car off the forecourt, a tram along
    its platform? vehicle: the id of the placed submodel it is (or the name of a submodel placed once), or the
    id of one of its parts when it is built of loose parts (the piece that part is in goes); one parked in a
    block brought into a scene by its dotted id there ("p5970.p5932": the block stays where it is; a vehicle of
    loose parts in a block, by the dotted id of one of them). A figure held to
    it and to nothing else (the driver on its seat) goes along. toward: "-z", "+x" ... or [x, 0, z]; left out,
    along its length toward the nearer edge of the model. It is pushed along the ground half a stud at a time
    - by default until all of it is past the edge of the model, or `studs` far - and at each pose this asks:
    what does it run into (`runs_into`: the part, what of the vehicle meets it, where; the drive stops there:
    open the doors and ask again), is it yet clear of everything standing over or beside it
    (`out_after_studs`), and does each wheel still have something under it (`wheels`: front/rear, left/right
    by the way it drives, what it stands on, `nothing_under_it_after_studs`, a `steps_down` off a kerb).
    `says` puts it together: "its front wheels have nothing under them after 15 studs, 3 studs before it is
    out" is a forecourt too short for the truck. Where it runs into something, `way_there` says how wide the
    way in line with it is there, at its height, against how wide it is, and where the nearest way wide enough
    lies ("the way in line with it is 4 studs wide at its height (between p8807.p55 and p8807.p58) - it is 4.8
    studs wide; the nearest way wide enough is 6 studs, 9 studs toward +x of its middle"). A vehicle joined to
    the ground (`joined_to`: on its studs) does not drive. It goes as one
    rigid piece, level: nothing steers. path=[["-z", 19], ["+x", 30]] drives it leg by leg instead of toward=
    and studs=: at each corner it turns in place about its middle, 15 degrees at a time, to drive along the next
    leg with the end that led on the first leg leading on (as it drives: no leg is driven backwards) - a real one
    needs more room to turn (`path`: how far each leg went, `turns`, `ends_facing`: the way it faces at the end;
    a part met while turning has `turning_degrees`). apply=True leaves
    it where it got to (as far as it goes clear, or `studs`; along a path, turned as it got there): one undo()
    takes it back. Otherwise nothing is changed. All of a scene's vehicles and doors at once: doorways()."""
    from . import driveout
    if isinstance(vehicle, str) and "," in vehicle:
        vehicle = [x.strip() for x in vehicle.split(",") if x.strip()]
    try:
        return _j(driveout.drive_out(_sess(), vehicle, toward=toward or None, studs=studs or None,
                                     model=model or None, apply=apply, path=path or None))
    except KeyError as e:
        return _j(dict(error=_msg(e)))


@mcp.tool()
def doorways(block: str = "", reach: float = 6, vehicles: bool = True, model: str = "", limit: int = 80) -> str:
    """Where the buildings meet the street: every door (a door frame standing upright - 60596 and the rest) and
    gate in the scene, each block's too, with what stands in front of it, and every vehicle with its way out.
    Ask it of a scene once the blocks are in (and of a block alone, block=<its id>).
    For a door: its `opening` (how wide in studs, how high), measured from its frame's own shape; `shut` (the
    door leaf in it) or `open`; `filled_by` (something else in the opening: a wall built in); `upstairs_bricks`
    (more than 3 bricks over its block's foot); `faces` - which side is outside: the side with no ceiling over it
    and no walls round it (alike on both sides: "between rooms", or "open on both sides" - both measured; but
    where both look inside and on one the sky opens a few studs out before a wall comes, that one is outside -
    a door under a canopy or a porch, `under_cover` saying how far out the cover goes). Its
    `ways` out, `reach` studs (default 6): `in_front` - each part standing in the door's width, how many studs
    out and how far off its middle ("Brick 1 x 1 (and 4 more over the same ground), 2 studs out, 0.5 studs toward
    -x") - the `narrowest` free stretch across the way at a figure's height (`between` the parts either side),
    `a_figure_steps_out` (3 studs free across for its first 2 studs: a figure needs 3 studs, and 104 LDU feet to
    hair), `steps` in the ground from the sill (more than a plate up or down), `nothing_under_it_after_studs` (a
    door onto a drop). A door upstairs or between rooms shows what is in front only where it stops a figure.
    Door frames glazed as windows are counted apart (`glazed_as_windows`); figures standing about are not in the
    way: they move.
    Vehicles (vehicles=True): what stands on three wheels or more (train wheels: ride()) - with a trailer whose
    box touches it - driven out along its length both ways, as drive_out() does, as far as its length and 30
    studs more; the way it goes further is kept: `runs_into`, and `way_there`, how wide the way in line with it is
    where it met something against how wide the vehicle is ("4 studs wide at its height (between p8807.p55 and
    p8807.p58) - it is 4.8 studs wide"), and where the nearest way wide enough is. What another vehicle alone
    stands in the way of is driven again as if that one had gone first: clear then, `gets_out_after` names it
    (a queue at a stop; counted apart from those not getting out); else `behind` names it and `runs_into` is
    what stops it with it gone. `says` puts it together.
    Nothing is changed."""
    from . import ways
    try:
        return _j(ways.doorways(_sess(), model=model or None, reach=reach, block=block, vehicles=vehicles,
                                limit=limit))
    except KeyError as e:
        return _j(dict(error=_msg(e)))


@mcp.tool()
def ride(train: str | list[str], studs: float | None = None, toward: str | list[float] = "",
         switches: dict | None = None, seat: bool = True, model: str = "", apply: bool = False,
         gap: float = 0.0) -> str:
    """Run a train - or a roller coaster car - along the track laid in the scene, and see what it meets.
    train: the vehicles, front first: each the id of the placed submodel it is (or the name of a submodel
    placed once), or the id of a part of one built of loose parts. Its wheels are found by name (Train
    Wheel, Wheelset - 2878c01 -, Train Motor, the coaster's 24869 and 26021c01); a vehicle is carried by the
    middles of its first and last bogies (axles within 4 studs of each other), or of its first and last
    axles. The track is read from its pieces - 9V (74746, 74747, the points 75541c01 / 75542c01, the
    crossing 32087), the RC plastic track (53400, 53401), roller coaster track (25059, 26022, 80562, 25061,
    the ramps): which end joins which, the way through each (a point's branch is an S of two curves), the
    rails' height along it.
    First each vehicle is put on the rails (seat=True): turned to the line, the middles of its carrying axles
    over the middle of the track, let down until its wheels rest on the rails' tops - a coaster car at the
    height the official set 10261 has its cars. `vehicles[].on_the_rails` says how far that moved it (a
    train placed by hand is often a few LDU off). Then the train goes `studs` along the track (left out:
    once round a loop, else to where the track ends), half a stud at a time, each vehicle a rigid body with
    its carrying points on the middle line, coupled at the distances they stand at. toward: "+x", "-z" ...
    picks the way (else the first vehicle leads). switches={point id: "straight" | "branching"}: how a point
    met facing is set (else as its part is: -f1 straight, -f2 branching). At each pose it asks:
    - `runs_into`: what a vehicle runs into (its wheels may touch the rails); the run stops there.
    - `vehicles_touch`: two vehicles of the train that touch - the ends of two coaches on a curve.
    - `closest_beside` / `closest_over`: how near it comes to what stands beside the line (a platform edge,
      a signal) and over it (a canopy, a bridge), with where (by the parts' boxes).
    - `axles`: each axle's middle, how far it is pulled off the middle of the track and the room its flanges
      have that way: an axle held rigidly in a long wheelbase is pulled toward one rail on a curve, and past
      its room (`rides_up_on_the_rail`) it would climb the rail. A bogie that turns under a vehicle placed
      as a submodel (on a turntable, a bogie plate's pin: held to the vehicle by an upright turning joint
      alone) is turned along the line under its middle (`on_a_bogie_that_turns`; `vehicles[].carried_by`
      "two bogies that turn") - its axles stay on the middle of a curve as LEGO's do.
    `line.points` lists the points it passes and the way it goes through each; `rails` gives the rail
    measures (9V: rail tops 16 LDU over the track's origin, heads 47.4 to 53.6 either side of the middle; a
    2878c01's axle rests 37 over the track's origin, the part's origin 71). studs=0 only puts it on the rails. apply=True leaves
    it where it got to (as far as it goes clear): one undo() takes it back. Otherwise nothing is changed.
    gap=<LDU>: the ends of two pieces in line with each other up to that far apart are taken as joined - a
    turntable's deck and the tracks round it (`line.gaps_crossed` names them; `line.ends_that_do_not_meet`
    the ends that are near and not joined)."""
    from . import ride as _ride
    if isinstance(train, str) and "," in train:
        train = [x.strip() for x in train.split(",") if x.strip()]
    if isinstance(switches, str):
        try:
            switches = json.loads(switches)
        except ValueError:
            return _j(dict(error="switches: {point id: 'straight' or 'branching'}"))
    try:
        return _j(_ride.ride(_sess(), train, studs=studs, toward=toward or None, switches=switches or None,
                             seat=seat, model=model or None, apply=apply, gap=gap))
    except KeyError as e:
        return _j(dict(error=_msg(e)))


@mcp.tool()
def square_up(model: str = "", dry_run: bool = False) -> str:
    """Put a model back on the grid it was drawn on. A model that was turned a fraction of a degree as a whole
    - settle(apply=True) on a car that rocks a hair onto its wheels, then saved - has every part off the grid
    by that much: connectors still meet, but nothing placed by coordinates lines up with it (open_model()
    says `off_its_grid` of such a file). This finds the small turn most of the parts share, takes it out of
    the whole model, and the fraction of a unit they are then all off by too (one undo() takes it back).
    Returns `turned_deg`, the axis `about`, `moved_ldu`, how many `parts_that_shared_the_turn`, and
    `on_its_grid`. A model that stands on its grid is left as it is. dry_run=True only measures."""
    try:
        return _j(_sess().square_up(model or None, apply=not dry_run))
    except KeyError as e:
        return _j(dict(error=str(e)))


@mcp.tool()
def settle(apply: bool = False, model: str = "", toward: list[float] | None = None) -> str:
    """Set the model down as it is posed and let go: where does it come to rest? While its centre of mass is
    not over what touches the floor it tips - about the edge or corner of its footprint nearest the centre of
    mass - until something else touches down, and again, until it rests. For a posed figure: fold a dog's hind
    legs and settle() sits it on its haunches; a crane with its jib out too far is shown lying on it.
    (physics() only judges the model as it lies - `stands` false means it would tip, settle() says to where.)
    toward=[x, y, z]: lean it that way first - over the rim of its footprint on that side, until something
    touches down - and let go from there. A pose that stands may have another it can be put in: a dog with
    its hind legs folded balances on its front paws; leaned back (toward its tail) it sits.
    Returns `tips` (each: degrees, the axis and the point on the floor it tipped about), `turned_deg` in all,
    what it `rests_on`, and whether it then `stands` with what `tip_margin_ldu`. The model is one rigid piece
    here (what swings freely is not let swing: let_hang() does that), tipped slowly - no rolling on.
    apply=True turns the whole model to where it rests (one undo() takes it back): render it, check it. For a
    model that only rocks a fraction of a degree (a car on its springs) leave it: turned so it stands that
    much off the grid it was drawn on (`off_its_grid`), and physics() judges it as it rests anyway."""
    try:
        return _j(_sess().settle(model or None, apply, toward))
    except KeyError as e:
        return _j(dict(error=str(e)))


@mcp.tool()
def travel(part: str, about: str = "", slide: bool = False, hold: list[str] | None = None, ground: str = "",
           model: str = "", picture: bool = False, lat: float = 30.0, lon: float = 45.0, turns: float = 0.0,
           watch: list | None = None, axis: list[float] | None = None, name: str = "", budget: float = 90.0) -> str:
    """How far a mechanism goes, both ways, in one call: the body `part` is on is turned (slide=True: slid)
    from where it stands until something stops it, one way and then the other - a bridge's deck from flat to
    upright, a steering's lock to lock, a claw from shut to open.
    `range`: [lowest, highest] position of the driver (degrees or LDU, 0 = as the model stands; null = no
    stop that way), `sweep` their difference. `ends`: for each way what ends the travel - `by` the two parts
    that meet, a joint's `limit`, a joint that `came_apart` - or `free` when nothing does. A small piece that
    no joint ties to anything (30 parts at most) ends nothing: the end lists it (`through_loose_parts`: the
    part, what met it, from about where) - join it or remove it, and read the end again; an end against a
    larger loose assembly says so (`a_piece_joined_to_nothing`), and so does one against a part that hangs on
    a flexible axle alone (`a_piece_on_a_flexible_axle`: held by it, a stop like any other). `bodies`: every
    body that goes along, with how far it has turned or slid at each end (`at_the_ends`: [at the low end, at
    the high end]), its gear ratio, and for one that comes back - a wing, a piston - the extremes it reaches
    on the way (`goes_between`). A driver on a slow shaft is taken up to 60 turns round (until the
    slowest gear has been once round; `turns=` asks for more or fewer).
    watch=[[a, b], ...]: the free space between two parts (or two lists of parts) as it goes - `gap_at_low_end`,
    `gap_now`, `gap_at_high_end`, and where it is `least` and `most` (LDU and studs, surface to surface): how
    wide two claws open and whether they meet, the headroom under a raised deck, how far a door clears its
    frame. Two connectors instead of two parts (["p31:c7", "p34:c7"]: the end holes of two jaws) are followed
    as the distance between those two points - the opening at the tips, where the surfaces nearest each other
    are back at the pivots. picture=True draws four poses from one end to the other, the moving parts solid and the rest washed
    out (lat/lon as render_model). The model itself is not changed: drive(part, by, apply=True) poses it.
    A part on a ball joint: axis=[x, y, z] is the axis through the ball it is turned about ([0, 1, 0]: to the
    side, the default; a level axis: nodding, tilting) - the ends are where the ball's neck meets the socket
    or the part runs into something; about the ball's own stem it goes on round.
    A part held by a worm from the gear's side answers `locked` here too - drive the worm's shaft.
    budget: the seconds each way may take (90; a model of thousands of parts may need more). An end not
    reached in them is no end: `range` has null on that side, `range_means` says that it was not found, and
    the end's `not_found` how far it was followed (`followed_to`) - nothing had stopped it up to there."""
    try:
        pic = _out_dir() / (f"{name.rsplit('.', 1)[0]}.png" if name else
                            f"travel_{part.replace('.', '_')}_{len(os.listdir(_out_dir()))}.png") if picture else None
        return _j(_sess().travel(part, about=about or None, slide=slide, hold=hold, ground=ground or None,
                                 model=model or None, picture=pic, lat=lat, lon=lon, turns=turns or None,
                                 watch=watch, axis=axis, budget=budget))
    except KeyError as e:
        return _j(dict(error=str(e)))


@mcp.tool()
def assembly_check(model: str = "", budget: float = 60.0) -> str:
    """Can it be put together? A model can be one piece, without collisions, standing - and impossible to
    build: an axle that would have to pass through a wall already there, a brick under a roof it cannot get
    under, a pin put in after both the beams it joins. The model is taken in the order it was built - step by
    step when steps are set, else the order the parts were added (a placed submodel goes in as one unit) - and
    every part asked: can it be pushed straight into place past what is already there? Along its own joints'
    axes or from above, below or a side; a part slides out of studs, pins and axles along their axis only;
    once clear of its seat it may turn off another way; clips, hinges and balls snap on any way.
    A pin's collar goes through no hole: a pin with a collar between its ends goes into one of the parts it
    joins, and the other is put on over it - never after both (a 3-long pin counts whichever way round lets
    it in: the file may have it drawn the other way).
    `in_that_order`: the order as given works. Within a step the parts may go in in any order - or as one
    piece put together first, which is then named under `put_in_as_one`.
    `out_of_order`: parts that cannot go in where they stand, each with what is `in_the_way` and `goes_in_if`:
    the part it has to be put in before - by the order that was found, so the hints agree with each other.
    plan_steps() makes the steps so.
    `goes_in_with_something_turned_aside`: parts barred as the model stands by something that can move - a
    pilot under a canopy, a battery behind a hatch - which go in with that swung or slid out of the way. This
    is tried, not assumed: the blocker is driven as far as it goes and the part pushed in with it there;
    `turn_aside` names it and by how much. Such a part is not out of order (say "open it first" in the
    instructions). A part barred by something that moves but is in the way however it is turned (a gear, a
    turntable) stays out of order, with `or_turn_aside` naming what moves.
    `can_be_put_together`: an order exists, `an_order_that_works` is it. A list within that list is a piece
    that goes in whole - a sub-assembly: its parts in the order they go together on the table.
    `put_in_as_one`: those pieces. Each has `how`: "built apart" (the parts go together one by one on the
    table, then the piece is pushed in - two bricks pinned to each other that go down on a plate, a frame of
    beams that goes onto its pins) or "fitted together" (no straight push parts them even on the table: a
    hinge's halves, a wheel snapped on its stand - see that this is what they are), and `goes_in`: the way
    the piece is pushed. `pieces_put_in_apart`: those of them whose parts the steps as given put in apart (a
    seated figure's leg a step after its hips), with the steps they are spread over: give each one step.
    `cannot_go_in`: parts that go in in no order - each with what is `in_the_way`, the ways `tried` and what
    each runs into or which joint holds it across (`inside`: shut in within a piece that itself goes in
    whole). `built_in_place`: placed submodels that cannot be pushed in whole but go in part by part, in
    their own order. `not_looked_at`: the search ran out of its time - not a finding.
    `built_in_the_air`: by the steps as given, groups of parts put in place before anything of the piece
    being built holds them - two steps or more ahead (an actuator drawn where it will hang, three steps ahead
    of the shaft it hangs on), or one step ahead, among other things, with nothing under them to lie on (window
    frames before the plate above them, a bush before its axle) - each with the step it first stands alone in,
    the step that ties it in and by what (`rests_on`: what it lies on meanwhile, if anything); plan_steps()
    moves them there. (What lies as low as anything built so far stands on the table and is not counted: a
    base's plates, the two sides of a chassis.) `a_step_ahead_of_what_holds_them`: how many are one step early
    in a way a builder can live with - lying on something, or a step of their own (a piece built on the side
    and brought in by the next step). Official models hardly ever have either: in 2,357 steps of 65 official
    models, 22 groups are in the air by this rule and 8 a step ahead in the ways a builder can live with.
    What it cannot tell: parts that go in by a turn or a tilt, flexible parts - a finding is a place to look
    at, not a proof.
    budget: seconds it may take (60). A scene of thousands of parts in a few big steps can take longer: a
    town square's 2,887 units came back "stopped at its time budget after 0 of 2887 units" (`note`) - more
    seconds, or plan_steps() to cut it into steps first."""
    try:
        return _j(_sess().assembly_check(model or None, budget=max(1.0, float(budget or 60.0))))
    except KeyError as e:
        return _j(dict(error=str(e)))


@mcp.tool()
def mirrored(a: list[str], b: list[str], model: str = "", across: list[str] | None = None) -> str:
    """Are two parts - or two groups of parts: a = ["p25"], b = ["p26"], or each a whole jaw - mirror images of
    each other? The mirror is taken half way between them, square to the line from one to the other - or,
    with across=[x, y], between two fixed parts that do mirror each other (the two pivots of two jaws): then
    the answer is the deviation from the design's own mirror, the whole of a half-tooth turn.
    `mirrored`: true or false; `off_by_deg`: the turn that would lay b on a's reflection, `about` its axis;
    `furthest_ldu`: how far b's worst corner is from where the reflection puts it. Use it on anything meant to
    be symmetric - two jaws, two wings, two doors - after mesh_teeth(), which puts gears where real ones sit:
    two arms geared across one worm come out half a tooth (7 degrees with 24 teeth) out of mirror. It goes by
    each part's box: a part turned half round about one of its own box's axes looks the same to it (a tie rod
    32005 turned over on one side, its cups opening the other way, was "0.0" - and lost 3-4 degrees of lock
    there): compare such parts' `connectors(id, detail=True)` axes."""
    try:
        return _j(_sess().mirrored(a, b, model or None, across))
    except KeyError as e:
        return _j(dict(error=str(e)))


def _submodels_in_one_step(s, model, max_parts, dry_run):
    """The submodels the model places (and those they place) with all their parts in one step and more than
    max_parts of them: each cut into steps (two designers in a row had a boat of 54 parts drawn on one page, and
    no word of it from plan_steps). [{model, parts, steps}]."""
    top = s._model_name(model) if model else s.main
    seen, todo = {top}, [top]
    while todo:
        for ref in s.models[todo.pop()].refs:
            if ref.name in s.models and ref.name not in seen:
                seen.add(ref.name)
                todo.append(ref.name)
    out = []
    for sub in sorted(seen - {top}):
        refs = s.models[sub].refs
        if len(refs) > max_parts and len({x.step for x in refs}) <= 1:
            q = s.plan_steps(sub, max_parts, not dry_run, True)
            out.append(dict(model=sub, parts=len(refs), steps=q.get("steps") if isinstance(q, dict) else None))
    return out


def _big_steps_in_submodels(s, model, most: int = 12) -> list:
    """The submodels the model places (and those they place) with a step of more than `most` parts - each keeps its
    own steps when the model that places it is planned (a skyscraper's designer cut the main model's steps anew,
    keep_steps=False, and still had each floor's facade in steps of a hundred parts). [{model, parts, step}]."""
    top = s._model_name(model) if model else s.main
    seen, todo = {top}, [top]
    while todo:
        for ref in s.models[todo.pop()].refs:
            if ref.name in s.models and ref.name not in seen:
                seen.add(ref.name)
                todo.append(ref.name)
    out = []
    for sub in sorted(seen - {top}):
        if any("LDCAD GENERATED" in h_ for h_ in (s.models[sub].header or [])):
            # (a bent hose, a string of flags' string: the one part it stands for, its sections no steps - a
            # gym's builder was told to plan bunting_1.ldr "of 67 parts", round 35)
            continue
        n_ = {}
        for x in s.models[sub].refs:
            n_[x.step] = n_.get(x.step, 0) + 1
        if n_:
            st_, big = max(n_.items(), key=lambda kv: (kv[1], -kv[0]))
            if big > most:
                out.append(dict(model=sub, parts=big, step=st_))
    return out


def _bring_forward_all(s, model, max_parts: int | None = None) -> dict:
    """assembly.bring_forward_hidden on the model planned and every submodel it places: {brought_forward: rows
    (with `model` where it is a submodel), still_hidden: rows}."""
    from . import assembly, modelmemo
    top = s._model_name(model) if model else s.main
    seen, todo = [top], [top]
    while todo:
        for ref in s.models[todo.pop()].refs:
            if ref.name in s.models and ref.name not in seen and s.models[ref.name].refs:
                seen.append(ref.name)
                todo.append(ref.name)
    rows, still = [], []
    for mn in seen:
        try:
            # (a submodel unchanged since this was last worked out for it: what it found then, done again)
            q = modelmemo.run(s, mn, "bring_forward_hidden", (max_parts,),
                              lambda mn=mn: assembly.bring_forward_hidden(s, mn, max_parts=max_parts), changes=True)
        except Exception:
            continue
        tag = {} if mn == top else dict(model=mn)
        rows += [dict(**tag, **x) for x in q.get("brought_forward", [])]
        still += [dict(**tag, part=u, step=st_) for u, st_ in (q.get("still_hidden") or {}).items()]
    if any("model" in x for x in rows + still):
        # a submodel's part by its id in the model planned too (`here`): a city centre's merger asked list_parts()
        # for the bare ids of the hidden parts and got nothing - in the main model they are p6344.p3645.p4057
        try:
            _, owners_ = s._parts(top)
            head_model: dict = {}
            where_: dict = {}
            for o in owners_:
                head, _, tail = str(o).rpartition(".")
                if not head:
                    continue
                if head not in head_model:
                    try:
                        head_model[head] = s._model_name(s.locate(head, top)[1].name)
                    except Exception:
                        head_model[head] = None
                if head_model[head]:
                    where_.setdefault((head_model[head], tail), []).append(o)
            for x in rows + still:
                if "model" in x:
                    got_ = where_.get((s._model_name(x["model"]), x["part"]))
                    if got_:
                        x["here"] = got_[0] if len(got_) == 1 else got_[:4]
        except Exception:
            pass
    return dict(brought_forward=rows, still_hidden=still)


@mcp.tool()
def plan_steps(max_parts: int = 6, model: str = "", dry_run: bool = False, keep_steps: bool = True,
               bring_forward_hidden: bool = True) -> str:
    """Give the model building steps it can really be put together in - then make_instructions() draws them.
    An order in which every part can be pushed into place is found (the order you built in, mended where a
    part would be shut out by what came before it) and the steps follow it: a model that already has steps
    keeps them, with only the parts that have to come earlier moved to the step they need (`moved_earlier`,
    each with the part it `has_to_go_in_before`: with that one in place it could no longer be pushed in);
    a model without steps is cut into steps of at most `max_parts` parts, a placed submodel a step of its own -
    and a submodel it places with all its parts in one step is cut into steps too (`submodels_cut_into_steps`).
    Steps that can be built as they stand are left alone (`changed`: 0; it counts every part given another
    step, those brought forward below too) - but for parts drawn in place two
    steps or more before anything holds them: those go to the step that ties them in (`moved_later`), and
    steps left empty are closed up; `steps` lists the steps as they are after that. A module of more than 24
    parts built over three steps or more of its own before it is joined to the rest keeps its steps
    (`built_on_the_side`: its first parts, `ids` all of them, its steps, the step that joins it -
    make_submodel(ids=) gives it pages of its own). Within a step the parts
    stand in the file in the order found (`file_order` when only that changed: a model of one step is read
    by assembly_check() in the file's order). A piece that has to go in whole (two
    bricks pinned to each other on a plate, a frame onto its pins) gets a step of its own: `put_in_as_one`,
    and in `order` a list of its parts in the order they go together. Where keeping the old steps would fold
    many into one, the steps are cut along the order found instead (`steps_cut_anew`). A tread or chain
    (tread()) gets a step of its own right after the last of its wheels (`laid_on_after_their_wheels`).
    Parts that go in in no order at all are put last and named (`cannot_go_in`): look at them. Returns
    `steps`: the list of steps, each {step, parts}; `n_steps`: how many; `order`: the order found, part by
    part (a list within it: a piece put together first). `biggest_step` when a step holds more than twelve
    parts - a page nobody can follow: when it was kept, keep_steps=False cuts the steps anew. A submodel keeps
    its own steps (keep_steps is for the model given): `submodels_with_big_steps` names those with a step of more
    than twelve parts - plan_steps(model=<it>, keep_steps=False) cuts each.
    Then the parts the booklet would draw hidden on the page that adds them - put in behind or inside what is
    built by then: small parts under a canopy, figures in a room put in after its roof, tiles under an
    overhang - each go to a step of their own right after the part they are joined to, before what hides them,
    where they are seen there and every step can still be built so (`brought_forward`: part, what, step, `was`) -
    not before what it rests on (a part that would be left in the air goes right after the last part it was put
    onto, or stays), and at most `max_parts` to a step; in the model and in every submodel it places.
    `still_hidden`: those no step shows, a row each - part, step - and `n_still_hidden` how many (inside what
    holds them, a hand in its arm): give that page a camera of its own (make_instructions(views=)).
    bring_forward_hidden=False leaves them where the order put them. (make_instructions(dry_run=True) says in seconds which pages hide parts.)
    dry_run=True changes nothing (and does not look for hidden parts). One undo() takes it back.
    keep_steps=False cuts the steps anew, `max_parts` to a step, whatever steps the model has (a model built in
    a dozen big steps makes a poor booklet: six to eight parts a step reads well)."""
    s = _sess()
    try:
        with s.one_step():
            r = s.plan_steps(model or None, max_parts, not dry_run, keep_steps)
            if isinstance(r, dict) and "by_step" in r:
                subs = _submodels_in_one_step(s, model, max_parts, dry_run)
                if subs:
                    r["submodels_cut_into_steps" if not dry_run else "submodels_it_would_cut_into_steps"] = subs
                if bring_forward_hidden and not dry_run:
                    from .assembly import _by_step
                    bf = _bring_forward_all(s, model, max_parts)
                    if bf["brought_forward"]:
                        if str(r.get("note", "")).startswith("the steps it has can be built as they stand"):
                            r["note"] = ("the steps it has can be built as they stand; parts the booklet would draw "
                                         "hidden were brought forward (`brought_forward`)")
                        r["brought_forward"] = bf["brought_forward"][:60]
                        # (a tram stop's designer read `changed`: 0 as "the step I set is kept" - one of the parts
                        # brought forward was that part)
                        r["changed"] = int(r.get("changed") or 0) + len(bf["brought_forward"])
                        if len(bf["brought_forward"]) > 60:
                            r["more_brought_forward"] = len(bf["brought_forward"]) - 60
                        refs_ = s.model(model or None).refs
                        r["by_step"] = _by_step({x.id: x.step for x in refs_})
                        r["steps"] = len({x.step for x in refs_})
                        r["rev"] = s.rev
                    if bf["still_hidden"]:
                        # (a list, as `brought_forward` is, and its count: a treehouse's designer took the length
                        # of the dict it was - parts and what - for "2 parts still hidden", where the booklet
                        # drew dozens of pages hiding what they add)
                        r["still_hidden"] = bf["still_hidden"][:30]
                        r["n_still_hidden"] = len(bf["still_hidden"])
                        r["still_hidden_what"] = (
                            "drawn hidden on the page that adds them, from every side the booklet tries, and no "
                            "earlier step shows them: they go in inside what holds them - give the page a camera "
                            "of its own (make_instructions(views=)), or leave them")
    except KeyError as e:
        return _j(dict(error=str(e)))
    if dry_run and bring_forward_hidden and isinstance(r, dict) and "error" not in r:
        # (a campus block's builder read `still_hidden` off a dry run, found nothing there and took it for none -
        # the run itself named one; round 35)
        r["hidden_parts"] = ("not looked for in a dry run: plan_steps() itself brings them forward and names those "
                             "no step shows (`still_hidden`); make_instructions(dry_run=True) names the pages that "
                             "hide parts as the steps are now")
    if isinstance(r, dict) and "by_step" in r:
        # (`steps` was a bare count: three designers in a row walked it as a list and their scripts fell over)
        rows = r.pop("by_step")
        r = dict(n_steps=r.pop("steps"), steps=rows, **r)
        big = max((len(x.get("parts", [])) for x in rows), default=0)
        if big > 12:
            # (said for steps cut anew too: a farm's 59 hidden tiles and flowers, brought forward together into
            # one step, came back with nothing said - its designer found the page by its size much later)
            r["biggest_step"] = dict(parts=big, step=next(x["step"] for x in rows if len(x.get("parts", [])) == big),
                                     how=(f"a step of {big} parts makes a page nobody can follow: plan_steps("
                                          f"keep_steps=False, max_parts={max_parts}) cuts the steps anew along the order found"
                                          if keep_steps else
                                          f"a step of {big} parts, cut anew: a piece that goes in as one, or parts "
                                          f"that cannot be told apart in order - set_step(ids, step, insert=True) splits it by hand, "
                                          f"the later steps one on"))
        try:
            subs_ = _big_steps_in_submodels(s, model)
        except Exception:
            subs_ = []
        if subs_:
            r["submodels_with_big_steps"] = subs_[:20]
            r["submodels_how"] = (
                f"{len(subs_)} submodel{'s' if len(subs_) > 1 else ''} this model places keep{'s' if len(subs_) == 1 else ''}"
                " steps of more than twelve parts - each submodel keeps its own steps here, max_parts or not (only one "
                f"built all in one step is cut): plan_steps(model=<its name>, keep_steps=False, max_parts={max_parts}) "
                "for each; the booklet draws a submodel's steps on pages of its own")
    if isinstance(r, dict) and "n_steps" in r:
        # (what to read first, the long lists last: a pagoda's designer printed the reply's first 1500 characters -
        # most of them the 1300 ids of `order` - and never saw `biggest_step`, at its end, for steps of 90 parts)
        first = [k for k in ("n_steps", "biggest_step", "submodels_with_big_steps", "submodels_how", "n_still_hidden",
                             "still_hidden_what", "changed", "note") if k in r]
        last = [k for k in ("still_hidden", "brought_forward", "steps", "order") if k in r]
        r = {**{k: r[k] for k in first}, **{k: v for k, v in r.items() if k not in first and k not in last},
             **{k: r[k] for k in last}}
    return _j(r)


# straight beams by their number of holes (thick: a stud wide; thin: half a stud)
_BEAMS = {2: "43857", 3: "32523", 5: "32316", 7: "32524", 9: "40490", 11: "32525", 13: "41239", 15: "32278"}
_THIN = {2: "41677", 3: "6632", 4: "32449", 5: "11478", 6: "32063", 7: "32065"}


@mcp.tool()
def beam_between(a: str, b: str, part: str = "", color: str = "Light_Bluish_Grey", thin: bool = False,
                 place: bool = True, seat: int = 0, model: str = "") -> str:
    """A straight beam from one hole to another: say which two holes ("p12:c3", "p40:c0" - connectors of placed
    parts, as connectors(id) names them; pins and axles count too) and get how far apart they are, whether a
    row of holes a stud apart can join them, which beams are long enough - and the beam put there, its holes
    lined up with the two, lying on the diagonal if that is what it takes. No rotation matrix to work out.
    The two holes must look the same way (parallel axes) and lie in one plane across them. Exact fits are
    whole numbers of studs: 3 along and 4 up is 5 (100 LDU), 6 and 8 is 10, 5 and 12 is 13.
    part: the beam to use (default: the shortest thick beam that reaches; thin=True a half-stud-thick one).
    place=False only measures. seat: which of the ways it fits (it can lie on either side of the holes; the
    reply says how many there are). The pins that hold it are yours to add (attach a pin to= the same holes).
    Returns `apart_ldu`, `holes_apart`, `fits` (beams that reach), and when placed its id and verdict; where
    no beam can be laid, `error` says why (not a whole number of studs apart: `no_fit`; the two holes apart
    along their own axis: `out_of_plane_ldu`)."""
    s = _sess()
    try:
        ra, rb = s.conn_row(a, model or None), s.conn_row(b, model or None)
    except (KeyError, ValueError) as e:
        return _j(dict(error=str(e)))
    pa, pb = np.asarray(ra["at"], float), np.asarray(rb["at"], float)
    ua, ub = np.asarray(ra["axis"], float), np.asarray(rb["axis"], float)
    ua, ub = ua / np.linalg.norm(ua), ub / np.linalg.norm(ub)
    v = pb - pa
    out = dict(a=a, b=b)
    if abs(abs(float(ua @ ub)) - 1.0) > 0.01:
        out.update(error="the two holes do not look the same way: a straight beam's holes are all parallel",
                   axes=[[round(float(x), 3) for x in ua], [round(float(x), 3) for x in ub]],
                   apart_ldu=round(float(np.linalg.norm(v)), 1))
        return _j(out)
    along = float(v @ ua)
    d = float(np.linalg.norm(v - ua * along))
    k = int(round(d / 20.0))
    out.update(apart_ldu=round(d, 2), apart_studs=round(d / 20.0, 3))
    if abs(along) > 0.5:
        out["out_of_plane_ldu"] = round(along, 1)
        out["note"] = (f"the two holes are {abs(along):.1f} LDU apart along their own axis: a beam lies in one "
                       f"plane across its holes - one end would stand off by that much")
    if k < 1 or abs(d - 20.0 * k) > 0.45:
        lo_ = max(1, int(d // 20))
        out.update(fits=[], no_fit=f"{d:.1f} LDU is not a whole number of studs: holes {lo_} apart are "
                                   f"{20 * lo_ - d:+.1f} LDU off, {lo_ + 1} apart {20 * (lo_ + 1) - d:+.1f}. Move one end a "
                                   f"hole, or choose ends a whole number apart (3-4-5, 6-8-10, 5-12-13 along and up)")
        if place:
            # (asked to lay a beam and none laid: said where a failure is looked for - a designer who printed
            # `error` and `fits` saw None and [] and no word of why)
            out["error"] = "no beam laid: " + (out["note"] + "; " if out.get("note") else "") + out["no_fit"]
        return _j(out)
    out["holes_apart"] = k
    table = _THIN if thin else _BEAMS
    fits = [dict(part=p_, holes=n_) for n_, p_ in sorted(table.items()) if n_ >= k + 1]
    out["fits"] = fits[:5]
    if abs(d - 20.0 * k) > 0.05:
        out["off_by_ldu"] = round(20.0 * k - d, 2)
    if not place:
        return _j(out)
    use = part or (fits[0]["part"] if fits else "")
    if not use:
        out["error"] = f"no straight {'thin ' if thin else ''}beam has {k + 1} holes in a row: the longest has {max(table)}"
        return _j(out)
    try:
        ss = s.seats(use, to=[a, b], color=color, model=model or None, holes=True, to_all=True, limit=8)
    except (KeyError, ValueError) as e:
        out["error"] = str(e)
        return _j(out)
    if not ss:
        out["error"] = (
            f"no beam laid: {out['note']}. Take a hole of the other end that lies in the same plane, or join the two "
            f"with a pin or an axle through both" if out.get("note") else
            f"{use} cannot be laid with two of its holes on these two without running into something "
            f"(or it is too short): seats('{use}', to=['{a}', '{b}'], holes=True, to_all=True, "
            f"collisions=False) shows the poses")
        return _j(out)
    st = ss[min(max(int(seat), 0), len(ss) - 1)]
    rid = s.add(use, color, m=st.m, model=model or None)
    out.update(id=rid, part=use, at=[round(float(x), 2) for x in st.m[:3, 3]], ways=len(ss),
               verdict=s.verdict(rid, model or None, scene=True), rev=s.rev,
               next=f"it lies on the holes but nothing holds it yet: attach a pin, e.g. attach('2780', to=['{a}'])")
    _renumbered_note(s, use, out)
    return _j(out)


# a minifig, piece by piece, in the torso's own frame (LDraw's own assemblies: 973c01 for the arms and hands,
# 73200b-f1 / -f2 for the legs standing and sitting; hips 32 LDU below the torso's origin, head 24 above it)
_FIG_ARM_R = ([-15.552, 9.0, 0.0], [0.985, -0.17, 0, 0.17, 0.985, 0, 0, 0, 1])
_FIG_ARM_L = ([15.552, 9.0, 0.0], [0.985, 0.17, 0, -0.17, 0.985, 0, 0, 0, 1])
_FIG_HAND_R = ([-23.6904, 26.774, -9.8982], [0.985, -0.1202, 0.1202, 0.17, 0.6964, -0.6964, 0, 0.707, 0.707])
_FIG_HAND_L = ([23.6904, 26.774, -9.8982], [0.985, 0.1202, -0.1202, -0.17, 0.6964, -0.6964, 0, 0.707, 0.707])
_FIG_SIT = [1, 0, 0, 0, 0, 1, 0, -1, 0]


_HORSES, _SADDLES = ("4493", "10509"), ("4491",)


def _ride(s, rid: str, r_, face, model) -> dict:
    """Where a rider goes on a horse (4493, 10509) or in its saddle (4491): as in the sets, the saddle one plate
    up on the horse's two studs, the figure STANDING on the saddle's two - its legs straight, the saddle's flaps
    over them - looking the way the horse looks (6021, 6035, 6074, 6085, 10176 all have it so). A horse with no
    saddle on it gets one (`add_saddle`: its matrix). Sat on the horse's studs, legs forward, a figure ran 2 to 8
    LDU into its neck and back, and attach() found the saddle colliding (round 31: a castle's and a fair's
    riders)."""
    nm_ = r_.name.lower().removesuffix(".dat")
    mdl = s.model(model or None)
    horse, saddle = (None, r_) if nm_.startswith(_SADDLES) else (r_, None)
    lift = np.eye(4)
    lift[1, 3] = -8.0
    add = None
    if horse is not None:
        want = r_.m @ lift
        for x in mdl.refs:
            if x.name.lower().startswith(_SADDLES) and float(np.abs(x.m[:3, 3] - want[:3, 3]).max()) < 1.0:
                saddle = x
                break
        if saddle is None:
            add = want
    base = saddle.m if saddle is not None else add
    R_ = np.asarray(base[:3, :3], float)
    lean = float(np.degrees(np.arccos(np.clip(R_[1, 1], -1.0, 1.0))))
    if lean > 60.0:
        return dict(error=f"{rid}: the {'horse' if horse is not None else 'saddle'} is tipped over ({lean:.0f} "
                          f"degrees from upright) - a rider goes on one standing, rearing or on a slope")
    look = R_ @ np.array([0.0, 0.0, -1.0])
    heading = round(float(np.degrees(np.arctan2(-look[0], -look[2]))) % 360, 3)
    if face is None:
        face = heading
        how = "looking the way the horse looks (its head's way)"
    else:
        how = "looking the way face= says (a rider looks the way the horse does: face left out)"
    mid = np.asarray(base[:3, 3], float)
    note = dict(on=(saddle.id if saddle is not None else rid), at=[round(float(x), 2) for x in mid],
                face=float(face), how=how,
                rides="as in the sets: in the saddle (4491), standing on its two studs - legs straight, the "
                      "saddle's flaps over them")
    out = dict(at=[round(float(x), 3) for x in mid], face=float(face), stand=True, add_saddle=add, note=note)
    if lean > 0.05:
        # a horse rearing, or on a slope (round 31 refused it): the rider leans with the saddle - stood in it as on a
        # level horse, in the saddle's own frame (face= turns it about the saddle's up, from the horse's heading)
        a = np.radians(float(face) - heading)
        Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        out["R"] = (R_ @ Ry).round(9).tolist()
        note["leans"] = (f"the {'horse' if horse is not None else 'saddle'} leans {lean:.1f} degrees from upright "
                         f"(rearing, or on a slope): the rider leans with it, standing in the saddle as on a level one")
    return out


def _seat_on(s, rid: str, face, model) -> dict:
    """Where a sitting figure goes on part `rid`: the two studs side by side nearest its front (the side away
    from its back - from the middle of the part's box to the middle of its studs), and the way it looks.
    {"at", "face", "note"} or {"error"}. A horse or a saddle: _ride."""
    from .session import _what
    if "." in str(rid):
        # a seat in a placed submodel (a bench built once, placed eight times round a square): where it stands
        # here, by its placements - the figure goes into this model, on that one bench (it was "give it id
        # 'p97' with model='bench.ldr'", and a figure put there sits on every copy; round 33)
        import types as _types
        _, r0_, F_ = s.locate(rid, model or None)
        r_ = _types.SimpleNamespace(name=r0_.name, m=F_ @ np.asarray(r0_.m, float), id=rid,
                                    color=getattr(r0_, "color", "16"))
    else:
        r_ = s.find(rid, model or None)
    if r_.name in s.models:
        return dict(error=f"{rid} is a submodel: seat= is a part with studs on top (a chair, a bench)")
    if r_.name.lower().startswith(_HORSES + _SADDLES):
        return _ride(s, rid, r_, face, model)
    R_, t_ = r_.m[:3, :3], r_.m[:3, 3]
    studs = []
    for cn in s.an.cdb.of(r_.name, s.doc().scope) or []:
        if not cn.male or (R_ @ np.asarray(cn.axis, float))[1] >= -0.9:
            continue
        if _what(cn) == "stud":
            studs.append(R_ @ np.asarray(cn.origin, float) + t_)
        elif cn.kind == "cyl" and cn.secs and cn.secs[-1][0] == "R" and 5.5 <= cn.secs[-1][1] <= 6.5 \
                and cn.secs[-1][2] <= 6:
            # a round part's stud, which LDraw's snapping data draw as the top of the part's own round body (a
            # 1 x 1 round plate, a stool's seat: "has no stud on top")
            base = np.asarray(cn.origin, float) + np.asarray(cn.axis, float) * (cn.total - cn.secs[-1][2])
            studs.append(R_ @ base + t_)
    if not studs:
        return dict(error=f"{rid} ({r_.name.replace('.dat', '')}) has no stud on top: a sitting figure's legs go "
                          f"on two side by side, or one leg on a saddle's one")
    f_ = s.doc().scope.flat(r_.name)
    lo, hi = f_.bbox()
    boxc = R_ @ ((np.asarray(lo, float) + np.asarray(hi, float)) / 2) + t_
    cen = np.mean(studs, axis=0)
    d = np.array([cen[0] - boxc[0], cen[2] - boxc[2]])
    if len(studs) == 1:
        # a saddle's one stud - a bicycle's, a horse's: a figure sits on it by ONE leg's hole, half a stud to the
        # side (as in the sets; the figure put with the stud between its legs ran into it, joined to nothing)
        if face is None:
            ext = R_ @ (np.asarray(hi, float) - np.asarray(lo, float))
            if np.linalg.norm(d) >= 2.0:
                v = -d / np.linalg.norm(d)            # a saddle is behind the middle: it looks the other way
                face = round(float(np.degrees(np.arctan2(-v[0], -v[1]))) % 360 / 90.0) * 90.0 % 360
                how = "looking along the part, away from the end its stud is nearer (face= to turn it)"
            else:
                face = 90.0 if abs(ext[0]) >= abs(ext[2]) else 0.0
                how = "looking along the part's length (face= to turn it round)"
        else:
            how = "looking the way face= says"
        a_ = np.radians(float(face))
        side = np.array([np.cos(a_), 0.0, -np.sin(a_)])          # across the way it looks
        mid = studs[0] + 10.0 * side
        return dict(at=[round(float(x), 3) for x in mid], face=float(face),
                    note=dict(on=rid, at=[round(float(x), 2) for x in mid], face=float(face), how=how,
                              one_stud="it has one stud: the figure sits on it by one leg's hole, half a stud to "
                                       "the side, as a rider does in the sets",
                              level=round(float(-mid[1] / 8.0), 3)))
    if face is None:
        if np.linalg.norm(d) < 2.0:
            face = 0.0
            how = "the studs are in the middle of the part: it looks toward -z (face= to turn it)"
        else:
            v = d / np.linalg.norm(d)
            face = float(np.degrees(np.arctan2(-v[0], -v[1]))) % 360
            face = round(face / 90.0) * 90.0 % 360 if abs(face / 90.0 - round(face / 90.0)) < 0.03 else round(face, 1)
            how = "looking away from the part's back"
    else:
        how = "looking the way face= says"
    a_ = np.radians(float(face))
    look = np.array([-np.sin(a_), 0.0, -np.cos(a_)])        # face 0 looks toward -z, 90 toward -x
    pairs = []
    for i in range(len(studs)):
        for j in range(i + 1, len(studs)):
            dd = studs[j] - studs[i]
            if abs(dd[1]) < 0.5 and abs(np.hypot(dd[0], dd[2]) - 20.0) < 0.6 and abs(dd @ look) < 2.0:
                mid = (studs[i] + studs[j]) / 2
                pairs.append((float(mid @ look), mid))
    if not pairs:
        return dict(error=f"{rid}: no two of its studs lie side by side across the way the figure would look "
                          f"(face {face:g}): turn it with face=")
    # the studs something already stands on - a figure sat there before (a bench's second sitter took the first's
    # place): the pair nearest the front of those still free
    taken_ = None
    try:
        _, owners_, lo_, hi_ = s._boxes(s._model_name(model) if model else s.main)
        mine_ = np.array([o == rid or o.startswith(rid + ".") for o in owners_])

        def taken_at(pt):
            q = np.asarray(pt, float) + np.array([0.0, -2.0, 0.0])      # (inside the stud)
            inside = np.all((lo_ <= q + 0.3) & (q - 0.3 <= hi_), axis=1) & ~mine_
            return bool(inside.any())
        taken_ = taken_at
    except Exception:
        pass
    side_ = np.cross(look, [0.0, 1.0, 0.0])
    free_ = [p_ for p_ in pairs if taken_ is None or not (taken_(p_[1] + 10.0 * side_) or taken_(p_[1] - 10.0 * side_))]
    # (and a stud clear on either side where the seat has room: figures side by side run into each other's arms)
    roomy_ = [p_ for p_ in free_ if taken_ is None or not (taken_(p_[1] + 30.0 * side_) or taken_(p_[1] - 30.0 * side_))]
    if not free_:
        return dict(error=f"{rid}: every two studs side by side on it are taken (a figure sits there - looking "
                          f"{_looks(float(face))}): another seat, a longer one, or face= for another row")
    mid = max(roomy_ or free_, key=lambda p_: p_[0])[1]
    note_ = dict(on=rid, at=[round(float(x), 2) for x in mid], face=float(face), how=how,
                 level=round(float(-mid[1] / 8.0), 3))
    if not roomy_ and taken_ is not None and (taken_(mid + 30.0 * side_) or taken_(mid - 30.0 * side_)):
        # (a bench four studs long, its second sitter: put two studs from the first, the two figures' arms 0.9 to
        # 2 LDU into each other, nine collisions said and nothing of why - a seaside town's planner took it for
        # "both on the same spot", round 34)
        note_["shoulder_to_shoulder"] = ("no place left on it with a stud clear on either side: it sits two studs "
                                         "from what sits next to it, and a figure's arms reach a little past its "
                                         "two studs - two figures side by side two studs apart run 1 to 2 LDU into "
                                         "each other at the arms. A seat 6 studs long seats two clear (three studs "
                                         "apart), 8 seats three")
    return dict(at=[round(float(x), 3) for x in mid], face=float(face), note=note_)


def _looks(face: float) -> str:
    """The way a figure turned by `face` degrees looks, in the world's axes."""
    a = math.radians(face)
    v = np.array([-math.sin(a), 0.0, -math.cos(a)])            # 0 looks toward -z, 90 toward -x
    i = 0 if abs(v[0]) >= abs(v[2]) else 2
    if abs(v[i]) > 0.98:
        return ("+" if v[i] > 0 else "-") + "xz"[i // 2]
    return f"[{v[0]:.2f}, 0, {v[2]:.2f}]"


def _at_table(s, ids: dict, collisions: list, face: float, model) -> dict | None:
    """A seated figure's legs or torso in a part in front of it, over its seat - a table's top: how far to raise it,
    and how far it reaches back over the figure. (Round 34's seaside café stood a 14769 on a 3062b on the floor:
    its underside 3 plates over the chair's foot, half a plate into the diners' legs, and the reply said only
    "into p412, 2.0 LDU". The café tables of the modular buildings - 10243, 10246, 10261, 10270 - stand the
    underside of their top 4 plates over a 4079 chair's foot, 3 over the seat, half a plate over the legs.)"""
    legs = {ids[k] for k in ("leg_right", "leg_left") if ids.get(k)}
    torso = ids.get("torso")
    mine = {v_ for v_ in ids.values() if v_}
    if not legs or not torso:
        return None
    by_legs, by_torso = set(), set()
    for c in collisions:
        if (c["a"] in mine) == (c["b"] in mine):
            continue
        me, other = (c["a"], c["b"]) if c["a"] in mine else (c["b"], c["a"])
        if me in legs or me == ids.get("hips"):
            by_legs.add(other)
        elif me == torso:
            by_torso.add(other)
    if not by_legs and not by_torso:
        return None
    ext = {p: s.extent(p, model) for p in legs | {torso} | by_legs | by_torso}
    lv = lambda y: round(-float(y) / 8.0, 2)                    # a level: plates up (y points down)
    a_ = math.radians(float(face or 0.0))
    fx, fz = -math.sin(a_), -math.cos(a_)                       # the way it looks (0: toward -z)

    def along(p, f):
        lo, hi = ext[p]["min"], ext[p]["max"]
        return f(x * fx + z * fz for x in (lo[0], hi[0]) for z in (lo[2], hi[2]))
    legs_top = max(lv(ext[p]["min"][1]) for p in legs)
    seat = min(lv(ext[p]["max"][1]) for p in legs)
    mid = 0.5 * (along(torso, min) + along(torso, max))
    # (what comes down onto it from over its seat, in front of it: not the column a table stands on, a chair)
    over = lambda p: lv(ext[p]["max"][1]) > seat + 0.4 and along(p, max) > mid
    out = {}
    low = [p for p in sorted(by_legs) if over(p)]
    if low:
        under = min(lv(ext[p]["max"][1]) for p in low)
        n = int(math.ceil(legs_top + 0.5 - under - 1e-6))
        if n > 0:
            out["raise"] = (
                f"the underside of {s._named(low[0], model)} is at level {under:g}, {under - seat:g} plates over "
                f"what the figure sits on, and its legs reach level {legs_top:g}: raise the table {n} plate"
                f"{'s' if n != 1 else ''} - the café tables of the modular buildings (10243, 10246, 10261, 10270) "
                f"stand the underside of their top half a plate over a seated figure's legs, 3 plates over its seat "
                f"(4 over the foot of a 4079 chair)")
    near = [p for p in sorted(by_torso) if over(p)]
    if near and (abs(fx) > 0.999 or abs(fz) > 0.999):           # (boxes square to the way it looks)
        past = along(torso, max) - min(along(p, min) for p in near)
        if past > 0.0:
            n = int(math.ceil(past / 20.0 - 1e-6))
            out["too_near"] = (
                f"the top of {s._named(near[0], model)} reaches {past:.1f} LDU back past the front of the "
                f"figure's torso: set the table (or the chair) {n} stud{'s' if n != 1 else ''} further off")
    return out or None


@mcp.tool()
def minifig(cell: list[int] | None = None, level: int = 0, at: list[float] | None = None, face: float | None = None,
            torso: str = "Red", legs: str = "Blue", head: str = "Yellow", hands: str = "", hips: str = "",
            headgear: str = "3901", headgear_color: str = "Reddish_Brown", head_part: str = "3626cp01",
            torso_part: str = "973", sitting: bool = False, step: int = 0, model: str = "",
            arms: list[float] | None = None, seat: str = "", dry_run: bool = False, near: int = 1,
            stride: list[float] | None = None, clear: bool = False, child: bool = False, neck: str = "",
            neck_color: str = "") -> str:
    """Stand (or sit) a whole minifig in the model in one call: hips, two legs, torso, two arms, two hands, a
    head and something on it, each a part of its own, put together as LDraw's own minifig assemblies are.
    Where: cell=[i, k] and level - the figure's two feet take the stud cells [i, k] and its neighbour (which
    neighbour depends on `face`: `feet_on` names both; the figure's middle is where the two cells meet) on a
    surface whose top is `level` plates up, as in place_on_grid. Where it would run into something there - a
    wall or a column beside it, a container - it stands on the nearest cells clear of it within `near` studs
    (`moved_from`, `moved`; near=0: there or as it is). Hanging hands in a counter in front of it are raised
    onto it instead, as before (`arms`); only an arm that no pose clears - a wall beside it, columns either side
    - moves the figure; or
    at=[x, y, z], the point on that surface midway between the feet (two studs' `at` from connectors() are 2 LDU
    over it, the middle of their shafts: given so, the figure stands on the surface, `at_was_a_studs_point`).
    face: the way the figure looks, in degrees about the upright - 0 looks toward -z, 90 toward -x, 180 toward
    +z, 270 toward +x.
    torso / legs / head / hands / hips: colours (hands default to the head's colour, hips to the legs');
    headgear: a hair or hat part ("3901" hair, "3833" construction helmet, "3624" police hat ... parts_search(
    "minifig hair") / ("minifig hat"); "" for a bare head) in headgear_color; head_part: "3626cp01" is the
    standard grin, any other printed head by its number; torso_part likewise ("973" plain). neck: what it wears
    round its neck, between torso and head - a backpack "2524", airtanks "3838", a cape "4524", a quiver "4498" -
    in neck_color (default: the colour the part came in most): the head and its hat stand up on it as in the sets
    (attach(part, onto=[the torso]) puts one on a figure standing already, the same way).
    sitting=True bends the legs forward: the figure then sits on the surface at `level` (a seat, a chair's
    studs), its legs out in front. seat=<a part's id> (one in a placed submodel too, "p100.p97": the figure
    goes into this model, on that copy): it sits on that part - a chair (4079: its seat is one
    plate above what the chair stands on, its two studs in the row away from its back), a bench, a seat
    plate - on the two studs side by side nearest the front, looking away from the back (face= to choose); a
    bicycle's saddle, one stud: by one leg's hole, half a stud to the side, as riders sit in the sets. A horse
    (4493, 10509) or its saddle (4491): the figure rides as in the castle sets - standing in the saddle on its
    two studs, legs straight under the saddle's flaps, looking the way the horse looks; a horse with no saddle
    gets one (Black 4491b, `seat.saddle_added`), and one undo() takes both. A horse that leans - rearing, or on a
    slope, up to 60 degrees - carries its rider leaning with it (`seat.leans`). A sitting figure takes two rows of studs front to back: its thighs' holes on the front row, its hips
    over the row behind - a seat with its backrest on its second row is too shallow (the hips run 8 LDU into
    the back): the backrest goes on a third row, or the figure sits a row further forward.
    arms=[right, left]: how far each arm is raised forward from hanging, in degrees (90: straight out in
    front, 180: straight up, negative: back). An arm asked into the figure's own hat or hair (raised under a top
    hat) stops at the nearest pose clear of it (`arms.asked`, `arms.moved`); one whose hand runs into what
    stands round it (a table's tile, a container) the same, where a pose within 25 degrees of the one asked is
    clear (`arms.moved_clear`). Left out, the arms hang - unless they
    would run into something there (the sides of a cockpit two studs wide): then each is raised to the first
    pose that is clear, and `arms` in the reply says where they are.
    stride=[right, left]: how far each leg swings forward from standing, in degrees (negative: back) - a runner,
    a walker, a player kicking: a leg swung comes off its stud, and the figure stands on the other foot (keep one
    at 0). A foot that would run into the ground there swings to the nearest angle clear of it, within 25
    degrees (`stride.asked`). Afterwards turn_joint(<a leg>, about=<the hips>, angle=) swings a leg the same way,
    whichever foot stands on a stud (`off_its_stud`).
    What it holds: attach(part, onto=[ids["hand_right"]]) - a bar in the hand's clip (a case's handle, a guitar's
    or violin's neck, a torch, a tool). A thing held by a handle across it (a case, a bag, a lantern) hangs by its
    own weight, as near straight down as it is clear - a long-handled case resting against the floor, as one
    pulled along (`held`); turn_joint(<its id>, about=<the hand>, angle=) turns it in the hand, and with the arm
    (arms=[-30, 0]: held back) that poses it. A book a hand holds: 24324 with its cover 24093.
    Returns the ids by name (hips, leg_right, ..., head, headgear) and one verdict for the whole figure: what
    it joined (its feet on the studs under it) and what it hits - said right after the ids too (`runs_into`:
    which of its parts, into what, where; a seated one in a table's top: `table`, how many plates to raise it and
    how many studs to set it off). It is placed all the same, as add_part places: move it or undo().
    One undo() takes the whole figure back. clear=True: placed only where it runs into nothing - else an error
    saying what it would run into, and nothing placed (no undo() to remember). child=True: a child - short legs
    (41879a, hips and legs one part in the legs' colour) under the same torso and head, the figure 16 LDU
    shorter; they do not bend (no sitting, seat= or stride=: a child stands, on a seat's studs too).
    dry_run=True places nothing: the same reply for the figure it would be (where_it_fits(part="minifig") looks
    for the places in an area where one stands clear). `takes`: the room the figure takes - arms, hands, hat -
    the cells it covers, its levels, its box in LDU, and how far it reaches past the cells its feet are on
    (`reaches_past_its_cells`: a figure's hands 11 LDU either side, hanging)."""
    s = _sess()
    if dry_run:
        rev0 = s.rev
        out_ = json.loads(minifig(cell=cell, level=level, at=at, face=face, torso=torso, legs=legs, head=head,
                                  hands=hands, hips=hips, headgear=headgear, headgear_color=headgear_color,
                                  head_part=head_part, torso_part=torso_part, sitting=sitting, step=step,
                                  model=model, arms=arms, seat=seat, near=near, stride=stride, child=child,
                                  neck=neck, neck_color=neck_color))
        if s.rev != rev0 and "error" not in out_:
            s.undo()
            if s._redo:
                s._redo.pop()
        if "error" not in out_:
            out_ = dict(dry_run="nothing was placed: this is the figure it would be (the ids it would get)", **out_)
            out_["rev"] = s.rev
        return _j(out_)
    if clear:
        # (placed only when it runs into nothing: an ice-cream shop's designer undid every figure that clashed - a
        # seated one's arm in the wall behind its bench - by hand in the script, round 34)
        rev0 = s.rev
        out_ = json.loads(minifig(cell=cell, level=level, at=at, face=face, torso=torso, legs=legs, head=head,
                                  hands=hands, hips=hips, headgear=headgear, headgear_color=headgear_color,
                                  head_part=head_part, torso_part=torso_part, sitting=sitting, step=step,
                                  model=model, arms=arms, seat=seat, near=near, stride=stride, child=child,
                                  neck=neck, neck_color=neck_color))
        hits_ = out_.get("collisions") or [] if "error" not in out_ else []
        if hits_:
            if s.rev != rev0:
                s.undo()
                if s._redo:
                    s._redo.pop()
            own_ = set((out_.get("ids") or {}).values())
            other_ = {c_["a"] if c_["b"] in own_ else c_["b"] for c_ in hits_}
            into_ = {k_: v_ for k_, v_ in (out_.get("runs_into") or {}).items() if k_ != "how"}
            return _j(dict(error=f"clear=True: the figure would run into {len(other_)} part"
                                 f"{'s' if len(other_) != 1 else ''} here ({', '.join(sorted(other_)[:4])}) - nothing "
                                 f"was placed (another cell, face= or arms=; clear=False places it all the same)",
                           runs_into=into_ or None, collisions=hits_[:8], rev=s.rev))
        return _j(out_)
    seat_note = None
    if child:
        # (short legs, 41879a: an ice-cream shop's designer had no way to put a child in the queue, round 34)
        if sitting or seat or stride:
            return _j(dict(error="child=True: short legs do not bend - a child stands (sitting=, seat= and stride= "
                                 "are for a figure with legs; on a bench: cell= and level= of its top)"))
        hips = ""
    if seat:
        if cell is not None or at is not None:
            return _j(dict(error="seat= says where the figure sits: leave cell and at out"))
        try:
            got = _seat_on(s, seat, face, model)
        except KeyError as e:
            return _j(dict(error=_msg(e)))
        if "error" in got:
            return _j(got)
        at, face, sitting, seat_note = got["at"], got["face"], not got.get("stand"), got["note"]
    R_seat = got.get("R") if seat else None
    if (cell is None) == (at is None):
        return _j(dict(error="say where: cell=[i, k] with level, or at=[x, y, z] - one of the two (or seat=<id>)"))
    face = 0.0 if face is None else float(face)
    a = np.radians(float(face))
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]).round(9)
    if R_seat is not None:
        R = np.asarray(R_seat, float)                   # (a rider in the saddle of a horse that leans: leaning with it)
    at_stud_ = None
    if cell is not None:
        # the two feet stand side by side across the way it faces; `cell` is the one with the smaller index
        side = np.abs(R @ np.array([1.0, 0, 0]))
        mid = np.array([20.0 * cell[0] + 10.0, -8.0 * level, 20.0 * cell[1] + 10.0]) + 10.0 * np.round(side)
    else:
        mid = np.asarray(at, float)
        # a stud's own point (connectors()' `at`: the middle of its shaft, 2 LDU over the top it stands on) for
        # the surface: the figure stood 2 LDU up, joined to nothing (a terrace's designer, round 35) - its feet
        # on two studs' middles, at a height two LDU over a level: the surface under them is meant
        lv_ = (-float(mid[1]) - 2.0) / 8.0
        side_ = np.abs(R @ np.array([1.0, 0, 0]))
        feet_ = [mid + 10.0 * sg * side_ for sg in (-1.0, 1.0)]
        on_studs_ = all(abs((float(f[i]) - 10.0) / 20.0 - round((float(f[i]) - 10.0) / 20.0)) < 0.03
                        for f in feet_ for i in (0, 2))
        if not sitting and R_seat is None and abs(lv_ - round(lv_)) < 0.03 and on_studs_:
            at_stud_ = [round(float(v), 2) + 0.0 for v in mid]
            mid = mid + np.array([0.0, 2.0, 0.0])
    try:
        cols = dict(torso=s._color(torso), legs=s._color(legs), head=s._color(head),
                    hands=s._color(hands or head), hips=s._color(hips or legs), gear=s._color(headgear_color),
                    neck=(s._color(neck_color or _commonest_colour(s, neck)) if neck else None))
        names = dict(hips=s._part_name("41879a" if child else "3815b"),
                     leg_r=None if child else s._part_name("3816c"), leg_l=None if child else s._part_name("3817c"),
                     torso=s._part_name(torso_part), arm_r=s._part_name("3818"), arm_l=s._part_name("3819"),
                     hand=s._part_name("3820"), head=s._part_name(head_part),
                     gear=s._part_name(headgear) if headgear else None, neck=s._part_name(neck) if neck else None)
    except (KeyError, ValueError) as e:
        return _j(dict(error=str(e)))
    wear_ = _neck_wear(s, neck) if neck else None
    if neck and wear_ is None:
        return _j(dict(error=f"{neck} is not worn round a figure's neck (a backpack 2524, airtanks 3838, a cape 4524, "
                             f"a quiver 4498, a vest 3840): attach() puts other things on a figure"))
    up_ = -24.0 - (wear_[0] if wear_ else 0.0)
    # in the hips' frame: standing, the mouths of the two foot sockets are 40 LDU below the hips' origin and
    # 1.2 in front of it; sitting, the legs lie forward and the holes in their backs open downward 20.75 below
    # it, 18 in front (the legs' own connectors: socket at 25.5 + 2.5, hole at 3 + 5.75, the leg 12 down)
    anchor = np.array([0.0, 20.75, -18.0]) if sitting else np.array([0.0, 40.0, -1.2])
    if child:
        anchor = np.array([0.0, 24.0, 0.0])             # (41879a: its feet's sockets open 24 below its origin)
    hip0 = mid - R @ anchor
    leg_rot = np.array(_FIG_SIT, float).reshape(3, 3) if sitting else np.eye(3)
    tor0 = np.array([0.0, -32.0, 0.0])
    M3 = lambda r9: np.array(r9, float).reshape(3, 3)
    pieces = [("hips", names["hips"], cols["hips"], [0, 0, 0], np.eye(3))] + ([] if child else [
              ("leg_right", names["leg_r"], cols["legs"], [0, 12, 0], leg_rot),
              ("leg_left", names["leg_l"], cols["legs"], [0, 12, 0], leg_rot)]) + [
              ("torso", names["torso"], cols["torso"], tor0, np.eye(3)),
              ("arm_right", names["arm_r"], cols["torso"], tor0 + _FIG_ARM_R[0], M3(_FIG_ARM_R[1])),
              ("arm_left", names["arm_l"], cols["torso"], tor0 + _FIG_ARM_L[0], M3(_FIG_ARM_L[1])),
              ("hand_right", names["hand"], cols["hands"], tor0 + _FIG_HAND_R[0], M3(_FIG_HAND_R[1])),
              ("hand_left", names["hand"], cols["hands"], tor0 + _FIG_HAND_L[0], M3(_FIG_HAND_L[1])),
              ("head", names["head"], cols["head"], tor0 + [0, up_, 0], np.eye(3))]
    if names["gear"]:
        pieces.append(("headgear", names["gear"], cols["gear"], tor0 + [0, up_, 0], np.eye(3)))
    if names["neck"]:
        pieces.append(("neck", names["neck"], cols["neck"], tor0 + [0, wear_[1], 0], np.eye(3)))
    s._snapshot()
    ids = {}
    saddle_ = None
    if seat and got.get("add_saddle") is not None:
        # (the horse's saddle, put on with its rider: one undo takes both)
        try:
            saddle_ = s._add_raw(s._part_name("4491b"), s._color("Black"), np.asarray(got["add_saddle"], float),
                                 model or None, step or None)
            seat_note = dict(seat_note, on=saddle_, saddle_added=dict(
                id=saddle_, part="4491b", color="Black", what="the horse had no saddle: one was put on, one plate up "
                                                             "on its two studs as in the sets (recolour() for another colour)"))
        except (KeyError, ValueError):
            saddle_ = None
    for nm, part, col, p, r in pieces:
        M = np.eye(4)
        M[:3, :3] = R @ r
        M[:3, 3] = hip0 + R @ np.asarray(p, float)
        ids[nm] = s._add_raw(part, col, M, model or None, step or None)
    inside = set(ids.values())
    # (what each pose tried runs into: asked of the parts near the figure - the same answers as verdict()'s,
    # without a check of the whole model each time)
    try:
        ask_ = s.near_asker(list(ids.values()), model or None)
    except Exception:
        ask_ = None
    if ask_ is None:
        ask_ = lambda x: s.verdict(x, model or None)
    if "headgear" in ids:
        _seat_headgear(s, ids, names["gear"], R, model, ask=ask_)
    moved_ = None
    nudge_ = cell is not None and not seat and int(near or 0) > 0
    if nudge_:
        # a figure a stud from a wall; one beside a container (the town square's, the harbour's: "no automatic
        # nudge" - round 33): it stands on the nearest cells clear of what its body runs into - its arms aside
        # here: they are posed below, raised clear where they can be (a figure at a counter keeps its place)
        try:
            moved_ = _nudge_figure(s, ids, model, ask_, int(near), False, sitting)
        except Exception:
            moved_ = None
        if moved_:
            d_ = np.asarray(moved_["by"], float)
            mid, hip0 = mid + d_, hip0 + d_
    # the arms: each turns in its shoulder, its hand with it
    posed = {}
    sides = (("right", "arm_right", "hand_right", _FIG_ARM_R), ("left", "arm_left", "hand_left", _FIG_ARM_L))
    home = {nm: s.find(ids[nm], model or None).m.copy() for _, a_, h_, _ in sides for nm in (a_, h_)}

    def raise_arm(arm, hand, spec, deg):
        ax = R @ M3(spec[1])[:, 0]
        ax = ax / np.linalg.norm(ax)
        p0 = hip0 + R @ (tor0 + np.asarray(spec[0], float))
        t_ = -np.radians(float(deg))                      # (forward is the negative sense about the shoulder's peg)
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        Rt = np.eye(3) + np.sin(t_) * K + (1 - np.cos(t_)) * (K @ K)
        for nm in (arm, hand):
            M = home[nm].copy()
            M[:3, :3] = Rt @ M[:3, :3]
            M[:3, 3] = Rt @ (M[:3, 3] - p0) + p0
            s.find(ids[nm], model or None).m = M
        s._doc_cache = None

    def hits(arm, hand):
        v_ = ask_([ids[arm], ids[hand]])
        return [c for c in v_.get("collisions", []) if not (c["a"] in inside and c["b"] in inside)]

    def clear(arm, hand):
        # nothing round the figure in the way, and nothing of its own (a hand in its own head) either
        for c in ask_([ids[arm], ids[hand]]).get("collisions", []):
            if not (c["a"] in inside and c["b"] in inside) or pair_(c) not in own0:
                return False
        return True
    # what the figure's own parts are into each other as LDraw assembles it, arms hanging: not counted against
    # it - but what a raised arm then runs into of its own (a hand in the helmet at 150 degrees) is
    pair_ = lambda c: (min(c["a"], c["b"]), max(c["a"], c["b"]))
    own0 = {pair_(c) for c in ask_(list(ids.values())).get("collisions", [])
            if c["a"] in inside and c["b"] in inside}
    asked_, near_clear_, bumped_ = {}, {}, {}
    if arms is not None:
        if len(arms) != 2:
            return _j(dict(error="arms=[right, left]: two angles in degrees, each arm raised forward from hanging"))
        for (side_, arm, hand, spec), deg in zip(sides, arms):
            raise_arm(arm, hand, spec, deg)
            posed[side_] = float(deg)
        names_of_ = {v_: k_ for k_, v_ in ids.items()}

        def nearest_clear(arm, hand, spec, deg):
            # the angle nearest the one asked, clear of what stands round the figure and of the figure's own parts
            # (under a top hat 3878 a hand is in its brim from 160 to 180 degrees and in the head from 110 to 150:
            # 105 is the nearest)
            for d_ in range(5, 245, 5):
                for cand in (deg - d_, deg + d_):
                    if -60 <= cand <= 180:
                        raise_arm(arm, hand, spec, cand)
                        if clear(arm, hand):
                            return float(cand)
            return None
        for side_, arm, hand, spec in sides:
            deg = posed[side_]
            cs_ = ask_([ids[arm], ids[hand]]).get("collisions", [])
            own_ = [c for c in cs_ if c["a"] in inside and c["b"] in inside and pair_(c) not in own0]
            round_ = [c for c in cs_ if not (c["a"] in inside and c["b"] in inside)]
            if not own_ and not round_:
                continue
            got_ = nearest_clear(arm, hand, spec, deg)
            if own_ and got_ is not None:
                # an arm asked into the figure's own hat or hair - a mayor waving under a top hat, hands raised
                # into long hair (the town square, the street block; round 32): never meant, so the nearest pose
                # clear of it is taken, and said
                posed[side_] = got_
                asked_[side_] = (deg, sorted({names_of_.get(c["b"] if c["a"] in (ids[arm], ids[hand]) else c["a"], "?")
                                              for c in own_}))
                continue
            if got_ is not None and round_ and not own_ and abs(got_ - deg) <= 25.0:
                # a hand into a table's tile, a container beside it, by a little (a seated diner's hands, round 33's
                # block D: "I had to try poses until one fitted"): the nearest pose clear of it, and said
                raise_arm(arm, hand, spec, got_)
                posed[side_] = got_
                bumped_[side_] = (deg, sorted({c["b"] if c["a"] in inside else c["a"] for c in round_})[:3])
                continue
            raise_arm(arm, hand, spec, deg)              # as asked: what it runs into round the figure is said
            if got_ is not None and round_:
                near_clear_[side_] = got_
    else:
        def hang_or_raise():
            for side_, arm, hand, spec in sides:
                if not hits(arm, hand):
                    continue
                was = hits(arm, hand)
                for deg in (15, 30, 45, 60, 75, 90, 110, 130, 150, 170, -15, -30, -45):
                    raise_arm(arm, hand, spec, deg)
                    if clear(arm, hand):
                        posed[side_] = float(deg)
                        break
                else:
                    raise_arm(arm, hand, spec, 0)
                    posed[side_] = None
                posed["because"] = sorted(set(posed.get("because", [])) | {c["b"] if c["a"] in inside else c["a"] for c in was})[:4]
        hang_or_raise()
        if nudge_ and moved_ is None and any(posed.get(k_, 0.0) is None for k_ in ("right", "left")):
            # an arm no pose clears - a wall beside the figure, a column either side: it stands clear of it (its
            # arms hanging again, then raised again where it stands, as far as they must be)
            for side_, arm, hand, spec in sides:
                raise_arm(arm, hand, spec, 0)
            try:
                moved_ = _nudge_figure(s, ids, model, ask_, int(near), True, sitting)
            except Exception:
                moved_ = None
            if moved_:
                d_ = np.asarray(moved_["by"], float)
                mid, hip0 = mid + d_, hip0 + d_
                home.update({nm: s.find(ids[nm], model or None).m.copy() for _, a_, h_, _ in sides for nm in (a_, h_)})
            posed.clear()
            hang_or_raise()
    # the legs: each swung in the hips, forward or back (a runner on one foot: turned by hand, a leg standing on a
    # stud carried the ground with it - round 34's sports day)
    strode_ = {}
    if stride is not None:
        if len(stride) != 2 or sitting or seat:
            s.undo()
            return _j(dict(error="stride=[right, left]: two angles in degrees, each leg of a standing figure swung "
                                 "forward from standing (negative: back)"))
        from .session import _rot_axis
        front_ = R @ np.array([0.0, 0.0, -1.0])
        for side_, leg_k, deg in (("right", "leg_right", stride[0]), ("left", "leg_left", stride[1])):
            deg = float(deg or 0.0)
            if abs(deg) < 1e-9:
                continue
            ax_t, pt_t, _ = s._turn_side(ids[leg_k], ids["hips"], model or None)
            ref_ = s.find(ids[leg_k], model or None)
            home_ = ref_.m.copy()
            foot_ = home_[:3, :3] @ np.array([0.0, 28.0, 0.0]) + home_[:3, 3]
            sgn_ = 1.0 if float(np.cross(ax_t, foot_ - pt_t) @ front_) > 0 else -1.0

            def put(d, ref_=ref_, home_=home_, ax_t=ax_t, pt_t=pt_t, sgn_=sgn_):
                Rt = _rot_axis(ax_t, np.radians(sgn_ * d))
                M = home_.copy()
                M[:3, :3] = Rt @ M[:3, :3]
                M[:3, 3] = Rt @ (M[:3, 3] - pt_t) + pt_t
                ref_.m = M
                s._doc_cache = None

            def clear_(d, leg_k=leg_k):
                put(d)
                return not [c for c in ask_([ids[leg_k]]).get("collisions", [])
                            if not (c["a"] in inside and c["b"] in inside)]
            got_ = deg if clear_(deg) else None
            for k_ in range(1, 11):
                if got_ is not None:
                    break
                for d in (deg + math.copysign(2.5 * k_, deg), deg - math.copysign(2.5 * k_, deg)):
                    if abs(d) <= 90 and (d > 0) == (deg > 0) and clear_(d):
                        got_ = d
                        break
            put(deg if got_ is None else got_)
            strode_[side_] = deg if got_ is None else got_
            if got_ is not None and got_ != deg:
                strode_.setdefault("asked", {})[side_] = deg
    v = s.verdict(list(ids.values()), model or None, scene=True)
    own_new = [c for c in v.get("collisions", []) if c["a"] in inside and c["b"] in inside and pair_(c) not in own0]
    across_ = R @ np.array([1.0, 0.0, 0.0])
    feet_ = sorted({(int(np.floor(float((mid + sg * 10.0 * across_)[0]) / 20.0 + 1e-6)),
                     int(np.floor(float((mid + sg * 10.0 * across_)[2]) / 20.0 + 1e-6))) for sg in (-1, 1)})
    out = dict(ids=ids, rev=s.rev, stands_at=[round(float(x), 2) for x in mid],
               **({"feet_on": [list(c_) for c_ in feet_]} if not sitting else {}), faces=float(face) % 360,
               looks_toward=_looks(float(face)),
               joined={k: n for k, n in (v.get("joined") or {}).items() if k not in inside},
               collisions=[c for c in v.get("collisions", []) if not (c["a"] in inside and c["b"] in inside)] + own_new)
    try:
        # (the room the figure takes - arms, hands, hat - and how far it reaches past the cells its feet are on: a
        # clerk's hand 2 LDU into the wall beside it, a seaside inn's; its designer wanted it before placing, round 34)
        mdl_ = s.models[s._model_name(model) if model else s.main]
        own_ids_ = set(ids.values())
        tk_ = s.space_of([(r_.name, r_.m) for r_ in mdl_.refs if r_.id in own_ids_],
                         own=None if sitting else [list(feet_[0]), list(feet_[-1])])
        if tk_:
            out["takes"] = tk_
    except Exception:
        pass
    if own_new:
        names_ = {v_: k_ for k_, v_ in ids.items()}
        out["arms_run_into_the_figure"] = (
            "as posed, " + ", ".join(sorted({f"{names_.get(c['a'], c['a'])} into {names_.get(c['b'], c['b'])}" for c in own_new})[:4]) +
            ": lower the arm (arms=[right, left] in degrees; with nothing given each arm is raised only as far as "
            "it must be to clear what stands round the figure)")
    if strode_:
        on_ = [k_ for k_ in ("right", "left") if k_ not in strode_]
        out["stride"] = dict(strode_, unit="degrees swung forward from standing (negative: back)",
                             stands_on=(f"its {on_[0]} foot" if len(on_) == 1 else "neither foot: both legs are swung - "
                                        "one at 0 keeps it on its stud"))
    if posed:
        why_ = posed.pop("because", None)
        out["arms"] = dict(posed, unit="degrees raised forward from hanging")
        if asked_:
            out["arms"]["asked"] = {k: v[0] for k, v in asked_.items()}
            out["arms"]["moved"] = "; ".join(
                f"at {v[0]:g} the {k} arm ran into the figure's own {', '.join(v[1])}: it is at {posed[k]:g}, the "
                f"nearest pose clear of it" + (" - far from the one asked: a smaller hat or hair (headgear=) lets the "
                                               "arm go higher" if abs(posed[k] - v[0]) > 30 else "")
                for k, v in asked_.items())
        if bumped_:
            out["arms"].setdefault("asked", {}).update({k: v[0] for k, v in bumped_.items()})
            out["arms"]["moved_clear"] = "; ".join(
                f"at {v[0]:g} the {k} hand ran into {', '.join(v[1])}: it is at {posed[k]:g}, the nearest pose clear "
                f"of it" for k, v in bumped_.items())
        if near_clear_:
            out["arms"]["nearest_clear"] = dict(near_clear_, what="as asked the arm runs into what stands round the "
                                                                  "figure (collisions): at this angle it is clear")
        if why_ is not None:
            stuck_ = [k for k, v_ in posed.items() if v_ is None]
            out["arms"]["note"] = (f"hanging, the arms ran into {', '.join(why_)}: each was raised to the first pose "
                                   f"that is clear of it and of the figure's own head" +
                                   (f" - none was found for the {' and the '.join(stuck_)} arm, which "
                                    f"hangs as it did (see collisions)" if stuck_ else "") +
                                   "; arms=[right, left] sets them yourself, or stand the figure a cell further "
                                   "from what it ran into for its arms to hang")
    if "headgear" in ids and not ask_([ids["headgear"]]).get("joined"):
        # a hat that sits on the head by nothing: the model is then in two pieces (what it runs into said in
        # verdict()'s order)
        gv = s.verdict([ids["headgear"]], model or None)
        if not gv.get("joined"):
            hit_ = [c["b"] if c["a"] == ids["headgear"] else c["a"] for c in gv.get("collisions", [])
                    if ids["headgear"] in (c["a"], c["b"])]
            hit_ = [x for x in hit_ if x not in inside]
            if hit_:
                # (it ran into something round the figure - a column - and was left off its stud: the same hat sat
                # on two other guards; "no connector to sit on a head's stud" sent a museum's designer to look for
                # another hat - round 32)
                out["headgear_warning"] = (f"{headgear} joined nothing: it runs into {', '.join(hit_[:3])} here, so it "
                                           f"was not put on the head's stud. Stand the figure where its hat has room "
                                           f"(a cell further from {hit_[0]}, or turn it - face=), or a smaller hat")
            else:
                out["headgear_warning"] = (f"{headgear} joined nothing: this part has no connector to sit on a head's stud by "
                                           f"here (the figure is in two pieces). Another number for the same kind of thing "
                                           f"does: parts_search('minifig cap') / ('minifig hair') / ('minifig helmet'), and "
                                           f"part_info(number) shows whether it has a stud hole")
    if moved_:
        out["moved_from"] = [int(cell[0]), int(cell[1])]
        out["moved"] = moved_["what"]
    if at_stud_ is not None:
        out["at_was_a_studs_point"] = (f"at={at_stud_} is 2 LDU over the top at level {round(lv_):g} - the middle of a "
                                       f"stud's shaft, as connectors() gives it: the figure stands on that top "
                                       f"(y={at_stud_[1] + 2.0:g})")
    sj_ = dict((v.get("in_the_scene") or {}).get("joined_outside") or {})
    if not out["joined"] and sj_:
        # (a figure in a storey, standing on the baseplate of the main model under it: joined where the storey
        # stands - "joined to nothing" was said of every such figure of a lifeguard station's, round 34)
        out["joined_in_the_scene"] = sj_
    elif not out["joined"]:
        out["warning"] = ("the figure is joined to nothing: its feet are not on two studs here" if not sitting else
                          "the figure is joined to nothing: the backs of its legs are not on studs here") + \
            " (cell/level, or at, name the surface it should stand on; undo() takes it back)"
    if seat_note:
        out["seat"] = seat_note
    legs_ = {ids[k] for k in ("hips", "leg_right", "leg_left") if ids.get(k)}
    under_ = [c for c in out["collisions"] if (c["a"] in legs_) != (c["b"] in legs_) and
              not ({c["a"], c["b"]} & (set(ids.values()) - legs_))]
    if under_ and not sitting:
        # its feet in what covers the studs it stands on (floor tiles): said in the verdict only, as a number
        what_ = sorted({c["b"] if c["a"] in legs_ else c["a"] for c in under_})
        tops_ = []
        for x_ in what_[:6]:
            try:
                tops_.append(-float(s.extent(x_, model or None)["min"][1]) / 8.0)
            except Exception:
                pass
        dep_ = max(float(c.get("depth", 0.0)) for c in under_)
        lvl_ = int(math.ceil(max(tops_) - 0.01)) if tops_ else None
        out["feet_into"] = dict(
            parts=what_[:6], ldu=round(dep_, 1),
            what=(f"its legs are {dep_:g} LDU into {', '.join(what_[:3])}: what lies on the studs it stands on (floor "
                  f"tiles cover them) - stand it on free studs (plan(level) shows them)" +
                  (f", or at level {lvl_} on top of them - held by nothing where they are tiles" if lvl_ is not None
                   else "")))
    # its arms, hands, head or hair in a wall or a column beside it: said by the body part, with the room a figure
    # takes (standing figures 0.9 LDU into the columns of a station's hall, and a seated one's hair 2 LDU into the
    # wall behind its bench, came with no word of what to leave - round 32)
    body_ = {v_: k_ for k_, v_ in ids.items() if v_ and k_ not in ("hips", "leg_right", "leg_left")}
    side_ = [c for c in out["collisions"] if (c["a"] in body_) != (c["b"] in body_) and
             not ({c["a"], c["b"]} & legs_)]
    if side_:
        rows_ = []
        for c in side_[:6]:
            mine_, other_ = (c["a"], c["b"]) if c["a"] in body_ else (c["b"], c["a"])
            try:
                nm_ = s.find(other_, model or None).name
                f_ = s.doc().scope.file(nm_) or s.lib.file(nm_)
                what_o = " ".join(((f_.title if f_ else "") or nm_).lstrip("~=_ ").split())
            except Exception:
                what_o = ""
            rows_.append(dict(its=body_[mine_].replace("_", " "), part=mine_, into=other_, what=what_o,
                              ldu=round(float(c.get("depth", 0.0)), 1)))
        out["body_into"] = dict(
            rows=rows_,
            what=("a figure takes more room than the two studs it stands on: its arms reach half a stud out to either "
                  "side and its hands a stud in front, its head and hair or hat up to 4 plates over its shoulders" +
                  (", and a seated one leans back over the stud behind it" if sitting else "") +
                  " - leave a stud free beside it, a column or wall a whole stud off its shoulder, or turn it (face=)"))
    # (the same under `verdict`, where every other placing tool has it: read there, it was None)
    out["verdict"] = dict(joined=out["joined"], collisions=out["collisions"],
                          ok=bool(out["joined"] or out.get("joined_in_the_scene")) and not out["collisions"])
    if v.get("never_made_in"):
        # (a torso and arms in a colour no set had them in were made without a word: review() said it at the end)
        out["never_made_in"] = out["verdict"]["never_made_in"] = v["never_made_in"]
        try:
            rows_nm_ = v["never_made_in"].get("parts", [])
            whole_ = _figure_colours(s, names, bool(hips), [r_["part"] for r_ in rows_nm_],
                                     asked={r_["part"]: r_["colour"] for r_ in rows_nm_})
        except Exception:
            whole_ = None
        if whole_:
            out["never_made_in"]["whole_figure"] = whole_
    if not out["verdict"]["ok"]:
        # (why, where it is read: "ok: false" and nothing more was what a designer got for a figure on tiles)
        out["verdict"]["why"] = "; ".join(
            ([out["warning"].split(" (")[0] + (" - tiles, or a level with no studs in these two cells" if not sitting else "")]
             if not out["joined"] and out.get("warning") else []) +
            ([f"it is into {len(out['collisions'])} part{'s' if len(out['collisions']) != 1 else ''} (collisions)"]
             if out["collisions"] else []))
    if out.get("never_made_in"):
        # (said first, after the ids: at the end of the reply it was cut off where two designers' scripts
        # printed the first few hundred characters, and both wrote that colours no set had were taken in silence)
        out = dict(ids=out.pop("ids"), never_made_in=out.pop("never_made_in"), **out) if "ids" in out else \
            dict(never_made_in=out.pop("never_made_in"), **out)
    if out.get("collisions") and "ids" in out:
        # what the figure stands in, by name, right after the ids: a city centre's builder printed a seated
        # figure's arms and hair, took it for placed clear "as placing calls refuse", and found with check()
        # its torso in a chair and its hair in a neighbour's (round 33). It is placed, as add_part places
        role_ = {v_: k_ for k_, v_ in ids.items()}
        rows_ = []
        for c in out["collisions"][:8]:
            mine_, other_ = (c["a"], c["b"]) if c["a"] in role_ else (c["b"], c["a"])
            if other_ in role_:
                rows_.append(f"its {role_[mine_]} {mine_} into its own {role_[other_]} {other_}, {c.get('depth')} LDU")
            else:
                rows_.append(f"its {role_.get(mine_, '?')} {mine_} into {s._named(other_, model or None)}, "
                             f"{c.get('depth')} LDU")
        runs_ = dict(parts=rows_, **({"more": len(out["collisions"]) - 8} if len(out["collisions"]) > 8 else {}),
                     how="the figure is placed, into them (as add_part places): move it (cell=, face=, seat=), "
                         "take what is in its way off, or undo()")
        if (seat_note or {}).get("shoulder_to_shoulder"):
            runs_["why"] = "shoulder to shoulder with the one sitting next to it: " + \
                seat_note["shoulder_to_shoulder"].split(": ", 1)[1]
        if sitting:
            # (at a table: how much higher, how much further off - round 34's café diners were half a plate into
            # their tables' tops, told only the depth)
            try:
                table_ = _at_table(s, ids, out["collisions"], face, model or None)
            except Exception:
                table_ = None
            if table_:
                runs_["table"] = table_
        head_ = {k_: out.pop(k_) for k_ in ("ids", "never_made_in") if k_ in out}
        out = dict(**head_, runs_into=runs_, **out)
    return _j(out)


@mcp.tool()
def linkage(points: dict, bars: list, ground: list[str] | None = None, slides: dict | None = None,
            drive: dict | None = None, by: list[float] | float | None = None, watch: list | None = None,
            steps: int = 72, picture: bool = False, at: list[float] | None = None) -> str:
    """Try a linkage on paper before a single part is placed: bars pinned to each other, pivots on the frame,
    sliders on rails, one thing driven - where every point goes over the drive, how far, what stays level,
    and where it binds. For sizing a scissor, a four-bar (a wiper, a wing), a crank and slider, a boom on an
    actuator: which holes, how long an arm, what stroke gives what lift. No model is needed or changed.
    points: {name: [x, y]} in LDU, in the linkage's own plane, x across and y UP (a side view - not the
      model's y); as drawn. Lengths are what the points make them: a beam's holes are 20 apart, so an 11-hole
      arm is 200 between its end holes.
    bars: lists of point names, each one rigid piece (an arm with a hole in its middle: ["A", "M", "B"]). A
      point named in two bars is a pin through both.
    ground: the points pinned to the frame.
    slides: {point: [dx, dy]} - a point that runs along a rail fixed to the frame, through where it is drawn;
      {point: {"on": ["P", "Q"]}} - along a rail carried by the bar that P and Q are on (a deck's rail).
    drive: {"turn": [pivot, tip]} turns the bar those two are on against the frame (`by` in degrees,
      counter-clockwise);
      {"slide": point} pushes a point along its rail (LDU); {"length": [p, q]} makes two points further apart
      (LDU) - a linear actuator between two pivots. by: [from, to] (0 is the pose as drawn), or one number.
    watch: [[P, Q], ...] - the angle of the line from P to Q all along (does a deck stay level), and how far
      apart the two get. at: [q, ...] - every point's place at those values of the drive (`poses`): the pose
      to build it in when that is not the one drawn.
    Reply: `freedoms` with the drive let go (1 is a mechanism; `rigid`: none - a truss; `loose`: more);
    `range` the drive goes, and at each end `why` - reached, or "it binds": a dead point or a bar that would
    have to stretch; `points`: for each that moves where it starts, where it is at the two ends, the box it
    stays in (`x`, `y`), the length of its path and how fast it goes for a unit of the drive; `bars`: how
    far each turns; `fastest`: the most and least anything moves per unit of drive (the lift per LDU of an
    actuator's stroke - and where next to nothing moves, a dead point is near). picture=True draws it: as
    drawn in black, the two ends in blue and red, the paths in grey.
    A scissor stage: points A [0,0] C [160,0] M [80,60] B [160,120] D [0,120] E [200,120]; bars
    [A,M,B] [C,M,D] [D,E]; ground [A]; slides {C: [1,0], B: {on: [D,E]}}; drive {slide: C}, by [-60, 0]
    lifts the deck D-E from 120 to 173 and keeps it level. Then build it: the points are hole positions
    (beam_between() lays a beam from one hole to another on whatever diagonal that takes; travel() of the
    built model's driver should then give what this did)."""
    from . import linkage as _lk
    pic = str(_out_dir() / "linkage.png") if picture else None
    try:
        return _j(_lk.sketch(points, bars, ground or (), slides, drive, by, steps=steps, watch=watch, picture=pic, at=at))
    except Exception as e:
        return _j(dict(error=f"{type(e).__name__}: {e}"))


@mcp.tool()
def linkage_plan(swing_deg: list[float] | None = None, crank: list[float] | None = None,
                 rocker: list[float] | None = None, rod: list[float] | None = None, across_step: float = 20.0,
                 up_step: float = 20.0, reach: list[float] | None = None, min_transmission_deg: float = 35.0,
                 limit: int = 12) -> str:
    """Before anything is built: the four-bars that turn a crank's going round into a to-and-fro swing of so
    many degrees (a wiper, a wing, a waving arm, a rocking saw) - which crank, rod and rocker, and where the
    rocker's pivot stands from the crank's, on the grid of holes. What a designer otherwise finds with a
    search script of their own.
    swing_deg: [least, most] the rocker is to swing (default [60, 100]). crank / rocker / rod: the lengths to
    try, in LDU between the two holes used (default cranks 20 and 40, rockers 40 to 80, rods 40 to 260; a
    beam's holes are 20 apart). across_step / up_step: the grid the rocker's pivot can stand on from the
    crank's - 20 and 20 for beams; up_step=8 where the pivots sit in bricks on plates. reach: [across, up]
    how far apart at most (default [200, 120]). min_transmission_deg: the least angle between rod and rocker
    allowed on the way (under 40 it goes stiff).
    Each plan: the three lengths, `rocker_pivot_from_crank_pivot` [across, up], the `swing_deg`,
    `rocker_between_deg` - which way the rocker points at its two ends (counter-clockwise from +x, y up;
    `also_between_deg`: closed the other way round), `transmission_deg`, and `sketch`: the arguments for
    linkage(), which shows it move and draws it. Best grip first, the more compact before the larger; mirror
    a plan for the other side. What is fixed on the rocker's axle swings with it at whatever turn it is
    fixed there (quarter turns, on a cross axle)."""
    from . import linkage as _lk
    try:
        return _j(_lk.plan_fourbar(tuple(swing_deg) if swing_deg else (60.0, 100.0), tuple(crank) if crank else (20.0, 40.0),
                                   tuple(rocker) if rocker else (40.0, 60.0, 80.0), rod, across_step, up_step,
                                   tuple(reach) if reach else (200.0, 120.0), min_transmission_deg, limit))
    except Exception as e:
        return _j(dict(error=f"{type(e).__name__}: {e}"))


@mcp.tool()
def gear_train(ratio: float, same_axis: bool = False, same_direction: bool | None = None, max_stages: int = 4,
               limit: int = 8) -> str:
    """Plan a gear train before placing anything: the pairs of LEGO gears that give `ratio` - turns of the first
    shaft for one turn of the last (12: twelve to one down; 0.2: five to one up) - and fit holes a stud apart.
    same_axis=True: the last wheel lies on the first one's line (a clock's hour hand round its minute hand, a
    hub round its axle): the pairs' offsets must bring it back there, and they are chosen so that they do.
    That last wheel turns ON the first axle and has to carry something, so it is one that can: the top of a
    turntable (60 or 28 teeth, pin holes on its face, the axle through its open middle) or the old
    differential housing 6573 (16 and 24 teeth, a gear locked in its other end) - `driven_wheel` says how.
    The first axle runs through the whole stack: trains in which a gear on a shaft in between would reach it
    are left out.
    same_direction=True / False: the last shaft turns the same way as the first / the other way (each pair of
    gears on parallel axles reverses the sense: an even number of pairs keeps it). max_stages: pairs at most.
    Returns `trains`, the simplest first: for each its `stages` - driver and driven teeth, how far apart their
    axles are, where the second axle lies from the first in studs [along, up] (a diagonal such as [2, 1] for 16
    and 20 teeth is 0.28 LDU tighter than the teeth want and runs), the part numbers - how many `axle_lines`
    it needs and which way the last shaft turns. `in_stacked_bricks`: the same distance between the holes of
    Technic bricks built up with studs, as [studs along, plates up] (a brick is three plates: [0, 5] is a
    brick and two plates from hole row to hole row - 40 LDU). `with_a_worm`: the same ratio with a worm first
    (one turn per tooth, crossing axles, self-locking) where that works, each with how far the gear's axle
    passes from the worm's (`axles_apart_ldu`: 40 for 24 teeth, 20 for 8, 60 for 40; 30 for 16 teeth fits no
    whole stud) in studs and in stacked bricks. Nothing is placed: build the shafts, then gear_places() finds
    the holes and mesh_teeth() seats the teeth."""
    from . import geartrain
    return _j(geartrain.plan(ratio, same_axis, same_direction, max_stages, limit))


@mcp.tool()
def gear_places(gear: str, meshing_with: str, model: str = "", limit: int = 12) -> str:
    """Where the next gear of a train can go: every place on a free hole or a free shaft near the placed
    toothed part `meshing_with` (a gear, a worm, a rack) at which `gear` (a gear or a worm, by part number)
    would be in mesh with it - found with the same test that finds the meshes of a finished model, so what
    is listed here will be listed by mechanism() once built. No pitch radii to add up by hand.
    Each place: `on` - the holes / shafts on that line; `gear_centre`, `axis`, and the pose (`at`, `rot`) the
    gear would have; `mesh` - how they mesh and the teeth ("parallel 24:8", "crossed 12:20", "worm 1:24");
    `ratio` - how the new one turns per turn of the placed one; `room: true`, or `no_room` with the parts the
    gear would run into there; `how` - the calls that put it there (an axle through the hole first, unless a
    shaft is there already). Places with room come first, the nearest to the placed gear's own plane before
    those further along the shaft.
    `none` when nothing fits, with `needs`: the distance the two axles must be apart for each pair of tooth
    counts - add a beam with a hole there. Tooth phase is not a concern here: mesh_teeth() seats the teeth.
    A rack for `gear` (3743, 6630 ...): the four ways it can lie against the placed gear - above, below, either
    side - each with its pose, the direction it runs, how far it moves per turn, and what is in the way."""
    try:
        return _j(_sess().gear_places(gear, meshing_with, model or None, limit))
    except KeyError as e:
        return _j(dict(error=str(e)))


@mcp.tool()
def actuator_places(swings: str, actuator: str = "", closed: float = 0.0, stroke: float = 0.0, model: str = "",
                    limit: int = 12, ground: str = "", want_deg: float = 0.0) -> str:
    """Where a linear actuator goes to swing a part: a boom, a tipping bed, a hatch. The part `swings` (an id)
    must be on its pivot already. The actuator is the third side of a triangle - pivot to the hole its body
    turns in, pivot to the hole its piston's end holds, and its own length between the two, which the screw
    changes - and this lists the pairs of FREE holes (and free shafts) along the pivot's direction that it
    fits between, one on what swings and one on the frame, best first: those that use the whole stroke with
    leverage to spare, of them the ones that swing at least `want_deg` (say 45 for a boom that must rise 45
    degrees), then the ones that go in as the model stands, then by swing and leverage together. A shaft that
    turns in the frame or in the swinging part counts as a line of what carries it (the crank's own axle as
    the hinge; an axle through a boom's two beams for the piston's end).
    `actuator`: a part name (61927-f1, 92693c01-f1: both ends are looked for, on the actuator's own holes -
    and for the large one on the ears of its bracket 61904, the usual way to carry it, with a bevel on the
    hinge line driving its input), or the id of one already in the model and hinged at its body end (its
    hinge is kept; the holes on the swinging part its piston's end reaches are listed); or give closed= (LDU
    between its two holes with the piston in) and stroke= yourself.
    Each place: `on_swinging_part` / `on_frame` - the holes on the two lines; `as_drawn` - whether it goes in as
    the model stands (a one-part actuator is drawn with its piston in), or how far the swinging part has to
    be turned first; `swings_deg` - how far the part turns over the stroke, and `from_how_it_is_drawn_deg` where
    that range lies; `pushing_out` - "lifts it" or "lowers it"; `leverage_ldu` - the actuator's lever arm about
    the pivot at either end (under 8 it is marked `weak`); `note` when pivot and holes come into line before
    the piston is out. Nothing is placed: attach the actuator to the pair you choose, then travel() or
    drive() shows the real range, and check() what it runs into."""
    try:
        return _j(_sess().actuator_places(swings, actuator, closed or None, stroke or None, model or None, limit,
                                          ground or None, want_deg))
    except KeyError as e:
        return _j(dict(error=str(e)))


@mcp.tool()
def stop_places(part: str, stop: str = "3004", by: float = 360.0, want: float | None = None,
                onto: list[str] | None = None, near: list[float] | None = None, within: float = 0.0,
                color: str = "16", about: str = "", limit: int = 12, model: str = "", both_ways: bool = False) -> str:
    """Plan an end stop: where would a part put on the model end this motion, and at what point of it? A deck
    that should stand at 90 degrees and no further, a bed that must not tip past 60, a lever that needs a rest.
    The motion drive(part, by) makes is followed as far as it goes now; the seats the part `stop` (a brick, a
    plate, a beam, a pin - default a 1 x 2 brick) has on what stands still near the path of what moves are
    tried one by one, and each that comes into the way is listed with `stops_it_at` - the driver's value at
    which the motion would end there (same units and sign as `by`) - what it is `met_by`, how far that part
    has turned by then, and the seat itself (`at`, `rot`: add_part(stop, at=..., rot=...) puts it exactly
    there; `joins`: what it sits on). want=: the driver's value you want the stop at - the places nearest
    that come first. onto=[ids] names the still parts to look on; near=[x, y, z] / within= another place to
    look (default: around everything the motion sweeps). Nothing is placed. Seats come on the grid of studs
    and holes, so the stops come at the angles the grid gives: take the nearest, or move the seat's carrier.
    both_ways=True: one part that ends the motion both ways (a plate the two arms of a steering meet in
    turn) - the seats that stop +by and -by alike, `stops_it_at` [the negative way, the positive way].
    A stop is met where a drive would be stopped by it (the two 0.9 LDU into each other; what the moving part
    only brushes is no stop), and `stops_it_at` is where travel() then ends. Where no seat of the part named
    reaches (`none`), a longer part of its kind is tried - an axle pin 3 long for a pin, a 1 x 4 brick for a
    brick: `a_longer_part_would` {stop, what, places, nearest: the row nearest `want`}.
    Afterwards travel(part) shows the new range."""
    from . import motion
    try:
        fn = motion.stop_places_both if both_ways else motion.stop_places
        return _j(fn(_sess(), part, stop=stop, by=by, about=about or None, onto=onto, near=near,
                     within=within or None, color=color, want=want, limit=limit, model=model or None))
    except (KeyError, ValueError) as e:
        return _j(dict(error=_msg(e)))


@mcp.tool()
def add_string(name: str, wound_on: str, to: str, over: list[str] | None = None, length: float = 0.0,
               winds: str = "+", falls: int = 1, model: str = "", drum_radius: float = 0.0) -> str:
    """A string: a winch's rope, a crane's hoist line. It is no part in the file - it is noted in the model
    (saved with it) as what it is wound on, what it runs over and what hangs on it, and followed whenever the
    model moves.
    (Every id here may be one inside a placed submodel, written as list_parts() gives it: "p1.p919".)
    `wound_on`: the id of the drum - a reel (61510, 32012), a hose reel, or a bare axle - on a shaft that
    turns; the string winds on its hub (the hub's radius is read off the part: one turn takes in its
    circumference). A part that does not turn is a fixed end.
    `over`: ids of what it runs over on its way, in order (an axle or a bush at a boom's tip, a pulley; "p12:c3"
    names one connector) - the string runs straight from each to the next. `to`: what it carries, one of two
    kinds:
    - a piece of its own, joined to nothing else in the model: a hook, a bucket, a platform (everything
      joined to that part hangs with it). It is put plumb under the last thing the string runs over, as far
      down as it was drawn (one undo step with the string). From then on drive() and travel() move it:
      `strings` in their reply says how far the load rose, how far the drum turned and how much string hangs
      free at the start and the end; a boom that rises takes the string's way with it. A motion stops when
      the load is wound right up against what the string runs over; a load let down onto the table stands
      there and the string goes slack.
    - a part of the model that swings on one free hinge line: a bridge deck, a hatch, a barrier arm. Its
      weight keeps the string taut: wound in, the string lifts it; let out, it goes down until it rests on
      something or hangs plumb (`hangs` in drive()'s reply, with `held_by_string`). The string is tied at
      the top middle of the part named - for a long deck name its far end: "p9:c2" (a connector there) or a
      small part fixed there. A motion stops when the string has pulled the part up against something.
      (On friction pins the part does not hang, and a string cannot move it.)
    - a part that slides on rails: a gate between its posts, a lift's car. It has to be held to the rest by
      shafts in round holes only, all parallel, on two lines or more (axles fixed in it by cross holes and
      running in round holes of the frame, or the other way round). Named here it becomes a body of its own
      (`slides_on` in the reply; without a string two parts on two parallel shafts count as one piece): wound
      in, the string lifts it along its rails; let out, it goes down until it lies on something. `strings`
      in drive()'s reply gives `it_rises_ldu`, `rests_on`, and where the string was taut. On level rails
      nothing brings it back but a second string: two strings from one shaft, wound opposite ways (`winds`
      "+" and "-"), haul a trolley out and back (`it_moves_ldu`).
    `winds`: "+" if a positive `by` of drive() on the drum's own part winds the string in, "-" if it lets it
    out (which it is depends on the side the string leaves the drum: your choice when you wind it; mechanism()
    then says for the crank which sign of `by` winds in). `drum_radius` (LDU): where the string lies on the
    drum, when it is not what the part's shape gives (a reel's hub, the bottom of a pulley's groove, a bare
    axle's 6). `falls`: 2 when the string runs down to the load and
    back up to where it came from (a hook block: half the travel per turn of the drum). `length` (LDU): all
    the string there is - the motion stops when the last of it is off the drum; without it the string is as
    long as it needs to be. As drawn a string is taken to be just taut.
    drive()'s `gravity` counts what the string carries: a crank straight on the drum is run back by the load
    unless a worm, a ratchet or friction holds it. mechanism() lists the strings with what winds each
    (`wound_by`); pictures draw them. What hangs on a string is held by it: check() and review() do not count
    it as a loose piece (`on_strings`), and physics() lets its weight act where it hangs. A string is no
    part, so no collision check sees it: mechanism() says which parts its straight way passes through as it
    is drawn (`runs_through`), drive() which it comes to pass through on the way (`runs_into`) - the ends of
    each stretch, where it lies on what it runs over, are not counted. Not modelled: stretch, a pulley's own
    radius. remove_string(name) takes it out."""
    try:
        return _j(_sess().add_string(name, wound_on, to, over=over, length=length or None, winds=winds,
                                     model=model or None, falls=falls, drum_radius=drum_radius or None))
    except (KeyError, ValueError) as e:
        return _j(dict(error=_msg(e)))


@mcp.tool()
def add_belt(name: str, a: str, b: str, crossed: bool = False, radius_a: float = 0.0, radius_b: float = 0.0,
             model: str = "") -> str:
    """A rubber belt round two pulleys. Like a string it is no part in the file: it is noted in the model
    (saved with it, drawn in the pictures) and couples the two wheels - their rims run at one speed, so `b`
    makes radius_a / radius_b turns for one of `a`, the same way round, or the other way with crossed=True.
    `a`, `b`: the ids of two parts on parallel axles - pulleys (the wedge belt wheel 4185, the large pulley
    3736, a half bush as the small one), or anything round with a groove. Where the belt lies on each is read
    off the part's shape (the bottom of its groove); radius_a / radius_b (LDU) say otherwise.
    The reply gives the radii, the ratio, how far apart the axles are, how long the belt's way round is
    (`belt_length_cm`) and what a rubber band for it measures round when slack (`band_relaxed_cm`: it grips
    stretched by a tenth or so), and `out_of_line` when the two grooves are not in one plane. From then on
    mechanism() lists it among the gear meshes (kind "belt") and drive() / travel() turn what it drives.
    Not modelled: slip - a belt gives the ratio, not the force; what has to hold a load wants gears.
    remove_belt(name) takes it off."""
    try:
        return _j(_sess().add_belt(name, a, b, crossed=crossed, radius_a=radius_a or None, radius_b=radius_b or None,
                                   model=model or None))
    except (KeyError, ValueError) as e:
        return _j(dict(error=_msg(e)))


@mcp.tool()
def remove_belt(name: str, model: str = "") -> str:
    """Take a rubber belt (add_belt) off the model. One undo step."""
    try:
        return _j(_sess().remove_belt(name, model or None))
    except KeyError as e:
        return _j(dict(error=_msg(e)))


@mcp.tool()
def shift(ring: str, toward: str = "", model: str = "") -> str:
    """Put a gearbox's driving ring into a gear, or back into the middle. A driving ring (18947 on its joiner
    18948; the old 6539 on 6538b) turns with its shaft and slides half a stud either way along it: toward a
    gear with a clutch (the 16-tooth 18946, the 20-tooth 35185 / 81346, the 24-tooth 2471; the old 6542) its
    teeth go into that gear, and the gear - which otherwise turns free on the shaft - turns with the shaft.
    `ring`: the ring's id, as mechanism()'s `driving_rings` gives it - "p31.p892" for a ring inside a placed
    submodel, set for the model that places it (a note made in the submodel itself holds wherever it is
    placed, unless the placing model notes otherwise); `toward`: the id of the gear beside it to hold, or ""
    for the middle (it holds neither: neutral). Like a string or a belt this is noted in the model and saved with it; NOTHING in the
    drawing is moved - the ring stays drawn where it is, and mechanism(), drive(), travel() and physics() go by
    the note from then on (mechanism()'s `driving_rings` says where each ring stands). One undo step.
    (To see whether YOUR lever gets the ring there: drive(the lever or the catch's axle, push=True) pushes
    the ring and says the gear it ends in - `shifted`.)
    The reply is the ring's row: what it `can_hold`, where it `stands`, what moves it (`moved_by`: a
    changeover catch near it - a ring nothing reaches cannot be shifted on the built model, whatever is
    noted here). gear_ratios() gives every position at once without noting any."""
    try:
        return _j(_sess().shift(ring, toward, model or None))
    except (KeyError, ValueError) as e:
        return _j(dict(error=_msg(e)))


@mcp.tool()
def gear_ratios(input: str, output: str, rings: list[str] | None = None, hold: list[str] | None = None,
                ground: str = "", model: str = "", rolling: bool = False) -> str:
    """A gearbox's table: what `output` does for one turn of `input` with the driving rings in every
    combination of their positions - each ring in the middle or in one of the gears beside it. Nothing is
    changed or noted. `input`, `output`: the ids of a part on the shaft you turn and of one on the shaft you
    watch (two shafts, not two parts of one). `rings`: only these rings are gone through, the others stay as
    they stand; `hold`: parts held still (the other wheel behind a differential).
    `rolling`=True: the wheels that stand on the table are tied to it, as when the model is pushed along
    (`rolling.wheels` in the reply) - the way to take a wheel as `input` (or as `output`) where a differential
    lies between the wheels and the gearbox: engine turns for one turn of the wheels, in every gear.
    A model with no driving ring has the one row: the train as it stands (a crank's turns for one of a tyre).
    Each row of `table`: `rings` (the gear each ring holds, or "middle") and the `result` -
    "drives" with `turns_per_turn` (and `ratio` as a fraction; negative: the other way round),
    "neutral" (the output is not tied to the input, or stands while it turns; every row neutral: a
    differential lies between - name the shaft before it, or hold the other side),
    "drives" with `actuator` where the output - a boom, a stick, a bucket - is moved by a linear actuator the
    input turns: `turns_per_turn` is then the actuator's screw's and `piston_ldu_per_turn` what its piston
    goes (the other actuators stand as they are: a lead screw is not pushed round by its load),
    "locked" (two ratios held at once: nothing can turn - a gearbox has to keep its lever from this).
    `speeds`: the distinct ratios, slowest first - a four-speed box shows four; `as_it_stands` marks the row of
    the model as it is now. What it does not look at: whether the lever, the catches and the gate can reach a
    combination, or keep from one - only what the gears do in it."""
    try:
        from . import shifting as _shifting
        return _j(_shifting.ratios(_sess(), input, output, model or None, ground or None, rings=rings, hold=hold,
                                   rolling=rolling))
    except (KeyError, ValueError) as e:
        return _j(dict(error=_msg(e)))


@mcp.tool()
def remove_string(name: str, model: str = "") -> str:
    """Take a string (add_string) out of the model. What hung on it stays where it is. One undo step."""
    try:
        return _j(_sess().remove_string(name, model or None))
    except KeyError as e:
        return _j(dict(error=_msg(e)))


@mcp.tool()
def actuator_plan(actuator: str = "", want_deg: float = 45.0, start_deg: list[float] | None = None,
                  closed: float = 0.0, stroke: float = 0.0, limit: int = 12, below_step: float = 0.0) -> str:
    """Before anything is built: the layouts in which a linear actuator swings a part (a boom, a bed) from about
    level - within `start_deg`, default [-5, 10] degrees above level, with its piston in - up by at least
    `want_deg` with its piston out. No model is needed: it is the triangle of actuator_places() laid on the
    stud lattice, the arithmetic a designer otherwise does by a search script before choosing a tower's
    height.
    `actuator`: a part name (61927-f1 - on its own holes, or on the ears of its bracket 61904; 92693c01-f1),
    or closed= and stroke= in LDU.
    Each plan: `hinge_from_the_pivot` - where the hole or axle the actuator's body end turns on stands,
    `forward_ldu` the way the part points when level and `below_ldu` under its pivot;
    `piston_end_along_the_swinging_part_ldu` - how far from the pivot along the part its piston's end sits;
    `swinging_part_deg` - the part's angle above level with the piston in and out; `leverage_ldu` - the
    actuator's lever arm about the pivot at either end (plans with the most leverage where it is least come
    first, the more compact before the larger); `carried_by` - which of the actuator's holes, or its bracket.
    below_step: the steps in which the hinge can stand under the pivot - 20 LDU on a lattice of beams (the
    default), 8 where the pivot stands on a tower of bricks and plates (a plate is 8, a brick 24).
    Then build the pivot and the hinge so, and actuator_places(swings=...) on the model confirms it."""
    try:
        return _j(_sess().actuator_plan(actuator, closed or None, stroke or None, want_deg,
                                        tuple(start_deg) if start_deg else (-5.0, 10.0), limit,
                                        below_step=below_step or None))
    except KeyError as e:
        return _j(dict(error=str(e)))


@mcp.tool()
def sweep(parts: list[str] | None = None, about: str = "", axis: str | list[float] | None = None,
          at: str | list[float] | None = None, toward: str | list[float] | None = None, want: float | None = None,
          inside: list[list[float]] | None = None, slab: list[list[float]] | None = None, model: str = "",
          picture: bool = False, lat: float = 30.0, lon: float = 45.0) -> str:
    """Before a door, a bonnet, a cover or a flap has its hinge: how far would it open about this line, and
    what stands in its way? The leaf is turned about the line while the rest of the model stands still. No
    joint is needed and nothing is changed - travel() can say the same only once the hinge is built, and a
    door hinged at a guess is built three times.
    The leaf: parts=[ids] (a placed submodel's id stands for all its parts), inside=[[x0, y0, z0], [x1, y1, z1]]
    (every part whose origin lies in that box), or slab=[[x0, y0, z0], [x1, y1, z1]] - a box that stands for
    parts not built yet (the door as a board, before any of it exists).
    The line: about="p12:c3" (the line through that hole), or axis="x" | "y" | "z" | [dx, dy, dz] with
    at=[x, y, z] or a connector "p12:c3" (a point on the line).
    toward="up" | "down" | "+x" | "-x" | "+z" | "-z" (or a direction): positive angles are then the ones that
    take the leaf's middle that way. want=: the opening wanted, in degrees.
    Reply: `free` [low, high] - how far the leaf turns either way before it meets something (180 at most);
    `ends`: what it meets there (the leaf's part, the part met); `want`: whether the angle wanted is reached,
    and `in_the_way` - EVERY part between the free end and that angle, each with the angle it is first met
    at and the leaf's part that meets it: the list of what has to go elsewhere; `turns_on`: the joints
    already on the line (`no_hinge_yet` when there are none - hinge_places() lists the lines that have a hole
    of both sides); `held_now_by`: joints off the line that hold the leaf as it stands (with them it does not
    turn at all; the angles are what it does once they are out); `goes_through`: the box round every place
    the leaf is in on its way - what is built there later is in its way. picture=True draws the model with
    the leaf as it stands and at both ends."""
    from . import shape
    return _j(shape.sweep(_sess(), parts, about or None, axis, at, toward, want, inside, slab, model or None,
                          str(_out_dir() / "sweep.png") if picture else None, lat, lon))


@mcp.tool()
def hinge_places(parts: list[str] | None = None, toward: str | list[float] | None = None, want: float | None = None,
                 axis: str | list[float] | None = None, inside: list[list[float]] | None = None,
                 slab: list[list[float]] | None = None, model: str = "", limit: int = 8) -> str:
    """Where a door could hang. Every line that has a hole of the leaf and a hole of what stands still on it
    is tried as the hinge: how far the leaf opens about it and what it ends against. The leaf as in sweep():
    parts=, inside= or slab= (a box for a leaf not built yet - then, and with axis=, lines that so far have a
    hole on one side only are listed too, marked `needs`).
    toward="up" | "+x" | ... : the way the leaf's middle is to go; `opens` is then the degrees it goes that
    way (without it [low, high]). axis="x" | "y" | "z": only lines along that direction.
    Each place: `line` (a point on it, its direction), `opens`, `ends_against` (the leaf's part and the part
    it meets), `leaf_holes` and `body_holes` on the line - a pin through one of each is the hinge - and how
    far the line lies from the leaf's middle. Widest opening first. With want= and toward=:
    `reach_what_is_wanted` counts the lines on which the leaf opens that far; if none does, `says` gives the
    best and what is in its way. Nothing is changed: attach the pin, and travel() confirms."""
    from . import shape
    return _j(shape.hinge_places(_sess(), parts, toward, want, axis, inside, slab, model or None, limit))


@mcp.tool()
def hole_map(part: str, model: str = "", picture: bool = False) -> str:
    """Which hole of a part is which. A panel, a frame, a gearbox housing has holes through its face, holes
    into its edges and holes at an angle - and connectors() gives them as one list of forty lines: a pin
    "into the wrong hole of two at that place" is how panels end up hanging on nothing.
    part: a part number ("64782") - the map is in the part's own axes - or the id of a placed part ("p12"):
    the holes then carry their names in the model ("p12:c7", as attach(to=[...]) takes them) and `as_placed`
    says which way the part's axes point in the model.
    `in_short`: the holes by kind, direction and where they open (so many pin holes along x open at both
    ends, so many axle holes along z in the -z face only...). `maps`: the part seen along each of its axes,
    one cell a stud - ## its material, a number the hole c<number> that runs along that axis there: read a
    hole's place off the picture of the part. `holes`: each hole - what it takes, where its middle is, the
    way it runs, how deep, and where it opens (`blind`: one end only; `set_back`: its mouth lies inside the
    part's box by so much, a pin's head goes in there). `other_connectors`: its studs, pegs, axle ends.
    picture=True draws the part from three sides with each hole's number at its mouth."""
    from . import shape
    return _j(shape.hole_map(_sess(), part, model or None, str(_out_dir() / "hole_map.png") if picture else None))


@mcp.tool()
def strut_places(parts: list[str] | None = None, about: str = "", axis: str | list[float] | None = None,
                 at: str | list[float] | None = None, want: float = 0.0, toward: str | list[float] | None = None,
                 within: float = 8.0, inside: list[list[float]] | None = None, model: str = "", limit: int = 8,
                 place: int | None = None, color: str = "", thin: bool = False) -> str:
    """Hold a panel at a slope. A leaf that hangs on a line of pins - a bonnet pinned at its front edge, a
    windscreen frame on the scuttle, a roof panel, a wing - stands at an angle once a strut holds it: a
    straight beam pinned to a hole of the leaf and a hole of the body, both along the hinge line. Which beam
    between which two holes gives which slope is circle against circle; this lists the ones that come within
    `within` degrees of `want` (degrees from how the leaf stands now; toward="up" | ... says which way is
    positive), nearest first, those that keep the leaf clear of the model before those that do not.
    The leaf and the line as in sweep(): parts= / inside=, about="p12:c3" or axis= with at=.
    Each place: `turn_deg` (the slope it gives), `strut` (the beam: its part number, `strut_holes` long, its
    two pins `holes_apart`), `leaf_hole` and `body_hole` (free pin holes, both along the line and in one
    plane across it), `clear` (false: `leaf_meets` names what the tilted leaf runs into).
    place=<number in the list, from 0>: the leaf is turned to that slope and the strut and its two pins are
    put in - one undo takes all of it back; the reply carries the verdict. thin=True: half-width liftarms
    (2 to 7 holes) instead of beams (2 to 15). `no_hinge_yet`: nothing joins the leaf to the body on the line
    (pin it there first); `held_now_by`: joints off the line that hold it flat - they have to come out
    before it tilts. None found: the body needs a hole along the line nearer the leaf - a beam across, with
    its holes that way - or a wider `within`."""
    from . import shape
    return _j(shape.strut_places(_sess(), parts, about or None, axis, at, want, toward, within, inside, model or None,
                                 limit, place, color or None, thin))


@mcp.tool()
def panels(kind: str = "", long: float | list[float] | None = None, wide: float | list[float] | None = None,
           color: str = "", limit: int = 40) -> str:
    """The Technic panels of the library as a body's designer chooses among them: every panel mould with its
    size in studs (`long`, `wide`, `thick`), how much of that rectangle it fills, which side of the part is
    the smooth skin (in the part's own axes), how far the skin bulges from flat, how many holes run through
    the skin and how many into its edges, its mirror image (the left to a right), how many official sets
    used it - and with color= whether it was ever made in that colour.
    kind: "flat", "curved", "wedge", "fairing", "arch" (a word of what it is); long= / wide=: a number of
    studs or [low, high]. parts_search finds a panel by name; this finds one by the size of the gap.
    cover() goes on from here: an area of the model, and the panels that fill it, posed."""
    from . import shape
    return _j(shape.panels(_sess(), kind or None, long, wide, color or None, limit))


@mcp.tool()
def cover(corners: list, outward: str | list[float] | None = None, color: str = "", kind: str = "", model: str = "",
          limit: int = 6, mount: bool = True, place: int | None = None, pin: str = "2780") -> str:
    """Skin an area of a body: name the area by three or four corners - each [x, y, z] or a connector
    "p12:c3" - the bonnet from the nose to the scuttle, a flank between two wheel arches, a roof. The area may
    slope: it is the plane through the corners. The reply lists the panels that fill it, best first, each
    with the pose that lays its skin on the area facing outward (`at`, `rot`: add_part(part, color, at=at,
    rot=rot) puts it there) - `covers`: the share of the area under the panel; `beyond_the_area`: the share
    of the panel outside it; `side_by_side` where several of one panel fill it (place one, then duplicate).
    outward="up" | "+x" | ... (or a direction): the side the skin faces; left out, away from the model's
    middle. kind= as in panels(); color=: `in_this_colour` says whether the panel exists in it.
    mount=True (as it is): each pose is moved a little so that the panel's holes meet free holes of the body
    face to face (`moved_to_meet_holes`), and `pins_ready` counts the pairs - with `pin_pairs` the two
    holes of each ([the panel's, the body's]). Two pins on one line are a hinge, not a hold
    (`pins_on_one_line`): a third off that line, or strut_places() for a panel that is to stand at a slope.
    `runs_into`: parts the panel would be in at that pose. `in_the_room_of`: where room(keep=True) has
    noted the model's motions, a panel that lies where one of them comes - a wheel at full lock or bump, a
    door on its way open: the motion, the moving part the panel would meet and the driver's value there
    (a pose on the holes that is in a motion's room is passed over for one that is not). Rows with two pins
    ready that are in nothing and in no motion's room come first, `can_be_laid_as_they_lie` counts them.
    Without noted motions what moves is taken as it stands.
    place=<a row's number, from 0>: that panel is laid as the row has it, with a pin (pin="2780", or
    another pin's number) through each of its `pin_pairs` - one step, one undo; the reply is the verdict
    of the panel and its pins, and `next` where fewer than two pins went in or all are on one line. Left
    out, nothing is placed by this call: a panel is not held by lying there. `area` says how the area
    lies (long, wide in studs; which way it faces; its slope) - corners more than 2 LDU out of one plane
    are said."""
    from . import shape
    return _j(shape.cover(_sess(), corners, outward, color or None, kind or None, model or None, limit, mount,
                          place, pin or "2780"))


@mcp.tool()
def room(keep: bool | str = False, motions: list[str] | None = None, forget: list[str] | None = None,
         part: str = "", at: list[float] | None = None, rot: list[float] | None = None, model: str = "",
         budget: float = 240.0, thorough: bool = False) -> str:
    """The room of what moves - a wheel through lock and bump, a door through its swing, a boom through its
    stroke: the space that a body, a cab or a cover built later has to leave free.
    room(keep=True), on the mechanism before anything is built round it: every motion that mechanism()
    finds is taken to its two ends as the model stands and noted in the model with that travel (saved with
    the model). `motions`: each with its `travel` and what ends it; `not_noted`: those that could not be,
    and why; `floor`: for a vehicle the line of its top as it stands, a stud a place along its length, in
    studs above the ground - describe_model(like="car") sets a body's line against it. A motion built
    later (a door on its hinge, a bed on its actuator) is noted by room(keep=True) again; keep="again"
    takes all of them anew. The floor is noted once, on the chassis (`noted_on_parts`): it stays when the
    motions are taken anew on a model that has grown by a quarter since (`floor.kept`), and
    keep="floor" takes that line alone anew, of the model as it stands.
    From then on a placing call's verdict says `in_the_room_of` when the part it placed stands where a
    noted motion comes on its way (the moving part it would meet, the driver's value there), and cover()
    says it of its panels. A part put on what a motion moves goes with it (`goes_with`), and
    `on_its_way_meets` names the standing parts it is into on that way; `ties`: a part joined both to what
    a motion moves and to what stands.
    room(): every noted motion taken through its noted travel in the model as it is now, with contacts -
    `free`, or `in_its_room`: the parts that stand in its way, each with the moving part it meets and from
    where on the way; `stops_short`; `gone`: its parts are no longer in the model; `moves_nothing_now`:
    its part is a bare pin in its holes now (what turned on it was changed for another) - nothing goes
    with it, the row is free, and forget drops the note. `two_at_once`: a part
    that two motions move (a front wheel: steering and spring) taken through the one with the other at
    each of its ends. `wheels`: how far each tyre's top comes up over all its travel (`comes_up_studs`),
    and the box round every place it is in (`goes_through`). motions=["p55"]: only those, by their
    driver's id. A motion on whose moving parts nothing was put or changed since it last went through
    its travel free is not driven again - where its parts go is set against all that stands now;
    thorough=True drives every one (a minute and more on a model of some hundred parts).
    room(part="64782", at=[x, y, z], rot=[9 numbers]): is a part laid there, without placing it, in a
    motion's room? room(forget=["p362"]): drops the note of a motion whose parts were taken out on
    purpose - by its driver's id, or by the motion as it is printed ("p362 turned against p12")."""
    from . import room as _room
    return _j(_room.room(_sess(), model or None, keep, motions, part or None, at, rot, budget, forget, thorough))


@mcp.tool()
def join_holes(a: str, b: str, model: str = "", limit: int = 6, place: int | None = None, color: str = "") -> str:
    """Two holes that do not look the same way - a beam along the car and one across it, a panel's edge hole
    and a frame's, an axle hole at 45 degrees: which single part joins them? a, b: two connectors
    ("p12:c3", "p40:c0") as they stand in the model. `stand` says how: the angle between them, how far their
    lines pass from each other, how far apart their middles are. `parts`: the connectors, cross blocks,
    angle connectors and short beams of the library that have two ends standing exactly so, each tried in
    the model (those that would run into something are left out), most used in official sets first; `how`
    says whether its own pin or axle ends go into the two holes, or its holes lie on them and pins hold it.
    place=<number in the list, from 0> puts it in (color= its colour) and returns the verdict; where its
    holes only lie on the two holes, `next` says to pin it. None: `says` - move one end a hole or half a
    stud, or go by way of a third hole. For two holes that look the same way a pin, an axle or
    beam_between() does it."""
    from . import shape
    return _j(shape.join_holes(_sess(), a, b, model or None, limit, place, color or None))


@mcp.tool()
def actuator_stroke(actuator: str, model: str = "", ground: str = "", budget: float = 60.0) -> str:
    """One linear actuator through its whole stroke, both ways from where it stands: how far its piston goes
    before something ends it, what it moves by how much, what turns it, and whether it holds its load.
    actuator: the id of the actuator (a one-part one), or of its input, its body or its piston.
    `out` / `in`: the turns of its input that way, how far the piston went (`piston_went_ldu`), and what
    `ends` it - "the end of its own stroke" (the whole stroke is used that way), a part met (`meets`: the
    pairs of parts), another slider at its end, or the linkage out of reach: its parts in one line, the dead
    point of the triangle; `not_found` when the seconds of `budget` ran out first. `reach`:
    the part of the stroke that can be gone as the model stands, in LDU out of the stroke - an actuator that
    uses a fifth of its stroke is on the wrong holes (actuator_places() lists better ones); `at_least` where
    a way has no end found: the piston went that far in the time, and how much further is not known.
    `moves`: each body it moves - how many parts, what, and `turned_deg` with the piston in and out
    (`sweep_deg`: the whole swing); `turned_through`: the shafts between a knob or a motor and the screw,
    each with its turns for one turn of the screw and for the whole stroke - how long a hand turns.
    `holds`: `held` true - with the screw standing still the load cannot move against the actuator; false -
    it can: `moves` says how, `why` what lets it (the hinge on a piece that itself moves, a link on one pin
    at each end, the piston in line with the load's pivot) and `how` to make it firm. An actuator is a
    triangle: its two ends and the load's hinge, each on something rigid.
    travel(<the actuator>) gives the two ends alone; drive(<its input>, by=...) one way with pictures."""
    from . import actuate
    return _j(actuate.actuator_stroke(_sess(), actuator, model or None, ground or None, budget))


@mcp.tool()
def mesh_teeth(model: str = "", dry_run: bool = False, keep: list[str] | None = None) -> str:
    """Seat the gears: turn shafts by part of a tooth until every pair of gears - spur gears on parallel axles,
    bevel gears on crossing ones, a gear on a rack (the gear is turned, the rack stays) - has its teeth
    between each other, and every gear on a worm has a tooth in the thread's groove - as it must be when built. A CAD file lets two gears sit tooth on tooth; real ones cannot, so one of the two shafts ends up a
    fraction of a tooth (7.5 degrees for 24 teeth) round from the drawing, and with it everything fixed on
    that shaft: an arm, a claw, a crank. After this the model shows where things really stand - look at it
    when two sides are meant to be symmetric or in time. (A worm's thread is half a lead further along on its
    other side: two gears facing each other across one worm come out half a tooth apart - stagger one of
    them a stud along the worm, or mount one arm differently.)
    Each gear turned takes its whole rigid body round its own axle; a body is turned only if nothing but
    bearings on that axle and gear meshes hold it. `turned`: what was turned, by how much, for which pair.
    `still_tooth_on_tooth`: pairs neither side of which can be turned alone (a linkage holds both, or their
    teeth are set by other gears already - a ring of gears that does not close): something in the design has
    to change. dry_run=True only reports. mechanism() says for each pair how its teeth stand
    (`teeth_as_drawn`). keep=["p12"]: shafts that must stay as they are drawn (a crank you want level, a worm
    at its right angle) - the gears they mesh with are turned instead. A gear with no bearing of its own
    (fixed in a platform or an arm that turns about another axle) is seated by turning that body on its joint."""
    try:
        return _j(_sess().mesh_teeth(model or None, dry_run, keep or ()))
    except KeyError as e:
        return _j(dict(error=str(e)))


@mcp.tool()
def let_hang(model: str = "", dry_run: bool = False) -> str:
    """Let everything that hangs come to rest: a part held by one free joint line and heavier on one side of it
    (a gondola on its axle, a tailgate on plain pins, a hook) is turned about that line to where its weight
    takes it in the model as it stands now - or as near as what it meets allows. drive() does this at every
    step of a motion and mesh_teeth() after it has turned a shaft; call this after posing by hand (turn_joint,
    move_part) or to see how a model would hang as drawn. `hangs`: what swung, by how many degrees, how far
    off plumb it is held and by what. One undo() takes it back; dry_run=True only reports."""
    try:
        return _j(_sess().let_hang(model or None, not dry_run))
    except KeyError as e:
        return _j(dict(error=str(e)))


@mcp.tool()
def mechanism(ground: str = "", model: str = "") -> str:
    """What can move in the model as it stands - worked out from the joints and gear meshes, not from what the
    parts are called. Use it after building anything that should move, and on anything that should NOT.
    `motions`: each independent motion of several bodies (a gear train, a steering linkage, a crank with its
      piston): `drive` names a part and the part it turns against (pass them to drive()), `moves` lists every
      body in it - parts, what they are, and what each does: "turns" about an axis at so many turns per turn of
      the driver (`ratio` when it is a gear ratio, e.g. "-5/3": faster, opposite sense), "swings" (a link's
      uneven turning), "slides" along a direction, "moves" (both at once, like a connecting rod).
    `turns_freely`: single bodies that turn on one joint line and take nothing with them: wheels, rotors,
      flaps, a door on its hinges (`swings_on`: "a hinge" - click hinges and hinge bricks 3830/3831 alike;
      drive(part, by) swings it) - and anything held by a single pin that you meant to be fixed (give it a
      second pin off that line).
    `swivels_on_a_ball`: what sits on a ball joint (a head on its neck, a tail): it turns any way about the
      ball's centre (`at`) - three ways to move, one row. drive(part, by, axis=[x, y, z]) turns it about any
      axis through the ball, travel(part, axis=...) gives how far each way.
    `degrees_of_freedom`: the count of all these (a ball joint counts three). 0 with gears in the model means
      nothing can turn.
    `gear_meshes`: every pair of toothed parts in mesh (gears, worms, racks), with teeth; "jammed" - both on
      one rigid body; "still" - neither can turn as built. For spur gears, bevels and a gear on a worm,
      `teeth_as_drawn` says whether they go between each other or stand tooth on tooth, and `to_mesh` the turn
      that seats them; a worm's row also says which way its `thread` runs, as read off its shape (mesh_teeth() does
      it: a built model has one shaft that far round, with all that is fixed on it). `nearly_meshing`: pairs a
      few LDU off the distance at which they would mesh (8 and 24 teeth mesh at 40 LDU: 1.25 LDU per tooth,
      summed).
    `actuators`: linear actuators (the one-part kind, or body, piston and input placed apart): the input, the
      piston, how far out it stands and of what stroke, the screw's lead per turn and the turns to either end.
      An actuator holds its load like a worm. `cannot_turn` says when one is stuck, and why: geared to a second
      one the other way round (mirror-image gearing: one would go out as the other comes in), or a load that
      cannot move.
    `shafts_in_one_hole`: gear shafts whose bearings reach over less than a stud and a half (they tilt under
      load); a parallel pair's row says under `axles` when its axles are closer or further apart than the teeth
      want (a diagonal pair of holes).
    `differentials`: gears carried round - the bevel in a differential's casing, a planet on its carrier -
      between two gears on one line: the `carrier`, what it `carries`, the two sides it lies `between`, and
      the law that ties the three (`with_the_carrier_held`, `with_one_side_held`, `law`), found by holding
      one and turning another, not from the parts' names; `carrier_turned_by`; `try_it`: the drives that show
      each case. Such a group has two freedoms: the motion listed second has `with_held` - the first one's
      driver is held still in it (one side against the other; drive(part, hold=with_held) follows it).
    `can_slide_out`: shafts nothing stops along their axis. `end_play`: shafts that are stopped both ways, but
      only after some travel - `stopped_within_ldu`, 3.5 to 20: slack in whatever they drive, and a gear on
      one that can go 9 LDU and more leaves its mesh (a crankshaft with no bush at either end; each shaft is
      listed once, by the parts that slide). `slides_between_stops`: shafts with a
      stop of their own and 6 LDU and more of room between two stops - an engine's piston that is an axle
      with a bush either side of a round hole, a rod a cam lifts: each is a body, pushed along by what meets
      it (drive(crank, push=True)) and falling back by its weight; `room_ldu` is how far each way.
      `large_bodies_on_one_line`: two rigid parts of the model, 12 parts and more each, joined on one line
      and by nothing else - a chassis in two halves on a pin or on pins in a row, a cab on one pin: they
      fold about it unless that is a joint the model is meant to have. `assumed`: gears on a shaft nothing holds are
      taken to turn in place. `read_as_on_their_shafts`: gears drawn a little off the line their shaft turns
      about (up to 2.3 LDU: a step of the grid in an official file) - taken as on it; a joint drawn that far
      off counts in the mechanism although check() says it does not hold. A shock absorber or a pneumatic
      cylinder placed as its two parts (the rod and the cylinder, each by itself - in any variant of the
      cylinder) is a strut with its stroke once the rod lies on the cylinder's line: a spring holds a shock
      absorber's arm where it stands, so a suspension is no motion in this list - travel(arm) moves it against
      the spring. `frame`: the rigid body everything else moves against - what stands on the table;
      for a vehicle, what its wheels turn on; else the largest (pass ground=<part id> to name another).
      `not_attached`: assemblies not joined to the frame at all.
    `driving_rings`: a gearbox's rings - what each can hold, where it stands (as drawn, or as shift() noted),
      what moves it. A gear the ring is not in turns free on its shaft: with every ring in the middle a
      gearbox passes nothing on, and this whole reply is for the rings as they stand. gear_ratios() gives the
      table for all positions.
    `held_by_faces`, `racks_on_faces`, `slides_in_a_sleeve`, `carried_along`: what the faces of the parts
      decide where no joint does - each says in its `what` what was taken for granted. `telescopic_shafts`:
      axles in sliding axle holes (77590) - they slide and turn with their sleeve - with how far each can
      still go in and out. `drawn_off_their_holes`: axles or pins that run through another part's hole
      beside its line, further off than a joint allows - no joint is made there (`off_ldu`: by how much),
      so what should turn on them is loose and a motion that needs the hinge ends at once: a file drawn by
      hand; move one of the two onto the other. `held_between_faces`:
      a lot of parts that by its joints alone would slide as one - axles in round holes are all that joins it
      to the rest - and stands against the rest at once, both ways: no motion (it is not in `motions`), but
      nothing fixes it either - `stands_against` names the parts that stop it each way, and a pin or a beam
      across makes the two one piece (a chassis in two halves on its shafts). `not_looked_at`: a
      step of this analysis failed on the model (the tool's fault): what it finds is missing from the reply.
    What it assumes: an axle in a cross hole, a stud in a tube, a bar in a clip and a tyre on its rim do not
    slip; a clicked pin turns but does not slide; a smooth axle in a round hole turns and slides unless its
    neighbours stop it; a motor's or linear actuator's axle hole turns in its housing; a CV joint bends and
    passes the spin on; an axle in a sliding axle hole slides between the hole's ends; a universal joint, a linear actuator or a shock absorber given as one part moves
    inside (the actuator's length is free: its screw is not modelled). A chain or tread drawn link by link
    (tread() lays one) makes the wheels it runs round turn rim for rim; its links stay where they are drawn. A
    string or a rubber belt is no part of the file: note it with add_string() / add_belt() and it is followed
    (`strings`, and belts among the gear meshes). A slider guided only by the faces around it is joined to nothing and no joint moves it,
    but `lies_loose` says how each such piece is held: what it rests on, how far it can go each way before it
    meets something, and so whether it is held all round, a slider with a travel (a drawer, a sliding door), or
    lying loose."""
    try:
        return _j(_sess().mechanism(model or None, ground or None))
    except KeyError as e:
        return _j(dict(error=str(e)))


@mcp.tool()
def drive(part: str, by: float = 360.0, about: str = "", slide: bool = False, hold: list[str] | None = None,
          ground: str = "", stop_at_contact: bool = True, apply: bool = False, picture: bool = False,
          lat: float = 30.0, lon: float = 45.0, model: str = "", clearance: bool = False,
          animation: bool = False, push: bool = False, through_worm: bool = False, watch: list | None = None,
          budget: float = 90.0, axis: list[float] | None = None, picture_at: list[float] | None = None,
          name: str = "", rolling: bool = False) -> str:
    """Turn a part and follow the whole mechanism: `part`'s rigid body is turned by `by` degrees about its joint
    (positive = counter-clockwise about the reported `axis`, which always points up for an upright shaft, else
    toward +x, else toward +z - so the sense can be told beforehand), as a hand would with the frame held, and what
    the joints and gears force along goes with it - through gear trains, chains, closed linkages, cranks and
    pistons, racks, worms, differentials, CV and universal joints. Nothing else moves: a part on a friction
    pin, a clip or a click hinge is carried with what it sits on, but a part that turns freely on an axle
    stays where it is (a wheel when its car is steered still goes round with its knuckle - that is forced).
    slide=True shifts the body `by` LDU along a sliding joint instead. The model is not changed unless
    apply=True.
    Reports, outcome first: `done` and `reached`; `stopped`: where and why it could go no further - `by` two
    parts that meet (stop_at_contact=False passes through and lists `collisions` with the stretch of the
    motion each lasts), a linkage at the end of its reach (`stopped.would_stretch`: the joints that come off
    most a little way further on, with what each is off by where it stops - the loop that is out of reach
    goes through them; joints that are off already where it stops have crept off along the way: two parts
    of the loop are drawn a little out of line), a dead point, an actuator at the end of its travel;
    `came_apart`: joints that no longer hold on the way (a piston leaving its cylinder);
    `through_loose_parts`: small pieces that no joint ties to anything (30 parts at most - check() lists them
    as loose) which the motion ran into and did not stop for: built, such a piece goes with what it sits in or
    is pushed aside - each with where it was first met, in case it is a stop after all; a stop against a
    larger loose assembly says so (`stopped.a_piece_joined_to_nothing`), and one against a part held by a
    flexible axle alone (`stopped.a_piece_on_a_flexible_axle`);
    `teeth_drawn_into_each_other`: gears in mesh whose teeth run into each other on the way as the file draws
    them (tooth on tooth) - the drawing, not a stop: the drive goes through and names them, mesh_teeth() puts
    the drawing right. (Two gears that are not in mesh, or one that swings or slides into another, do stop.)
    Between the poses it looks at, no part goes further than 8 LDU unseen: an arm geared up, the tip of a long
    boom, is stopped by what stands in its path however long the drive.
    `rolling`=True: the model pushed along the table - the wheels that stand on it (tyres upright, level with
    the lowest; `rolling.wheels`) all run on it at one speed. Drive one wheel a turn and every wheel turns, a
    differential between two of them goes round as a whole, and the engine and its pistons do what they do in
    the rolling car (without it, a wheel behind a differential turns alone and the engine makes half the turns).
    An error where no two wheels that can turn stand on the table; `transmission`: links
    that pass their push on badly - one pushing a slider so far off its line or beyond its guides that
    friction jams it (`jam_factor` from 1: it locks; over 0.5: stiff), one nearly in line with the lever it
    turns (a dead point). Then `moves`: for each body what it did - "turns" (total `turned` degrees,
    `turns_per_turn`, `ratio`), "swings" (`between` two angles), "slides" (`between` two positions along
    `along`, LDU), "moves". clearance=True adds the smallest gaps between the moving parts and the rest,
    the pairs that slide face on face, and `no_play_between`: what slides or swings between two still parts
    with no room on either side (a deck as wide as its slot, a carriage between two walls) - drawn it moves,
    built it rubs and may bind (a shaft's bush turning against its bearing is not meant).
    animation=True writes a GIF of the motion (for the person you are designing for: give them its path).
    watch=[[a, b], ...] follows the free space between two parts (or two lists of parts) along the drive:
    `watched` gives it at the start, at the end, and where it is least and most. One id or one connector by
    itself - watch=["p88"] or ["p88:c3"] - is followed as a place: where the part (its box) or that
    connector's centre is at the start and at the end, how far it went, and `studs_above_the_ground` at the
    start, at the end and at its most on the way - the tip of a bucket at full lift, a hook under a jib.
    (Where a part stands now, after apply=True: list_parts(part=<id>) gives `at`, `low`, `high`.)
    A part on a ball joint turns about any axis through the ball: axis=[x, y, z] chooses it (the upright
    without it) - about that axis and no other, wherever the part's weight would rather have it turn; the
    reply's driver says `on_a_ball`. (A gear lever in its gate: lean it into a lane and apply, then drive it
    fore and aft about the level axis across the lane.)
    A body that slides in a guide which is itself carried about (a pole in a turning platform, a piston in a
    swinging cylinder) "moves" as seen from the ground; its row then has `slides_in`: the part it slides
    against, the way, and its `travel` in that guide - the stroke, without posing the model to measure it.
    push=True lets contacts move things: where a moving part runs into something that can itself turn or
    slide (a lever over a cam, a flap, a pawl, a hinged arm - or a rod that stands in a hole: a cam's follower
    is lifted through its hole, though a shaft's slide is otherwise held still as play), that thing gives way
    along its own joint just far enough, and falls back with its weight when let go - `pushed` lists each: by
    which part, from where on the way, how far it swings or slides, where it ends. (The rod needs something on
    it that is not round - the figure it carries - to be a body of its own; a bare axle is part of what it
    sits in.) Without it such a contact is a stop. (Slower: every
    step is checked for contact.)
    A gearbox is shifted this way: a changeover catch (or the foot of a gear lever) in the groove of a driving
    ring pushes the ring along its joiner - the ring alone, half a stud from the middle at most - and
    `shifted` says for each ring how far it was pushed, where it then `stands`, the gear it `holds` (that
    gear `now` turns with the ring's shaft), and whether the ridged joiner's notch took it home or it sprang
    back; a ring left "short of a gear" needs a longer throw. `catches_that_pushed_nothing`: a catch that
    was turned and moved no ring - its blade is not in a groove (how it stands to the nearest ring, and where
    it belongs), or is and has play left. A gear drawn with its solid face to the ring is met, not entered. apply=True leaves the ring drawn in its gear (a ring inside a placed submodel:
    flatten_submodel first), and mechanism(), drive() and gear_ratios() then go by that. Without push the
    catch simply stops at the ring (`stopped.shifts`). `gravity`: the torque (N*mm at the driver; N for a slide) the parts'
    own weight puts on the motion - at the start, the most the hand must overcome and where, and what happens
    if you let go (stays, runs on, falls back, settles near an angle). `tips_over`: the point of the motion
    from which the model's centre of mass is outside the footprint it stands on (a jib swung out too far).
    If it cannot move at all: `locked`, and `would_move_without` - each joint or gear mesh that alone holds it.
    A part on the gear's side of a worm is `locked` too, `held_by_worm`: a worm turns its gear and is never
    turned by it, so what it lifts stays up (through_worm=True shows the motion all the same). A linear
    actuator is a screw: turning its input - or the crank geared to it - sends the piston out by the screw's
    lead (`through_actuator`: turns of the input, `piston_out_ldu` from .. to, of the whole stroke; `also`:
    the other actuators the same motion turns - the second of a pair on one shaft, one whose input rolls on a
    gear you hold), it stops at either end of its travel, and what the piston carries is `locked`,
    `held_by_actuator`, when pushed. An actuator whose input nothing turns in a motion goes along as a rigid
    link, its free knob turning idly with it (the driver's `actuators_held_by_their_screws`).
    What hangs - held to one moving body by one free joint line and heavier on one side of it: a tailgate on
    plain pins, a gondola on its axle, a bucket - goes where its weight takes it at every step, as far as
    what it meets lets it: `hangs` gives for each how far it `swings` against the body it hangs on, where it
    `ends_at`, how far `off_plumb_deg` it is held and what it `rests_against`. (On friction pins it stays as
    it is put and is carried.)
    `through_a_differential`: the drive goes through a differential none of whose three members is held -
    the two sides are shown turning alike, which is one way of sharing it; `otherwise` names the holds that
    show the others. `steering`: for a hand wheel that turns two wheels about upright axes - which way the
    wheels go (seen from above) for which way the hand turns, and whether the car follows the hand.
    `rack_ends`: a pinion come within a tooth of the end of its rack's teeth (the drive ends where it would
    run off them). `blows`: a propeller or fan among what turns - which way its blades send the air when
    turned this way, and the angle they are set at, read off the part's shape (a flat-bladed propeller
    moves no air along its axle and is not listed).
    about: when the part's body has more than one joint line, the part it should turn against (the error lists
    them). hold: parts to keep still (a differential with one wheel held). ground: a part of the body to treat
    as fixed instead of the largest one. To find a mechanism's range, drive it +360 and -360: `stopped.at` are
    its two ends. apply=True leaves the model at the pose reached (one undo step) - this is how to pose a
    linkage, steer the wheels, raise an arm. picture=True draws the start, two poses between and the end side
    by side (camera lat/lon as in render_model), the moving parts in full colour; picture_at=[0, 90, 180, 270]
    draws the poses at those values of the driver instead (a cam's peak at 180 is none of the four).
    `table`: a moving part that goes lower than what the model stands on - by how much, which, and where on
    the way (a crank's handle under the wheels cannot be turned on a table); within a stud of it, how much
    it clears.
    slide=True on a shaft whose slide mechanism() counts as play (`can_slide_out`, `end_play`) moves it all
    the same: how far a follower can be lifted by hand, and what stops it.
    `stopped.gives_way`: what the motion met is a shaft that slides between its stops (mechanism()'s
    `slides_between_stops`) - built, it is pushed along: ask again with push=True.
    A motor fixed in the frame can be named as the part: what is turned is the axle in its output (`motor`
    says which). Parts inside a placed submodel are named as list_parts() gives them ("p1.p919").
    budget: the seconds one call may take (90). When they run out it answers with what it has -
    `time_ran_out` beside `reached`, and `stopped.why` says the time ran out, not the motion - instead of
    leaving you waiting: many turns of the fast end of a gear train are quicker asked of its slow end. The
    mechanism is followed first (three fifths of the time) and the way looked at for contacts after: where
    the looking ran out, `done` is as far as it was looked at and `stopped.followed_to` how far the mechanism
    itself went - nothing is known of contacts between the two."""
    try:
        s = _sess()
        pic = gif = None
        # (name=: the file's name, for a picture or an animation you want to find again; else numbered)
        stem_ = (name.rsplit(".", 1)[0] if name else "")
        if picture or picture_at:
            pic = _out_dir() / (f"{stem_}.png" if stem_ else f"drive_{part.replace('.', '_')}_{len(os.listdir(_out_dir()))}.png")
        if animation:
            gif = _out_dir() / (f"{stem_}.gif" if stem_ else f"drive_{part.replace('.', '_')}_{len(os.listdir(_out_dir()))}.gif")
        return _j(s.drive(part, by, about=about or None, slide=slide, hold=hold, ground=ground or None,
                          model=model or None, stop_at_contact=stop_at_contact, apply=apply, picture=pic,
                          lat=lat, lon=lon, clearance=clearance, animation=gif, push=push,
                          through_worm=through_worm, watch=watch, budget=budget, axis=axis, picture_at=picture_at,
                          rolling=rolling))
    except KeyError as e:
        return _j(dict(error=str(e)))


@mcp.tool()
def open_viewer(port: int = 8766) -> str:
    """The same page as open_studio() (use that): brickcad has one page, where the person sees the model and
    edits it by hand."""
    return open_studio(port)


@mcp.tool()
def open_studio(port: int = 8766) -> str:
    """brickcad's interface for the person: brickcad studio, a web page with this model on a desk, drawn
    photo-real (in real time; path traced when the view is still, once the person turns path tracing on), its
    building replayed part by part - every part from the
    desk to its place, along the way it really goes in - and its mechanisms set going (cranks, gear trains,
    strings). Open it whenever the person asks to see the model or for the interface - also before the first
    part: the page follows this session live, so they watch you build. Give the person the url it returns: each
    agent's studio has a port of its own (8766, or the next free one when another agent's studio has that), and
    the page names the folder you work in. They can pick
    parts there (studio_selection() says which) and edit the model by hand - move, turn, recolour, delete,
    add parts on seats, undo: changes(since=rev) says what they changed."""
    st = _S.get("studio")
    if st is None or (getattr(st, "thread", None) is not None and not st.thread.is_alive()):
        # (none yet - or its server has stopped: a new one, not the url of a page that is gone)
        from .studio.server import Studio
        _S["studio"] = Studio(port=port, shared=True)
        url = _S["studio"].start(background=True)
    else:
        url = f"http://127.0.0.1:{st.port}/"
    return _j(dict(url=url, model=_sess().main,
                   note="the page follows this session: every change you make shows there within a second"))


@mcp.tool()
def studio_selection() -> str:
    """The parts the person has picked in brickcad studio (open_studio), most recent pick: their ids, what
    each is, and the revision of the model they were picked in. "This part", "these two" in what the person
    says mean these. A submodel picked whole comes as {id, submodel, parts}; when the page shows a submodel by
    itself, `model` names it and the ids are that submodel's (pass model= to the tools)."""
    st = _S.get("studio")
    if st is None:
        return _j(dict(ids=[], note="no studio open: open_studio() first"))
    sel = dict(st.selection)
    s = _sess()
    rows = []
    # (the page may show a submodel by itself: the ids are then that submodel's)
    shown = sel.get("model") if sel.get("model") in s.models else s.main
    insts, owners = s._instances_of(shown)
    at = {o: k for k, o in enumerate(owners)}
    for i in sel.get("ids", [])[:40]:
        k = at.get(i)
        if k is None:
            sub = next((r for r in s.models[shown].refs if r.id == i), None)
            if sub is not None and sub.name in s.models:
                # a whole submodel, as placed
                rows.append(dict(id=i, submodel=sub.name, parts=sum(o.split(".")[0] == i for o in owners)))
            else:
                rows.append(dict(id=i, gone="no such part in the model now"))
            continue
        ins = insts[k]
        f = s.doc().scope.file(ins.part)
        rows.append(dict(id=i, part=ins.part.removesuffix(".dat"), title=(f.title if f else "").lstrip("~=_ "),
                         colour=s.lib.colours.name(ins.color),
                         **({"in_submodel": i.split(".")[0]} if "." in i else {})))
    out = dict(ids=sel.get("ids", []), parts=rows, picked_in_rev=sel.get("rev"), rev_now=s.rev,
               **({"model": shown} if shown != s.main else {}))
    if sel.get("rev") is not None and sel.get("rev") != s.rev:
        out["note"] = "the model has changed since they were picked: the ids may name parts that moved or went"
    return _j(out)


@mcp.tool()
def make_instructions(out_dir: str = "", views: dict | None = None, lat: float = 30.0, lon: float = 45.0,
                      dry_run: bool = False) -> str:
    """Building instructions: a picture per step (new parts highlighted, parts callout), submodels first;
    writes index.html and instructions.pdf (and NNN.png, one per page; the pages of an earlier run in the same
    folder are cleared first). lat/lon: the camera for the whole booklet, as in render_model. A step whose new
    parts all go on underneath what is there (legs under a hull, wheels under a chassis) is drawn from below
    by itself - `seen_from_below` lists those pages. views={"7": [-25, 135], "pilot.ldr:2": [10, 0]}: a
    camera of your own for single pages, by page number or by "model:step" (the step as list_parts and
    set_step number it; the pages number their steps without the empty ones) - when a figure stands in front
    of what a step adds, look from the other side; where it hides new parts that one of the booklet's own
    sides shows, that side is drawn (`view_given_not_used`). (A page's number moves when steps are added
    before it; "model:step" stays with its step.) A model with named poses (keep_pose) gets a page for each
    after its last step (`pose_pages`). A model with strings (add_string) gets one more page: the strings
    drawn in red, and for each where it runs and how long it has to be (`strings_page`) - rubber belts
    (add_belt) are on that page too, with the size of band each takes. Each page looks at
    the model as far as it is built. `steps_json`: a file listing what every page adds (count, part,
    colour) - the same is written in words under each heading of index.html. A page whose new parts would
    be hidden behind what is already built is drawn from the side that shows them
    (`camera_moved_to_show_the_new_parts`: those pages); `new_parts_hidden`: parts no side tried could show
    on the page that adds them (`pages`: page -> ids, `steps`: page -> "model:step", `in_front`: page -> the
    parts that hide them, {id, part, step, lines_stopped}, most first) - put them in a step before those,
    or give that page a camera (views=): no camera shows what is shut inside. A sticker whose page's camera
    cannot see it (turned away, or behind what is built) is drawn straight on in a box in a corner of that
    page, its part named (`stickers_shown_in_a_box`: page -> sticker ids).
    dry_run=True draws and writes nothing: the pages are gone through as for the booklet - each camera chosen,
    its new parts looked for - and the same is said (`new_parts_hidden`, the cameras moved), in seconds where
    the booklet takes minutes: look after each change of the steps, draw the booklet once they are right."""
    from .session import instructions
    d = out_dir or str(_out_dir() / "instructions")
    return _j(instructions(_sess(), d, lat=lat, lon=lon, views=views, check_only=bool(dry_run)))


@mcp.tool()
def set_design_properties(title: str | None = None, logo: str | None = None,
                          intended_age: str | None = None, set_number: str | None = None,
                          photo: str | None = None, background: str | None = None,
                          photo_role: str | None = None, photo_filter: str | None = None,
                          pieces: str | int | None = None, theme: str | None = None,
                          box_size: str | None = None,
                          custom_text: list | None = None,
                          custom_graphic: list | None = None,
                          model: str = "") -> str:
    """Set the design-document properties used by covers and boxes (make_cover, make_box, make_instructions,
    make_package): `title`, `logo` (a PNG/JPEG/WebP/SVG file, relative to the model file or the output
    folder), `intended_age` ("8+"), `set_number` ("10300"), `pieces` (piece count shown; omitted computes it
    from the BOM), `theme` (e.g. "CITY", printed beside the logo), `box_size` ("380x260x70" mm; omitted
    derives it from the piece count and the model's bounding box), `photo` (a PNG/JPEG/WebP photo), `background`
    (theme name, `photo:<name>` or `auto`), `photo_role` (`background` or `scene`), `photo_filter`, and the
    repeatable custom overlays `custom_text` / `custom_graphic`: lists of dicts (or strings for text) with
    `text`/`path`, `where` (`cover`|`box`|`both`), `panel` (`front`|`side`|`top`|`back`), `x`, `y`, `align`,
    `size`, `font` (`sans`, `serif`, `mono`, `artistic`, `formal`, `playful`, or a .ttf/.otf/.ttc path),
    `color`, `background` (scrim|plate|none|colour), `opacity`. Kept in the model file as
    0 !BRICKCAD comment lines and saved with it; one undo step. Empty string clears a property; an argument
    left out is unchanged; `[]` clears a custom list. With no arguments, lists the properties as they stand."""
    s = _sess()
    kw = {}
    for k, v in (("title", title), ("logo", logo), ("intended_age", intended_age), ("set_number", set_number),
                 ("photo", photo), ("background", background), ("photo_role", photo_role),
                 ("photo_filter", photo_filter), ("pieces", pieces), ("theme", theme),
                 ("box_size", box_size), ("custom_text", custom_text), ("custom_graphic", custom_graphic)):
        if v is not None:
            kw[k] = v
    if not kw:
        return _j(dict(properties=s.properties(model or None), changed=[], rev=s.rev))
    return _j(s.set_properties(model=model or None, **kw))


@mcp.tool()
def make_cover(out_path: str = "", name: str = "cover", dpi: int = 300, page: str = "a4",
               title: str | None = None, logo: str | None = None,
               intended_age: str | None = None, set_number: str | None = None,
               pieces: str | int | None = None, background: str | None = None,
               photo: str | None = None,
               photo_role: str | None = None, photo_filter: str | None = None,
               focus: list[float] | str | None = None,
               custom_text: list | None = None, custom_graphic: list | None = None,
               pdf: bool = True,
               lat: float = 30.0, lon: float = 45.0, model: str = "") -> str:
    """Draw a LEGO-style box cover as a PNG (A4 portrait, 300 DPI by default): the model rendered on a cream
    card, with the title, a custom logo (or the brickcad wordmark), an age badge and a set-number badge, in a
    palette chosen for the background. The details come from the model's design properties
    (set_design_properties): title, logo, intended_age, set_number, photo, background, photo_role,
    photo_filter - a value given here overrides the property, and "" hides/clears it. `background` picks the
    page graphic: a theme name (`navy`, `sunset`, `ocean`, `meadow`, `dawn`, `mesh`, `brand-duotone`,
    `studs`, `brickwork`, `confetti`, `halftone`, `stripes`, `colour-blocks`, `studio`, `sky`, `night`,
    `bokeh`, `workbench`, `sand`), `photo:<name>` for a bundled CC0 photo (`sky`, `meadow`, `sand`,
    `workbench`, `night`, `studio`), or `auto` (a gradient tinted from the model's part colours). `photo` is
    a photo file used in `photo_role`: `background` (page backdrop, simplified by `photo_filter`, default
    `auto`) or `scene` (a photo of the finished build replaces the rendered model in the card, default
    filter `none`). `focus` anchors the photo crop: `"auto"`, or [x, y] in 0..1 (default centre). The cover
    is also written as cover.png and the first page of make_instructions' PDF. Returns the path, size, dpi,
    the title/logo/background used, the palette, readability ratios and the design properties read."""
    s = _sess()
    if out_path:
        p = Path(out_path).expanduser()
        if not p.is_absolute():
            p = _out_dir() / p
    else:
        p = _out_dir() / (name if str(name).lower().endswith(".png") else f"{name}.png")
    from .cover import make_cover as _cover
    return _j(_cover(s, p, model=model or None, title=title, logo=logo, intended_age=intended_age,
                     set_number=set_number, pieces=pieces, dpi=int(dpi), page=page, lat=lat, lon=lon,
                     background=background, photo=photo, photo_role=photo_role,
                     photo_filter=photo_filter, focus=focus, custom_text=custom_text,
                     custom_graphic=custom_graphic, pdf=pdf))


@mcp.tool()
def make_box(out_path: str = "", name: str = "box", format: str = "box", size: str | None = None,
             dpi: int = 300, title: str | None = None, logo: str | None = None,
             intended_age: str | None = None, set_number: str | None = None, theme: str | None = None,
             pieces: str | int | None = None, background: str | None = None,
             photo: str | None = None, photo_role: str | None = None, photo_filter: str | None = None,
             focus: list[float] | str | None = None, custom_text: list | None = None,
             custom_graphic: list | None = None, preview: bool = True,
             tile: str | None = None, tile_margin_mm: float = 10.0,
             tile_overlap_mm: float = 15.0, pack_factor: float = 1.5,
             lat: float = 30.0, lon: float = 45.0, model: str = "") -> str:
    """Draw a LEGO-style set box or gusseted paper bag: the net PNG, a vector CMYK artwork PDF, a vector
    cut/fold dieline (PDF + SVG), a 3-D preview and optionally tiled A4 sheets for a home printer.

    format: `box` (straight tuck-end carton) or `bag` (gusseted paper bag, folded and glued from one sheet).
    size: `WxHxD` in mm, `small|medium|large|xl`, or omitted (piece-count tiers, clamped by the model's
    bounding box volume and dimensions). `pieces` overrides the computed count. Front layout follows a set
    box: logo and theme top-left, age and set number mid-left, title and piece count bottom-left.
    `background`, `photo`, `photo_role`, `photo_filter`, `focus`, `title`, `logo`, `intended_age`,
    `set_number`, `theme`, `custom_text`, `custom_graphic` work as in make_cover (custom `where=box` items).
    `tile="a4"` (or `"letter"`, `"a3"`, `"WxH"`) writes a multi-page true-size PDF that packs whole panels
    per page, splitting a face only when it is too big and adding glue-fold tabs along split seams.
    Returns the paths, box dimensions/source, warnings, piece count and palette."""
    s = _sess()
    if out_path:
        p = Path(out_path).expanduser()
        if not p.is_absolute():
            p = _out_dir() / p
    else:
        nm = name if str(name).lower().endswith(".png") else f"{name}.png"
        p = _out_dir() / nm
    from .box import make_box as _box
    return _j(_box(s, p, model=model or None, format=format, size=size, dpi=int(dpi), title=title,
                   logo=logo, intended_age=intended_age, set_number=set_number, theme=theme,
                   pieces=pieces, background=background, photo=photo, photo_role=photo_role,
                   photo_filter=photo_filter, focus=focus, custom_text=custom_text,
                   custom_graphic=custom_graphic, preview=preview, tile=tile,
                   tile_margin_mm=tile_margin_mm, tile_overlap_mm=tile_overlap_mm,
                   pack_factor=pack_factor, lat=lat, lon=lon))


@mcp.tool()
def make_package(name: str = "", out_dir: str = "", zip: bool = True, format: str = "box",
                 tile: str | None = None, dpi: int = 300, box_size: str | None = None,
                 title: str | None = None, logo: str | None = None, intended_age: str | None = None,
                 set_number: str | None = None, theme: str | None = None,
                 pieces: str | int | None = None, background: str | None = None,
                 photo: str | None = None, photo_role: str | None = None, photo_filter: str | None = None,
                 focus: list[float] | str | None = None, custom_text: list | None = None,
                 custom_graphic: list | None = None, preview: bool = True,
                 model: str = "") -> str:
    """Package a model: `<name>.mpd`, render, manual cover (PNG + vector PDF), instructions (HTML, PDF and
    print-ready CMYK PDF), box or bag artwork (CMYK art PDF, dieline PDF/SVG, net PNG, 3-D preview, optional
    tiled A4 print PDF), parts CSV, BrickLink wanted list, sticker sheet PDF, README and a ZIP of the folder.
    Writes to `out_dir` (default the output folder) or `out_dir/<name>`. format: `box` or `bag`. Returns the
    manifest of files, box dimensions, piece count and warnings."""
    s = _sess()
    from . import package as _pkg
    base = Path(out_dir).expanduser() if out_dir else _out_dir()
    if not base.is_absolute():
        base = _out_dir() / base
    nm = name or (Path(str(s.path)).stem if getattr(s, "path", None) else Path(str(s.main)).stem)
    res = _pkg.make_package(s, out_dir=str(base), name=nm, zip=bool(zip), box_format=format,
                            tile=tile, dpi=int(dpi), size=box_size, title=title, logo=logo,
                            intended_age=intended_age, set_number=set_number, theme=theme,
                            pieces=pieces, background=background, photo=photo,
                            photo_role=photo_role, photo_filter=photo_filter, focus=focus,
                            custom_text=custom_text, custom_graphic=custom_graphic,
                            preview=preview, model=model or None)
    return _j(res)


@mcp.tool()
def bom(export: str = "", compare_to: str = "", model: str = "", offset: int = 0) -> str:
    """Bill of materials: part, colour, count. export="csv" or "bricklink" also writes a file (path returned;
    the BrickLink one is a wanted-list XML). compare_to=<parts list CSV> (Rebrickable columns part, color,
    quantity, spare) lists every line where the model has more or fewer than the set (spares left out; mould
    and print variants count as the same part) - a quick check for a part taken for a look-alike.
    compare_to=<a model file: .mpd, .ldr, .io> - the model this one was made from - lists what this one has
    more of (`added`, `n_added`) and fewer of (`taken_out`), by part and colour: the parts to add to the
    other's to build this one (a part taken out in one place and put back in another is neither). Counted as
    the list itself counts: a bent hose or flexible axle (flex()) is the one part it stands for.
    Submodels still in the file that nothing places are counted, and named under
    `in_submodels_placed_nowhere` with `total_placed`, the count without them.
    `strings`: the lengths of string the model needs beside its parts (add_string: they are no parts of the
    file), in centimetres, with three turns on the drum.
    model="<submodel>": the parts of that submodel alone (and of the submodels it places) - a storey's, a
    vehicle's - with the same colour check and export; strings, belts and submodels placed nowhere are the
    whole model's, not said.
    `parts` holds 200 lots at most, the biggest first: past that `parts_cut` says so, and offset=200 gives the
    next 200 (export="csv" writes them all)."""
    s = _sess()
    if compare_to:
        return _j(s.bom_compare(compare_to))
    try:
        rows = s.bom(model or None)
    except KeyError as e:
        return _j(dict(error=_msg(e)))
    audit = _colour_audit(s, rows)
    odd = {(x["part"], x["colour"]) for x in audit.get("not_made_in_this_colour", {}).get("lots", [])}
    unknown = set(audit.get("colours_unknown", []))
    # (a part asked for under an old number went in under its number of today: the row says both, so that the
    # list can be read beside the calls that made the model)
    old_ = {}
    for was_, now_ in getattr(s, "renumbered", {}).items():
        old_.setdefault(str(now_).removesuffix(".dat"), []).append(str(was_).removesuffix(".dat"))
    for r in rows:
        if old_.get(str(r["part"]).removesuffix(".dat")):
            r["asked_for_as"] = sorted(old_[str(r["part"]).removesuffix(".dat")])
        if not r["part"].endswith((".ldr", ".mpd")) and not r.get("print_yourself"):
            # every row says it: True - some set has had the part in this colour; False - none has; None -
            # no inventory lists the part at all
            r["made_in_this_colour"] = None if r["part"] in unknown else (r["part"], r["colour"]) not in odd
    own_ = [r for r in rows if r.get("print_yourself")]
    n_own = sum(r["count"] for r in own_)
    total = sum(r["count"] for r in rows)
    off_ = max(int(offset or 0), 0)
    # (said before the rows, with what the rows shown add up to: a town square's designer summed the 200 rows
    # and wrote 8,514 parts where the model had 8,982 - round 33)
    cut_ = {} if not (off_ or len(rows) > 200) else dict(parts_cut=dict(
        shown=[off_, min(off_ + 200, len(rows))], lots=len(rows),
        parts_in_these_rows=sum(r["count"] for r in rows[off_:off_ + 200]),
        what=(f"`parts` holds lots {off_ + 1} to {min(off_ + 200, len(rows))} of {len(rows)}, the biggest first" +
              (f": bom(offset={off_ + 200}) gives the next" if off_ + 200 < len(rows) else "") +
              f"; `total` ({total}) counts them all; export='csv' writes them all")))
    out = dict(**cut_, parts=rows[off_:off_ + 200], total=total,
               # (a garage's designer read 1357 parts in check() and 1359 here, and wrote both: two were stickers)
               **({"parts_without_stickers": total - n_own} if own_ else {}), lots=len(rows),
               colours_checked=f"{sum(1 for r in rows if r.get('made_in_this_colour'))} of {len(rows)} lots exist in "
                               f"their colour; {len(odd)} do not; {len(unknown)} unknown")
    # (a castle of 206 lots: the six smallest were not in `parts`, and its designer counted them missing - round
    # 31: `parts_cut`, above)
    out["not_made_in_this_colour"] = dict(lots=[])          # always there: empty when every lot exists
    out.update(audit)
    if own_:
        out["stickers_to_print"] = dict(lots=len(own_), copies=n_own,
                                        what="stickers brickcad drew (rows marked print_yourself): no shop has "
                                             "them - sticker_sheet() lays them out at their true size to print on "
                                             "sticker paper; they are left out of the BrickLink list. `total` counts "
                                             "them; `parts_without_stickers` is the count check() and review() give")
    if model:
        out["model"] = s._model_name(model)
    left = s.unplaced() if not model else {}
    if left:
        # (counted, as a subassembly waiting for its step is - but said: after the placings of a submodel were
        # removed its definition is still in the file, and the list was 45 parts longer than the model)
        out["in_submodels_placed_nowhere"] = dict(
            parts=sum(left.values()), submodels=left, total_placed=out["total"] - sum(left.values()),
            what="counted above: these submodels are in the file but nothing places them - a subassembly waiting "
                 "for its step, or what is left of one whose placings were removed. total_placed is the model "
                 "without them; remove_submodel(name) deletes one from the file")
    try:
        # strings are no parts of the file: what each needs is said here (as drawn, with three turns on its drum)
        strs_ = []
        for st_ in (s.strings() if not model else []):
            if "error" in st_:
                continue
            ldu_ = st_.get("length_ldu") or (st_["from_drum_to_the_last_guide_ldu"] + st_["hangs_free_ldu"] * st_.get("falls", 1)
                                             + 3 * st_.get("per_turn_of_the_drum_ldu", 0.0))
            strs_.append(dict(string=st_["name"], needs_cm=round(ldu_ * 0.04 + 1.0, 0),
                              runs=f"from {st_['wound_on']}" + (f" over {', '.join(st_['runs_over'])}" if st_.get("runs_over") else "") +
                                   f" to {st_.get('carries') or st_.get('holds')}"))
        if strs_:
            out["strings"] = dict(rows=strs_, what="lengths of string to add to the parts (not parts of the file): "
                                                   "LEGO string or any thin cord, tied at its two ends")
        from . import motion as _motion
        belts_ = [dict(belt=b_["name"], round=b_["round"], length_cm=b_["belt_length_cm"],
                       band_relaxed_cm=b_["band_relaxed_cm"])
                  for b_ in (_motion.belts(s) if not model else []) if "error" not in b_]
        if belts_:
            out["belts"] = dict(rows=belts_, what="rubber belts to add to the parts (not parts of the file): the "
                                                  "length is the belt's whole way round, unstretched or a little less")
    except Exception:
        pass
    if export == "csv":
        from .export import bom_csv
        p = _out_dir() / "bom.csv"; p.write_text(bom_csv(s, model or None)); out["file"] = str(p)
    elif export == "bricklink":
        from .export import bricklink_xml
        xml, missing = bricklink_xml(s, model or None)
        p = _out_dir() / "bricklink.xml"; p.write_text(xml); out["file"] = str(p); out["unmapped"] = missing
    return _j(out)


def _colour_audit(s, rows) -> dict:
    """Part and colour pairs no set inventory has: the model could not be bought as designed."""
    if "cat" not in _S:
        _S["cat"] = Catalog(s.lib)
    cat = _S["cat"]
    odd, unknown = [], []
    for r in rows:
        if r["part"].endswith((".ldr", ".mpd")) or r["color"] in (16, 24) or r.get("print_yourself"):
            continue
        made = cat.colours_of(r["part"])
        if not made:
            # (a figure's own torso, arms and hips are in the inventories only as printed or assembled
            # elements: not knowing their plain colours is no finding about the model)
            if "minifig" not in str(r.get("title", "")).lower():
                unknown.append(r["part"])
        elif r["color"] not in made:
            best = sorted(made.items(), key=lambda kv: -kv[1])[:5]
            odd.append(dict(part=r["part"], colour=r["colour"], count=r["count"], title=r["title"][:50],
                            comes_in=[s.lib.colours.name(c) for c, _ in best]))
    out = {}
    if odd:
        out["not_made_in_this_colour"] = dict(
            what=f"no set inventory ({cat.colour_source}) has these parts in these colours; `comes_in` are "
                 f"each part's commonest colours",
            lots=odd[:60])
    if unknown:
        out["colours_unknown"] = sorted(set(unknown))[:40]
    return out


JOIN_PINS = {"2780", "3673", "4459", "6558"}    # Technic pins: the join to the next plot


def _past_the_base(s, mname: str, only=None, extent=None) -> dict | None:
    """The parts that reach past the base a scene stands on - the plates 8 x 8 studs or bigger whose undersides
    are the model's lowest - by how far and on which side; None when there is no such base or nothing reaches
    past it. only: just these ids (and the parts in them: a dotted id's own parts, however deep). extent: (x0, x1,
    z0, z1) in LDU to hold them to instead of the base - the plot the model is built within (reserve(mine=True))."""
    from .scene import _base_extent
    ext = extent if extent is not None else _base_extent(s, mname)
    if ext is None:
        return None
    bx0, bx1, bz0, bz1 = ext
    from .scene import _base_mask
    insts, owners, lo, hi = s._boxes(mname)
    ok = np.isfinite(lo).all(1) & np.isfinite(hi).all(1)
    base = _base_mask(lo, hi)
    if base is None:
        return None
    # (half an LDU: a pine 1.7 LDU over the edge made a castle 64.1 studs deep, and its review named nothing past
    # the base - round 31)
    with np.errstate(invalid="ignore"):
        sides = np.stack([bx0 - lo[:, 0], hi[:, 0] - bx1, bz0 - lo[:, 2], hi[:, 2] - bz1], 1)
        cand = ok & ~base & (sides > 0.5).any(1)
    ks = np.nonzero(cand)[0]
    # a Technic pin half out of a side wall's hole, a stud or less past the edge, is the join to the building next
    # door (the modular buildings' 3700 and 2780): meant, not a fault (a bakery's review made it its only
    # must_fix, and there was no way to say it was meant; round 37)
    ks = [k for k in ks if not (insts[k].part.removesuffix(".dat") in JOIN_PINS and float(sides[k].max()) <= 21.0)]
    if only:
        only_ = {str(x) for x in only}
        heads_ = {x.split(".")[0] for x in only_}
        keep_ = []
        for k in ks:
            o_ = owners[k] or ""
            if o_.partition(".")[0] not in heads_:
                continue
            ps_ = o_.split(".")
            if any(".".join(ps_[:j_]) in only_ for j_ in range(1, len(ps_) + 1)):
                keep_.append(k)
        ks = keep_
    rows = []
    names_ = ("-x", "+x", "-z", "+z")
    for k in ks:
        far = {sd: float(v) for sd, v in zip(names_, sides[k]) if v > 0.5}
        rows.append((max(far.values()), owners[k] or f"#{k}", insts[k].part.removesuffix(".dat"),
                     {sd: round(v / 20.0, 2) for sd, v in far.items()}))
    if not rows:
        return None
    rows.sort(key=lambda r_: -r_[0])
    out = dict(n=len(rows), what=f"{len(rows)} part{'s' if len(rows) != 1 else ''} reach past the "
                    f"{'plot' if extent is not None else 'base'} "
                    f"({round((bx1 - bx0) / 20.0, 1):g} x {round((bz1 - bz0) / 20.0, 1):g} studs)",
               parts=[dict(id=i_, part=p_, past_studs=d_) for _, i_, p_, d_ in rows[:12]],
               how="move them in (move_part), turn them, or take a smaller one - plants and leaves spread "
                   "past their stud")
    if len(rows) > 12:
        # every one, by where it is placed and the side it reaches past (the street block's review said "205
        # parts reach past the base" and listed 12 of them - round 32)
        grp: dict = {}
        for d_, i_, p_, far_ in rows:
            head = i_.split(".")[0]
            for sd, v in far_.items():
                g_ = grp.setdefault((head, sd), dict(placed=head, side=sd, n=0, most_studs=0.0, ids=[]))
                g_["n"] += 1
                g_["most_studs"] = max(g_["most_studs"], v)
                g_["ids"].append(i_)
        by_ = sorted(grp.values(), key=lambda g_: (-g_["n"], -g_["most_studs"]))
        for g_ in by_:
            try:
                g_["what"] = str(s.find(g_["placed"], mname).name).removesuffix(".dat")
            except Exception:
                pass
        out["by_where"] = by_[:20]
        out["all_ids"] = [i_ for _, i_, _, _ in rows][:400]
    return out


@mcp.tool()
def review(model: str = "", like: str = "") -> str:
    """The whole model looked over in one call - run it before you call a design finished, and after every
    round of fixes. `must_fix`: what makes it unbuildable or broken (loose pieces, collisions, joints off,
    it falls over, something that comes apart under its own weight, a shaft its weight slides out of its holes,
    gears that are jammed). `look_at`: what is often a mistake but may be meant (something hanging on one pin
    that can swing, a shaft nothing stops from sliding out, a shaft that slides more than a stud before
    something stops it, what a 15 degree tilt slides out or rolls away - a car left on a street, not marked
    loose on purpose - gears a little too far apart to mesh, a structure a
    light touch opens, a part in a colour it never came in, a part that cannot be put in after what was built
    before it). `facts`: parts, size in studs and centimetres, weight, whether it stands, its `sturdiness`
    (grade, the least safety, push and tilt, and in a line what slides: sturdiness() has the places), what
    moves (one line per motion: use mechanism() and drive() for the detail). A clean review does not say the
    model looks right or does what was asked: look at renders, and drive every mechanism through its range.
    A model opened from a file: `must_fix` lists every fault as ever, each told as new or as one the file had
    already ("already_there", see check; the new ones first), and `since_the_file` counts both - `new` empty:
    nothing was broken since.
    like="modular" | "architecture" | "landmark" | "ideas" (a display model), or a theme's family ("city",
    "technic", "speed_champions", "star_wars", "train", "botanicals"): `style` sets the model against the official
    sets of that family, as describe_model(like=) does, and the measures that lie outside what
    any of those sets does are one more entry of `look_at`. like="car": the body of a Technic car against 12
    official ones, the wheel as the unit, with the line of its top (describe_model has the measures).
    Parts that reach past the model's base (a baseplate as large as its lowest layer) are an entry of
    `look_at` - and of `must_fix` with like="modular": modular buildings stand side by side on their plates.
    An actuator that does not hold what it pushes is an entry of `look_at`: with every screw still the load
    still moves (`actuators`: which, how the load moves, why, and how to make it firm). So are stickers a part
    stands on, or that lie on nothing (`covered`, `on_nothing`).
    Where room(keep=True) has noted the model's motions with their travel, each is taken through it as the
    model is now: one that something stands in the way of, or that stops short, is an entry of `must_fix`
    (`in_its_room`: the part that stands, the moving part it meets, from where on the way);
    `facts.noted_motions` counts them and says how far each tyre comes up over its travel."""
    s = _sess()
    mname = model or None
    must, look, facts = [], [], {}
    style_ = None
    if like:
        from . import style as _style
        style_ = _style.profile(s, like, s._model_name(model) if model else None)
        if "error" in style_:
            return _j(style_)
    else:
        # a display model looked over with no family: say that like= sets it against the official sets
        try:
            from . import style as _style
            mm = _style.measures(s, s._model_name(model) if model else None)
            if mm.get("parts", 0) >= 150 and mm.get("kind_technic", 0) < 0.2:
                facts["style"] = ("not set against official sets: review(like='modular' | 'ideas' | 'architecture' | "
                                  "'landmark' | 'city' | 'star_wars' | 'speed_champions' | 'train' | 'botanicals') "
                                  "does it for a display model - what lies outside what any of them does comes into "
                                  "look_at, with what their designers do about it")
        except Exception:
            pass
    c = s.check(mname)
    d = s.describe(mname)
    facts.update(parts=c["parts"], size_studs=dict(x=d["size_studs"][0], z=d["size_studs"][1],
                                                     height=round(d["size_ldu"][1] / 20, 1)),
                 # (named like size_studs: it was a bare [x, height, z] beside size_studs' x, z, height)
                 size_cm=dict(x=round(d["size_ldu"][0] * 0.04, 1), z=round(d["size_ldu"][2] * 0.04, 1),
                              height=round(d["size_ldu"][1] * 0.04, 1)))
    # a model opened from a file: every fault is listed as ever (a model is not sound for having come with
    # them), each told as new or as one the file had already (check()'s `already_there`), the new ones first
    old_n = c.get("already_there", {})
    tell = lambda n_all, n_old: f" ({n_all - n_old} new, {n_old} the file had already)" if n_old else ""
    flag = lambda x: {"already_there": True} if x.get("already_there") else {}
    if c.get("loose_on_purpose"):
        facts["loose_on_purpose"] = c["loose_on_purpose"][:8]
    if c.get("on_the_table"):
        facts["on_the_table"] = c["on_the_table"]
    try:
        from .bounds import plot_extent as _plot_extent
        ext_ = _plot_extent(s) if not model or s._model_name(model) == s.main else None
        past = _past_the_base(s, s._model_name(model) if model else s.main, extent=ext_)
        if past and ext_ is not None:
            past["how"] = past["how"] + " - the plot is reserve(mine=True)'s"
    except Exception:
        past = None
    # the rules the model keeps (reserve): a part in an area kept between levels breaks a rule of the plan; what
    # stands in an area kept for a block that no block brought in fills is in that block's way (a seaside town's
    # planner measured its facade line by hand, and review() held no rule - round 34)
    try:
        br_ = s.rule_breaks(mname)
    except Exception:
        br_ = []
    if any(r_["rule"] for r_ in br_):
        rows_ = [{k: v for k, v in r_.items() if k != "rule"} for r_ in br_ if r_["rule"]]
        must.append(dict(what=f"{sum(r_['n'] for r_ in rows_)} parts break a rule kept between levels (reserve)",
                         areas=rows_, how="move them out of the area - or reserve(name=..., free=True) when the rule "
                                          "is kept no longer (keeping it again with other cells or levels narrows it)"))
    if any(not r_["rule"] for r_ in br_):
        rows_ = [{k: v for k, v in r_.items() if k != "rule"} for r_ in br_ if not r_["rule"]]
        look.append(dict(what="parts in an area kept for a block (reserve) that are not of a block brought into it",
                         areas=rows_, how="a block brought in within the area (bring_in) is what it is kept for; "
                                          "once it is in, reserve(name=..., free=True) gives the area up"))
    if past and str(like).strip().lower() == "modular":
        # modular buildings stand side by side on their baseplates: what reaches past one is in the next one's
        # way (a city centre's builder, its brief forbidding it, found them only under look_at; round 33)
        must.append(dict(past, why="a modular building stands beside others on its baseplate: what reaches "
                                   "past the plate is in the next building's way"))
    elif past:
        look.append(past)
    # stickers a part stands on, or that lie on nothing (check()'s `stickers`): what they were put there for cannot
    # be seen
    stk_ = c.get("stickers") or {}
    if stk_.get("covered") or stk_.get("on_nothing"):
        look.append(dict(what="stickers that cannot be seen" + (" or lie on nothing" if stk_.get("on_nothing") else ""),
                         **{k: v for k, v in stk_.items() if k in ("covered", "on_nothing", "hint")}))
    if stk_.get("partly_covered"):
        look.append(dict(what="stickers partly hidden behind a part in front of them (`hidden_share` of each; a "
                              "part along a sticker's edge, over its margin, is not said)",
                         partly_covered=stk_["partly_covered"]))
    if c["pieces"] > 1:
        must.append(dict(what=f"the model is in {c['pieces']} pieces" + tell(c["pieces"] - 1, old_n.get("loose_pieces", 0)),
                         loose=c["loose"][:8],
                         how="every part must be joined to the rest: seats()/attach(), or snap_part(id); a piece "
                             "meant to lie loose (a tram on its rails, a parked car): loose_on_purpose([its id])"))
        if c.get("loose_already_there"):
            must[-1]["already_there"] = c["loose_already_there"][:8]
    if c["isolated"]:
        must.append(dict(what="parts joined to nothing", parts=c["isolated"][:12]))
        if c.get("isolated_already_there"):
            must[-1]["already_there"] = c["isolated_already_there"][:12]
    if c["n_collisions"]:
        must.append(dict(what=f"{c['n_collisions']} collisions" + tell(c["n_collisions"], old_n.get("collisions", 0)),
                         pairs=[dict(a=x["a"], b=x["b"], depth=x["depth"], **flag(x)) for x in c["collisions"][:10]],
                         how="check() names the connector nearest each contact"))
    if c["misaligned"]:
        must.append(dict(what=f"{len(c['misaligned'])} joints a little off" + tell(len(c["misaligned"]), old_n.get("misaligned", 0)),
                         pairs=[dict(a=x["a"], b=x["b"], **flag(x)) for x in c["misaligned"][:8]],
                         how="snap_part(id)"))
    if c.get("stops_in_holes"):
        must.append(dict(what="a stop or collar is pushed into a hole" + tell(len(c["stops_in_holes"]), old_n.get("stops_in_holes", 0)),
                         pairs=c["stops_in_holes"][:6]))
    try:
        ph = s.physics(mname)
    except Exception as e:
        ph = dict(stability=dict(error=str(e)), mechanism={})
    st, mech = ph["stability"], ph["mechanism"]
    lying = ((mech or {}).get("lies_loose") or {}).get("pieces", [])
    if lying:
        for item in must:
            if item["what"].startswith("the model is in"):
                item["how_each_lies"] = [dict(parts=r_["parts"], n=r_["n"], verdict=r_["verdict"],
                                              **({"travel_ldu": r_["travel_ldu"]} if "travel_ldu" in r_ else {}))
                                         for r_ in lying[:6]]
                item["how"] += ("; a piece meant to lie loose (a drawer, a sliding door, a load) is told by how the "
                                "faces round it hold it - see how_each_lies: if that is what you meant, it is no fault")
        # every loose piece shut in by the faces round it - held in place, or a slider stopped at both ends -
        # and kept in from above: that is how a drawer, a sliding door or a table in its channel is built, and
        # no fault. Said, but not as something to mend.
        captive_ = lambda r_: "lifts out" not in r_["verdict"] and (
            r_["verdict"].startswith("held in place by the faces") or
            (r_["verdict"].startswith("a slider held by faces only") and "travel_ldu" in r_))
        loose_sets = [set(x_) for x_ in c["loose"]]
        # (check() names a placed submodel that is loose whole by its own id, lies_loose its parts: "p9.p3" is
        # under "p9")
        under_ = lambda i_, ids_: any(i_ == j_ or i_.startswith(j_ + ".") for j_ in ids_)
        same_ = lambda a_, b_: all(under_(i_, b_) for i_ in a_) or all(under_(i_, a_) for i_ in b_)
        told = [r_ for r_ in lying if any(same_(r_["parts"], ls_) for ls_ in loose_sets)]
        if c["pieces"] > 1 and not c["isolated"] and len(told) >= c["pieces"] - 1 and all(captive_(r_) for r_ in told):
            must[:] = [item for item in must if not item["what"].startswith("the model is in")]
            look.append(dict(what=f"{len(told)} piece{'s' if len(told) > 1 else ''} joined to nothing, shut in by the "
                                  f"faces round {'them' if len(told) > 1 else 'it'} (a slider in its guide, as a drawer "
                                  f"in its case): no fault if meant so",
                             pieces=[dict(parts=r_["parts"], n=r_["n"], verdict=r_["verdict"],
                                          **({"travel_ldu": r_["travel_ldu"]} if "travel_ldu" in r_ else {}),
                                          **({"moved_by": r_["moved_by"]} if "moved_by" in r_ else {})) for r_ in told[:6]]))
    if "error" not in st:
        facts.update(weight_g=st["mass_g"], stands=st["stands"])
        if st.get("pieces", 1) <= 1:
            # (a model of several pieces stands a piece at a time: the whole one's centre of mass against the parts
            # on the table is no margin of any of them - sturdiness() weighs each; round 36)
            facts["tip_margin_ldu"] = st["tip_margin_ldu"]
        if not st["stands"] and c["pieces"] <= 1:
            must.append(dict(what="it does not stand: its centre of mass is outside the parts that touch the ground",
                             centre_of_mass=st["center_of_mass"], on_ground=st["on_ground"][:8]))
        elif st.get("set_down"):
            look.append(dict(what="drawn a hair off the table: " + st["set_down"]["what"],
                             as_drawn=st["set_down"]["as_drawn"]))
        elif st["stands"] and st["tip_margin_ldu"] < 10 and st.get("pieces", 1) <= 1:
            # (one piece: of a campus in five pieces, four on risers over the table, it had said "it stands, but
            # only -1330.6 LDU from tipping over"; round 36)
            look.append(dict(what=f"it stands, but only {st['tip_margin_ldu']} LDU from tipping over"))
    # does it hold together: every seam held by studs alone weighed - under its own weight, pushed, tilted
    # (sturdiness() has all of it; round 36)
    try:
        from . import sturdy as _sturdy
        sd = _sturdy.sturdiness(s, mname, top=6)
    except Exception as e:
        sd = dict(error=_msg(e)[:200])
    slid_ = []                          # (the parts of what sturdiness() says slides: mechanism's rows not again)
    if "error" not in sd:
        from .slide import WHATS as _SLIDES
        sl_ = sd.get("slides") or {}
        # (whether anything slides, said whatever it is: "nothing slides" is an answer too - round 38, when the
        # user asked whether the runs' models had been looked at for sliding at all)
        facts["sturdiness"] = dict(grade=sd["grade"], summary=sd["summary"], least_safety=sd["least_safety"],
                                   least_push_n=sd["least_push_n"], least_tilt_deg=sd["least_tilt_deg"],
                                   places=sd["places"], **({"slides": sl_["summary"]} if sl_.get("summary") else {}))
        brief = lambda x: {k: x[k] for k in ("what", "how", "size", "parts", "mass_g", "studs", "safety", "push_n",
                                             "tilt_deg", "seam_height_cm", "held", "on", "unit") if x.get(k) is not None}
        seams = [x for x in sd["falls_apart"] if x["what"] != "piece on the table" and x["what"] not in _SLIDES]
        if seams:
            must.append(dict(what=f"{len(seams)} place(s) come apart under their own weight (sturdiness() has them all)",
                             places=[brief(x) for x in seams[:6]], how=sd.get("fixes", [])[:3]))
        out_ = [x for x in sd["falls_apart"] if x["what"] in _SLIDES]
        if out_:
            must.append(dict(what=f"{len(out_)} thing(s) slide out of the model under their own weight: nothing stops "
                                  f"them along their shaft (sturdiness()'s `slides` says each)",
                             places=[brief(x) for x in out_[:6]],
                             how=list(dict.fromkeys(x["fix"] for x in out_ if x.get("fix")))[:2]))
        if sd["grade"] == "fragile":
            frag = [x for x in sd["weakest"] if x["safety"] is not None and x["safety"] < 1.5] + \
                   [x for x in sd["easiest_to_push"] + sd["first_to_tilt"] if x.get("size") == "structure"
                    and x["what"] not in _SLIDES]
            if frag or not all(x["what"] in _SLIDES for x in sd.get("grade_set_by", [])):
                look.append(dict(what="fragile: " + sd["summary"], places=[brief(x) for x in frag[:6]],
                                 how=sd.get("fixes", [])[:3]))
        # what a light push or the tilt of carrying it (15 degrees) slides out or rolls away - the places
        # sturdiness() grades; not what is marked loose on purpose (a parked car, a train: said in `slides`)
        moved_ = {}
        for x in sd["easiest_to_push"] + sd["first_to_tilt"]:
            if x["what"] in _SLIDES and x.get("safety") != 0.0:
                moved_.setdefault(tuple(x.get("held") or []), x)
        if moved_:
            look.append(dict(what="slides out or rolls away at a light push, or carried tilted 15 degrees or less "
                                  "(sturdiness()'s `slides` says each)",
                             places=[brief(x) for x in list(moved_.values())[:6]],
                             how=list(dict.fromkeys(x["fix"] for x in moved_.values() if x.get("fix")))[:2]))
        # a shaft that slides a stud and more before something stops it, and stays on (an axle and its wheels
        # shifting sideways in a chassis with no bush either side): sloppy, if not loose (round 38)
        runs_ = [r_ for r_ in sl_.get("shafts", []) if "travel_ldu" in r_ and not r_.get("loose_on_purpose")]
        if runs_:
            look.append(dict(what="shafts that slide along their line further than a stud before something stops "
                                  "them (sturdiness()'s `slides`): a bush or a stop either side",
                             shafts=[dict(parts=r_["parts"][:6], what=r_["what"][:60], way=r_["way_out"],
                                          travel_ldu=r_["travel_ldu"], verdict=r_["verdict"]) for r_ in runs_[:6]]))
        slid_ = [set(x.get("held") or []) for x in out_] + [set(k_) for k_ in moved_] + \
                [set(r_["parts"]) for r_ in runs_]
    elif "error" not in st:
        weak = [w for w in st.get("weak_joints", []) if not w["holds"]]
        if weak:
            look.append(dict(what="stud joints loaded beyond what their studs hold",
                             joints=[dict(a=w["a"], b=w["b"], studs=w["studs"], load_g=w["load_g"]) for w in weak[:6]]))
    if mech:
        moves = []
        for mo in mech.get("motions", []):
            if "drive" not in mo:
                continue
            rows_ = mo["moves"]
            moves.append(f"drive {mo['drive']['part']} (against {mo['drive']['about']}): {len(rows_)} bodies, "
                         f"{sum(r_['n'] for r_ in rows_)} parts move" +
                         "".join(f"; {r_['parts'][0]} {r_['ratio']}" for r_ in rows_ if r_.get("ratio") not in (None, "1"))[:160])
        facts["moves"] = dict(degrees_of_freedom=mech.get("degrees_of_freedom", 0), mechanisms=moves[:12],
                              turns_freely=[f"{r_['part']} ({r_['n']} parts: {r_['what'][:40]})"
                                            for r_ in mech.get("turns_freely", [])[:16]],
                              **({"swivels_on_a_ball": [f"{r_['part']} on {r_['on']} ({r_['n']} parts: {r_['what'][:40]})"
                                                        for r_ in mech["swivels_on_a_ball"]["parts"][:16]]}
                                 if mech.get("swivels_on_a_ball") else {}))
        gm = mech.get("gear_meshes", [])
        jam = [x for x in gm if "jammed" in x]
        still = [x for x in gm if "still" in x]
        if jam:
            must.append(dict(what="gears in mesh that sit on one rigid body: they are jammed",
                             pairs=[[x["a"], x["b"]] for x in jam[:8]]))
        if still:
            look.append(dict(what="gears in mesh that cannot turn as the model stands",
                             pairs=[[x["a"], x["b"]] for x in still[:8]],
                             how="drive(part) on one of them says what holds it"))
        off_ = [x for x in gm if x.get("to_mesh")]
        if off_:
            look.append(dict(what="gears drawn tooth on tooth: built for real, one shaft of each pair stands part of a "
                                  "tooth round from this drawing, with everything fixed on it",
                             pairs=[[x["a"], x["b"], x["teeth_as_drawn"]] for x in off_[:8]],
                             how="mesh_teeth() turns the shafts so the model shows it; check anything meant to be "
                                 "symmetric or in time afterwards"))
        # each mechanism taken once round, both ways, as far as it goes (a coarse look for contacts: drive()
        # finds the stop to the degree): does a link pass its push on badly on the way?
        import time as _t
        t0 = _t.time()
        poor = []
        under = {}                                  # a moving part that goes below what the model stands on

        runs_back = {}                              # a string whose load turns its drum back when let go
        wrong_way = {}                              # a steering whose wheels go against the hand
        off_rack = {}                               # a pinion run to the last tooth of its rack

        def table_of(d_, drv_, whole):
            st_ = d_.get("steering") or {}
            if st_.get("says", "").startswith("the wheels turn against the hand"):
                wrong_way.setdefault(st_["hand"].split(" ")[0], dict(hand=st_["hand"].split(" ")[0], wheels=st_.get("wheels", [])))
            for re_ in d_.get("rack_ends", []):
                if re_["teeth_left_ldu"] < 4.0:
                    off_rack.setdefault((re_["rack"], re_["pinion"]), dict(rack=re_["rack"], pinion=re_["pinion"],
                                                                           teeth_left_ldu=re_["teeth_left_ldu"], when=drv_))
            g_ = d_.get("gravity") or {}
            if g_.get("through_the_string"):
                for n_ in g_.get("counts_what_hangs_on", []):
                    runs_back.setdefault(n_, drv_)
            tb_ = d_.get("table") or {}
            if tb_.get("goes_below_by_ldu") and tb_["goes_below_by_ldu"] > under.get(tb_["part"], {}).get("goes_below_by_ldu", 0.0):
                under[tb_["part"]] = dict(part=tb_["part"], goes_below_by_ldu=tb_["goes_below_by_ldu"], when=drv_, at=tb_["at"],
                                          round_=whole)
        for mo in mech.get("motions", [])[:6]:
            if "drive" not in mo or _t.time() - t0 > 8.0:
                continue
            seen_ = set()
            for by_ in (360.0, -360.0):
                try:
                    # (ten seconds for each: a review is a look over the whole model, and one motion of a
                    # thousand-part car - its rear axle's swing - had taken drive()'s own ninety)
                    d_ = s.drive(mo["drive"]["part"], by_, about=mo["drive"]["about"],
                                 slide=bool(mo["drive"].get("slide")), model=mname, samples=8, budget=10.0)
                except Exception:
                    continue
                table_of(d_, mo["drive"]["part"], bool(d_.get("reached")) and not mo["drive"].get("slide"))
                for t_ in d_.get("transmission", []):
                    if (t_["link"], t_["pushes"]) not in seen_:
                        seen_.add((t_["link"], t_["pushes"]))
                        poor.append(dict(drive=mo["drive"]["part"], **{k_: t_[k_] for k_ in t_ if k_ != "verdict"},
                                         verdict=t_["verdict"].split(" - ")[0]))
                if d_.get("reached"):
                    break                       # it goes all the way round: the other way is the same road
        if poor:
            look.append(dict(what="links that pass their push on badly (drive() gives the detail)", links=poor[:8]))
        if wrong_way:
            look.append(dict(what="the steered wheels turn against the hand: turned to the right (clockwise, seen from "
                                  "where it is held) the hand's wheel sends the front wheels to the left",
                             steering=list(wrong_way.values())[:3],
                             how="one gear pair more or less between the hand and the rack turns it round, or the rack "
                                 "on the other side of its pinion (drive() of the hand's part says it under `steering`). "
                                 "No fault if the car is steered at the back"))
        if off_rack:
            look.append(dict(what="a pinion runs to the last tooth of its rack before anything stops it: a little "
                                  "further and it is off the teeth",
                             racks=list(off_rack.values())[:4],
                             how="a stop a little earlier (stop_places()), or a longer rack"))
        # ... and what turns freely on its own (a crank on a shaft that drives nothing yet, a propeller): once
        # round, for the table only. Wheels are what the model stands on.
        for r_ in mech.get("turns_freely", [])[:12]:
            if _t.time() - t0 > 12.0:
                break
            if any(w_ in r_["what"].lower() for w_ in ("wheel", "tyre", "tire")):
                continue
            # What cannot turn 30 degrees either way does not go all the way round: a gear lever with its catch
            # in a ring's groove, held by the ring and its gate (the levers of a gearbox "swept below the
            # table" when turned to 189 degrees - through their rings - and the designer shortened them)
            try:
                short_ = [s.drive(r_["part"], by_, about=r_["about"], model=mname, samples=6, budget=3.0)
                          for by_ in (30.0, -30.0)]
            except Exception:
                short_ = []
            if short_ and not any(x_.get("reached") for x_ in short_) and all(x_.get("stopped") for x_ in short_):
                for x_ in short_:
                    table_of(x_, r_["part"], False)
                continue
            try:
                d_ = s.drive(r_["part"], 360.0, about=r_["about"], model=mname, samples=8, collisions=False,
                             budget=6.0)
            except Exception:
                continue
            if (d_.get("table") or {}).get("goes_below_by_ldu"):
                # Taken round through whatever is in its way it dips below the table: does it get there? A door
                # that lies on its sill and opens 105 degrees against the wheel arch turns 30 degrees one way
                # freely - and "went all the way round, 71 LDU below the table when turned to 294 degrees": a
                # must-fix on a car whose doors were right. Followed both ways with what it meets, as far as
                # each goes; what the time runs out on is left as the look through everything had it.
                met_, cut_ = [], False
                for by_ in (360.0, -360.0):
                    try:
                        x_ = s.drive(r_["part"], by_, about=r_["about"], model=mname, samples=8, budget=6.0)
                    except Exception:
                        cut_ = True
                        break
                    met_.append(x_)
                    cut_ = cut_ or bool((x_.get("stopped") or {}).get("time_ran_out"))
                    if x_.get("reached"):
                        break
                if not cut_:
                    for x_ in met_:
                        table_of(x_, r_["part"], bool(x_.get("reached")))
                    continue
            table_of(d_, r_["part"], bool(d_.get("reached")))
        thru_ = [dict(string=x_["name"], parts=x_["runs_through"]) for x_ in mech.get("strings", []) if x_.get("runs_through")]
        if thru_:
            look.append(dict(what="a string's straight way passes through parts (a string is drawn from the middle "
                                  "of what it runs over to the top of what it is tied to)",
                             strings=thru_,
                             how="move what it runs over, let it run over one thing more (over=[...]), or tie it "
                                 "to a part or a connector that lies clear (to='p9:c2')"))
        if runs_back:
            # (each by its own drum and the drive that winds it, as strings() has them: every string of a garage
            # was "wound_by" the first drive looked at, its doors' and its lift's alike - round 30)
            import re as _re
            own_ = {x_.get("name"): x_ for x_ in mech.get("strings", []) if isinstance(x_, dict)}

            def by_(n_, p_):
                got_ = _re.match(r"drive\('([^']+)'\)", str(own_.get(n_, {}).get("wound_by") or ""))
                return got_.group(1) if got_ else p_
            look.append(dict(what="nothing holds what hangs on a string: let go, the load turns its drum back and "
                                  "comes down",
                             strings=[dict(string=n_, wound_on=own_.get(n_, {}).get("wound_on"), wound_by=by_(n_, p_))
                                      for n_, p_ in sorted(runs_back.items())],
                             how="a worm between the crank and the drum holds any load (gear_train(ratio)'s "
                                 "`with_a_worm`); a friction pin holds a few N*mm; a ratchet is not modelled. No "
                                 "fault if a hand is meant to hold it"))
        if under:
            rows_u = [dict(part=u["part"], goes_below_by_ldu=u["goes_below_by_ldu"], when=f"{u['when']} is turned to {u['at']} degrees")
                      for u in sorted(under.values(), key=lambda u: -u["goes_below_by_ldu"])]
            whole_ = [r_u for r_u, u in zip(rows_u, sorted(under.values(), key=lambda u: -u["goes_below_by_ldu"])) if u["round_"]]
            part_ = [r_u for r_u in rows_u if r_u not in whole_]
            if whole_:
                must.append(dict(what="a part that goes all the way round sweeps below what the model stands on: on a "
                                      "table it cannot be turned (a crank's handle under the wheels)",
                                 parts=whole_[:6],
                                 how="raise its axle, shorten the arm, or stand the model on feet - drive() and "
                                     "travel() give the figure under `table`. (Not a fault in a model meant to be "
                                     "held in the hand.)"))
            if part_:
                look.append(dict(what="a moving part dips below what the model stands on: it meets the table before "
                                      "the end of its way (meant, for a ramp or a foot; not for anything else)",
                                 parts=part_[:6]))
        if mech.get("nearly_meshing"):
            look.append(dict(what="gears a little off the distance at which they mesh", pairs=mech["nearly_meshing"][:8]))
        geared = {x_ for g_ in gm for x_ in (g_["a"], g_["b"])}
        loose_ = [x for x in mech.get("end_play", {}).get("shafts", []) if geared & set(x["parts"])]
        if loose_:
            look.append(dict(what="geared shafts that can shift along their holes before something stops them: "
                                  "what they drive has that much slack (a worm that shifts 3 LDU lets its gear rock 5 "
                                  "degrees), and a gear on one that can go 9 LDU and more can leave its mesh",
                             shafts=[dict(parts=x["parts"][:4], along=x["along"], stopped_within_ldu=x["stopped_within_ldu"])
                                     for x in loose_[:8]],
                             how="move a bush, the knob or a gear up against the frame"))
        # (not again what sturdiness() said slides out: the same shaft, said once)
        loose_ = [r_ for r_ in (mech.get("can_slide_out") or {}).get("shafts", []) if not r_.get("on_the_string")
                  and not any(set(r_["parts"]) & p_ for p_ in slid_)]
        if loose_:
            look.append(dict(what="shafts nothing stops along their axis (`weight`: what their own weight does)",
                             shafts=loose_[:8]))
        if mech.get("assumed"):
            look.append(dict(what="gears on shafts that nothing holds (taken to turn in place)",
                             parts=mech["assumed"]["parts"]))
        if mech.get("not_attached"):
            look.append(dict(what="assemblies not joined to the frame", parts=mech["not_attached"][:4]))
        if mech.get("shafts_in_one_hole"):
            # (held_over_ldu beside "held in one hole only" read as a contradiction: a market's carousel shaft ran
            # through a plate with holes and a round plate - which turns with it - "16 LDU of support"; round 33)
            look.append(dict(what="gear shafts whose bearings reach over less than a stud and a half of the shaft "
                                  "(held_over_ldu: from the first hole's end to the last's, in what does not turn with "
                                  "the shaft): they can tilt, and their gears lean out of mesh under load - a second "
                                  "hole a stud or more further along the axle holds them true",
                             shafts=[dict(gears=x["gears"], held_in=x["held_in"], held_over_ldu=x["held_over_ldu"],
                                          **({"gear_beyond_its_bearing_ldu": x["gear_beyond_its_bearing_ldu"]}
                                             if "gear_beyond_its_bearing_ldu" in x else {}))
                                     for x in mech["shafts_in_one_hole"]["shafts"][:8]]))
        racks_ = [mo for mo in mech.get("motions", []) if mo.get("looks_like")]
        if racks_:
            look.append(dict(what="beams on pin joints that move as a parallelogram: a frame nobody braced, unless it "
                                  "is a linkage you meant",
                             motions=[dict(drive=mo["drive"], bodies=[r_["parts"][:3] for r_ in mo["moves"][:4]]) for mo in racks_[:4]],
                             how="a diagonal beam or a second pin at one corner makes it rigid"))
        # an actuator is one side of a triangle: where the other two are not rigid, it pushes on something
        # that gives - the boom sags however the screw stands
        try:
            from . import actuate as _act
            loose_ = _act.loads_not_held(s, mname)
        except Exception:
            loose_ = []
        if loose_:
            look.append(dict(what="an actuator does not hold what it pushes: with every screw standing still its "
                                  "load still moves against it - it sags, or flaps, wherever the actuator is set. "
                                  "An actuator is one side of a triangle: its own hinge and the load's hinge "
                                  "each on something rigid, the piston's end on the load "
                                  "(actuator_stroke(<the actuator>) goes through its stroke and says the same)",
                             actuators=[{k_: r_[k_] for k_ in ("actuator", "input", "piston", "body", "load", "load_is",
                                                               "moves", "why", "how") if k_ in r_} for r_ in loose_[:6]]))
        spins = ("tyre", "wheel", "rotor", "propeller", "turntable", "steering wheel")
        # a door on its frame, a pane, a lid, a flap on a clip: one joint line is what a hinge is
        swing = [r_ for r_ in mech.get("turns_freely", []) if r_.get("swings_on")]
        if swing:
            facts["swings_on_hinges"] = [f"{r_['part']} ({r_['what'][:40]})" for r_ in swing[:16]]
        single = [r_ for r_ in mech.get("turns_freely", []) if not any(w in r_["what"].lower() for w in spins)
                  and not r_.get("swings_on") and not r_.get("winds_the_string")]
        droop = [r_ for r_ in mech.get("turns_freely", []) if abs(r_.get("gravity_nmm", 0.0)) >= 0.3]
        if droop:
            clicks_ = any(r_.get("on_a_click_hinge") for r_ in droop)
            look.append(dict(what="free to turn and out of balance: these swing down under their own weight unless "
                                  "friction holds them (a friction pin holds a few N*mm)" +
                                  ("; those on_a_click_hinge (a locking hinge plate) stay at the click they are set "
                                   "to - how much a click holds brickcad does not know: weigh gravity_nmm by eye"
                                   if clicks_ else ""),
                             parts=[dict(part=r_["part"], about=r_["about"], gravity_nmm=r_["gravity_nmm"],
                                         **({"on_a_friction_pin": True} if r_.get("on_a_friction_pin") else {}),
                                         **({"on_a_click_hinge": True} if r_.get("on_a_click_hinge") else {}))
                                    for r_ in droop[:12]]))
        if mech.get("large_bodies_on_one_line"):
            look.append(dict(what="two large rigid parts of the model are joined on ONE line (a pin, or pins in a "
                                  "row) and by nothing else: they fold about it against each other - a chassis in "
                                  "two halves, a cab or a body that swings round on its one pin. Unless that is a "
                                  "joint the model is meant to have (and to be moved by hand), tie them with a "
                                  "pin or a beam off that line",
                             joints=mech["large_bodies_on_one_line"]))
            two_ = {p_ for j_ in mech["large_bodies_on_one_line"] for p_ in j_["between"]}
            single = [r_ for r_ in single if not ({r_["part"], r_["about"]} <= two_)]
        if single:
            look.append(dict(what="held on one joint line, free to turn about it - meant for wheels, rotors, "
                                  "flaps, levers and things that hang (`hangs`: its weight is below its joint - a "
                                  "gondola, a tailgate; drive() shows it staying plumb); anything else needs a "
                                  "second pin off that line",
                             parts=[dict(part=r_["part"], about=r_["about"], n=r_["n"], what=r_["what"][:44],
                                         **({"hangs": True} if r_.get("hangs_at_rest") else {})) for r_ in single[:16]]))
    # the motions noted with their travel (room(keep=True)): each through it in the model as it is now
    try:
        from . import room as _room
        if _room.rooms(s, mname):
            rm_ = _room.check(s, mname, budget=150.0)
            bad_ = [r_ for r_ in rm_.get("motions", []) if r_.get("free") is False or r_.get("cannot_be_followed")]
            two_ = [r_ for r_ in rm_.get("two_at_once", []) if r_.get("in_its_room")]
            gone_ = [r_ for r_ in rm_.get("motions", []) if r_.get("gone")]
            late_ = [r_ for r_ in rm_.get("motions", []) + rm_.get("two_at_once", []) if r_.get("not_looked_at")]
            if bad_ or two_:
                must.append(dict(what=(f"{len(bad_)} of the motions noted with their travel no longer "
                                       f"{'has' if len(bad_) == 1 else 'have'} it"
                                       + (f" (and {len(two_)} of the pairs taken two at once)" if two_ else "")
                                       if bad_ else
                                       f"the motions noted with their travel have it each alone; {len(two_)} of the "
                                       f"pairs taken two at once {'does' if len(two_) == 1 else 'do'} not")
                                      + ": something stands where they come, or they stop short",
                                 motions=[{k_: r_[k_] for k_ in ("motion", "what", "unit", "noted", "now",
                                                                 "in_its_room", "stops_short", "cannot_be_followed")
                                           if k_ in r_} for r_ in bad_[:6]] +
                                         [{k_: r_[k_] for k_ in ("motion", "with_", "in_its_room") if k_ in r_}
                                          for r_ in two_[:4]],
                                 how="in_its_room: the part that stands in the way, the moving part it meets, "
                                     "from where on the way - move it out of the way; room() for all of it. "
                                     "If less travel is meant now, room(keep=\"again\") notes it as it is"))
            if gone_:
                look.append(dict(what="motions noted with their travel whose parts are no longer in the model",
                                 motions=[r_["motion"] for r_ in gone_[:8]],
                                 how="taken out on purpose: room(forget=[<the driver's id>]); still there on "
                                     "other parts: room(keep=True)"))
            if late_:
                look.append(dict(what="noted motions not gone through in the time of this review",
                                 motions=[r_["motion"] for r_ in late_[:8]], how="room(motions=[...])"))
            facts["noted_motions"] = dict(n=rm_.get("noted", 0), free=sum(1 for r_ in rm_.get("motions", []) if r_.get("free")),
                                          **({"wheels_come_up_studs": {w_["tyre"]: w_["comes_up_studs"] for w_ in rm_["wheels"]}}
                                             if rm_.get("wheels") else {}))
    except Exception as e:
        look.append(dict(what="the motions noted with their travel could not be gone through",
                         why=f"{type(e).__name__}: {e}"[:200], how="room()"))
    # a part bigger than one stud that a single stud holds can swivel on it and comes off at a touch
    try:
        import collections as _c
        from . import motion as _mo
        from .analysis import joint_holds as _holds
        _, insts_, owners_, rep_, _ = _mo.build(s, mname)
        deg, studs = _c.Counter(), _c.Counter()
        for j in rep_.joints:
            if j.kind == "align" or not _holds(j):
                continue
            for k in (j.a, j.b):
                deg[k] += 1
                studs[k] += j.kind == "stud"
        scope_ = s.doc().scope
        one = []
        for k, n in deg.items():
            if n == 1 and studs[k] == 1:
                f_ = scope_.flat(insts_[k].part)
                lo_, hi_ = f_.bbox()
                if max(hi_[0] - lo_[0], hi_[2] - lo_[2]) >= 30:
                    one.append(owners_[k])
        if one:
            look.append(dict(what="held by a single stud (it can swivel and comes off easily)", parts=sorted(one)[:20]))
    except Exception:
        pass
    # how high the body rides: the lowest point of anything that is not a wheel, above what the wheels stand on
    try:
        wheels = {k for k, i_ in enumerate(insts_) if s.an.kind_of(i_, scope_).kind in ("tyre", "rim")}
        if len(wheels) >= 3:
            def low(k):
                f_ = scope_.flat(insts_[k].part)
                if f_ is None or not len(f_.tris):
                    return -1e18
                lo_, hi_ = f_.bbox()
                cs_ = np.array([[x, y, z] for x in (lo_[0], hi_[0]) for y in (lo_[1], hi_[1]) for z in (lo_[2], hi_[2])])
                return float((cs_ @ insts_[k].m[:3, :3].T + insts_[k].m[:3, 3])[:, 1].max())
            floor = max(low(k) for k in wheels)
            body = max((low(k) for k, i_ in enumerate(insts_) if k not in wheels and i_.role in ("part", "chain")),
                       default=None)
            # wheels that stand on parts of the model - a tram on its rails in a street scene, a car on a display
            # base: what is under them is no belly ("it rides -19 LDU off the ground: it will scrape", of a tram
            # stop on its baseplates)
            on_base = 0
            try:
                ins_b, own_b, lo_b, hi_b = s._boxes(s._model_name(mname) if mname else s.main)
                row_b = {o_: k_ for k_, o_ in enumerate(own_b)}
                wheel_b = {row_b[owners_[k]] for k in wheels if owners_[k] in row_b}
                solid_ = np.array([k_ not in wheel_b and i_.role in ("part", "chain") for k_, i_ in enumerate(ins_b)])
                for k in wheel_b:
                    cx, cz, bottom = (lo_b[k][0] + hi_b[k][0]) / 2, (lo_b[k][2] + hi_b[k][2]) / 2, hi_b[k][1]
                    # (a train's wheel holder reaches 8.3 LDU below the rails' tops with its flanges: a freight
                    # train on its oval "rides -15.7 LDU off the ground ... sit on its belly", round 37)
                    under = solid_ & (lo_b[:, 0] <= cx) & (hi_b[:, 0] >= cx) & (lo_b[:, 2] <= cz) & (hi_b[:, 2] >= cz) & \
                        (hi_b[:, 1] >= bottom - 1.0) & (lo_b[:, 1] >= bottom - 10.0)
                    on_base += bool(under.any())
            except Exception:
                on_base = 0
            if on_base * 2 >= len(wheels):
                facts["wheels_stand_on"] = "parts of the model (a base, rails): no ground clearance to speak of"
            elif body is not None and body > -1e17:
                facts["ground_clearance_ldu"] = round(floor - body, 1)
                if floor - body < 4.0:
                    look.append(dict(what=f"it rides {round(floor - body, 1)} LDU off the ground under its lowest part: "
                                          f"it will scrape or sit on its belly"))
    except Exception:
        pass
    rows = s.bom()
    facts["lots"] = len(rows)
    ca = _colour_audit(s, rows)
    if ca.get("not_made_in_this_colour"):
        look.append(dict(what="parts in colours no set has had them in (it could not be bought like this)",
                         lots=[dict(part=x["part"], colour=x["colour"], count=x["count"], comes_in=x["comes_in"][:4])
                               for x in ca["not_made_in_this_colour"]["lots"][:20]]))
    if ca.get("colours_unknown"):
        facts["colours_unknown_for"] = ca["colours_unknown"][:20]
    # can it be put together - in the order it was built, or in any?
    try:
        ac = s.assembly_check(mname, budget=20.0)
        facts["goes_together"] = dict(in_the_order_built=ac.get("in_that_order"), in_some_order=ac.get("can_be_put_together"))
        if ac.get("cannot_go_in"):
            look.append(dict(what="parts that cannot be pushed into place in any order: shut in by their neighbours "
                                  "(they go in by a turn, or together with a neighbour - or not at all)",
                             parts=[dict(part=x["part"], what=x["what"], in_the_way=x["in_the_way"])
                                    for x in ac["cannot_go_in"]["parts"][:10]],
                             how="assembly_check() gives each one's ways out and what blocks them"))
        if ac.get("out_of_order"):
            look.append(dict(what="parts that cannot go in after what was built before them (the model does go "
                                  "together in another order): the building steps need them earlier",
                             parts=[dict(part=x["part"], what=x["what"], goes_in_if=x.get("goes_in_if"), in_the_way=x["in_the_way"][:3])
                                    for x in ac["out_of_order"]["parts"][:10]],
                             how="set_step them earlier, or use assembly_check()'s an_order_that_works"))
        if ac.get("built_in_the_air"):
            look.append(dict(what="by the building steps, parts are put in place before anything holds them - two "
                                  "steps or more ahead, or one step ahead with nothing under them (the instructions "
                                  "would draw them hanging in the air)",
                             groups=ac["built_in_the_air"]["groups"][:6],
                             how="plan_steps() moves them to the step that ties them in. By hand, move each group "
                                 "with what ties it in (`tied_in_by`): set_step(ids + tied_in_by, from_step) - `ids`: all of "
                                 "a group's, where `parts` gives its first eight - one moved alone to a later step can be shut out by what goes in between (the castle's "
                                 "#12: p388 alone to step 34 failed, with p387 and p389 to step 24 it went in)"))
    except Exception:
        pass
    if style_ is not None and style_.get("outside_what_any_of_them_does"):
        rows_ = style_["outside_what_any_of_them_does"]
        look.append(dict(what=f"set against {style_['against']}, {len(rows_)} of {style_['of']} measures of this "
                              f"model lie outside what any of them does: "
                              + "; ".join(f"{r_['what_it_is']} {r_['here']} (theirs {r_['theirs'][0]} to "
                                          f"{r_['theirs'][1]})" for r_ in rows_)
                              + ". It passes its checks all the same - this is about whether it is built the way "
                                "a set is. `style` has what the sets do about each",
                         measures=[r_["measure"] for r_ in rows_]))
    if style_ is not None and style_.get("their_parts_little_used_here"):
        few_ = style_["their_parts_little_used_here"]
        look.append(dict(what=f"parts at least half of {style_['against']} use that this model hardly does - "
                              "a set's variety and detail come from these: "
                              + "; ".join(f"{r_['part']} ({r_['title'].strip()}) {r_['their_per_1000']:g} per 1,000 in "
                                          f"theirs, {r_['here_per_1000']:g} here" for r_ in few_[:6]),
                         parts=[r_["part"] for r_ in few_]))
    out = dict(ok=not must, must_fix=must, look_at=look, facts=facts)
    if style_ is not None:
        out["style"] = style_
    if c.get("compared_with"):
        # (which of the faults above this work made: none, when `new` is empty)
        out["since_the_file"] = dict(
            compared_with=c["compared_with"],
            new={k_: v_ for k_, v_ in c["new"].items() if v_},
            already_there={k_: v_ for k_, v_ in c["already_there"].items() if v_},
            what="`already_there`: faults the file had too - the same parts standing the same way to each other, "
                 "wherever they now are. Not made since: in a model rebuilt from a set's file they are the "
                 "file's own (an official file's shallow collisions are how it was drawn); mend them if the "
                 "file itself is what is to be put right")
    return _j(out)


def _ref_root() -> Path:
    """Where reference-photo states live: BRICKCAD_REFERENCES, or `references/` in the project folder."""
    env = os.environ.get("BRICKCAD_REFERENCES")
    if env:
        return Path(env).expanduser()
    return _here() / "references"


@mcp.tool()
def reference_add(path: str, name: str = "", view: str = "front",
                  rectify: list[list[float]] | None = None, keep_calibration: bool = True) -> str:
    """Add a reference photo for rebuilding a physical LEGO model: removes the background, crops to the model,
    optionally perspective-rectifies a flat elevation given its four corners (normalised 0..1, top-left,
    top-right, bottom-right, bottom-left), and stores the processed images under `references/<name>/`.
    `view` names the photo ("front", "parts", "side", ...). Returns the cleaned image/mask paths and metadata;
    inspect the cleaned image before calibrating. Use the parts photo and the build photo as separate views.
    A bright neutral backdrop (white paper) is used to white-balance the comparison's colours and to drop the
    model's floor shadow from the mask (`background_rgb`, `shadow_fraction`, `illuminant_gain` in the reply).
    Re-adding the same view with `keep_calibration` (default) keeps its calibration and grid when the prepared
    image is the same size (`calibration_kept`); if the size changed the reply says `calibration_dropped`."""
    from . import reference as _r
    nm = (name or Path(path).stem).strip() or "reference"
    return _j(_r.add(_ref_root(), nm, path, view, rectify=rectify, keep_calibration=keep_calibration))


@mcp.tool()
def reference_calibrate(name: str, view: str = "front", points: list[list[float]] | None = None,
                        stud_distance: float | None = None, unit: str = "stud",
                        px_per_stud: float | None = None,
                        points_vertical: list[list[float]] | None = None,
                        stud_distance_vertical: float | None = None, unit_vertical: str = "stud",
                        px_per_stud_y: float | None = None,
                        part: str = "", span: str = "width") -> str:
    """Calibrate the photo scale: pixels per stud. Give two points on the active (clean/ortho) image as
    normalised [x, y] (0..1) whose separation is `stud_distance` in `unit` (stud = 20 LDU, plate = 8, brick =
    24), or px_per_stud directly. A phone photo of a flat wall is often 3-8% off square: give a vertical pair
    too (`points_vertical`/`stud_distance_vertical` or `px_per_stud_y`) so the studs across and the plates up
    are read with their own scales (`anisotropy` says how far apart they are; the grid and crop use both).
    Or pass `part` (a part code such as "40066") with `points` at the two ends of its `span` ("width", "depth"
    or "height"): the distance comes from the part's real size in LDU, no stud counting. Returns the content
    box in studs and plates, for measuring the model."""
    from . import reference as _r
    if part:
        s = _sess()
        nm_ = s._part_name(part)
        fl_ = s.doc().scope.flat(nm_)
        if fl_ is None:
            raise KeyError(f"no part {part!r} in the catalogue")
        lo_, hi_ = fl_.bbox()
        size_ = [float(hi_[i] - lo_[i]) for i in range(3)]
        sp_ = str(span or "width").strip().lower()
        if sp_ in ("height", "vertical", "tall"):
            ldu_ = size_[1]
            if points_vertical is None and stud_distance_vertical is None:
                points_vertical, unit_vertical = points, "stud"
            stud_distance_vertical = round(ldu_ / 20.0, 4)
        elif sp_ in ("depth", "deep"):
            ldu_ = size_[2]
            stud_distance, unit = round(ldu_ / 20.0, 4), "stud"
        else:
            ldu_ = max(size_[0], size_[2])
            stud_distance, unit = round(ldu_ / 20.0, 4), "stud"
        if ldu_ <= 0:
            raise ValueError(f"{part}: its {sp_} is {ldu_:g} LDU - nothing to calibrate on")
    return _j(_r.calibrate(_ref_root(), name, view, points=points, stud_distance=stud_distance, unit=unit,
                           px_per_stud=px_per_stud, points_vertical=points_vertical,
                           stud_distance_vertical=stud_distance_vertical, unit_vertical=unit_vertical,
                           px_per_stud_y=px_per_stud_y))


@mcp.tool()
def reference_grid(name: str, view: str = "front", spacing: float = 1.0) -> str:
    """Draw a stud/plate grid over the calibrated reference image (blue vertical lines: studs from the content's
    left edge; orange horizontal lines: plates from its bottom edge, strong every brick) and return its path;
    read positions from this image in cells and levels instead of guessing."""
    from . import reference as _r
    return _j(_r.grid(_ref_root(), name, view, spacing=spacing))


@mcp.tool()
def reference_crop(name: str, view: str = "front", box: list[float] | None = None, zoom: float = 2.0) -> str:
    """Zoomed crop of the active reference image: box=[x0, y0, x1, y1] normalised 0..1; returns the crop path
    and (when calibrated) its box in studs/plates."""
    from . import reference as _r
    return _j(_r.crop(_ref_root(), name, view, box=box, zoom=zoom))


@mcp.tool()
def reference_colours(name: str, view: str = "front", k: int = 8) -> str:
    """Dominant colours of the model in a reference photo, each mapped to the nearest LDraw colour name with its
    share; confirm with colours(part=...) before using a colour."""
    from . import reference as _r
    s = _sess()
    return _j(_r.colours(_ref_root(), name, view, k=k, lib_colours=s.lib.colours))


@mcp.tool()
def reference_inventory(name: str, add: list[dict] | None = None, remove: list | None = None,
                        clear: bool = False, show: bool = True) -> str:
    """Maintain the target parts list (target BOM) for a reproduction. add: [{part, color, count,
    evidence?}] (part codes verified with parts_search/part_info, colours with colours()); remove:
    ["<part>:<colour>", ...] or dicts; clear=True empties it. Returns the inventory and how the current model's
    parts list compares (placed, missing, extras). Only parts listed here belong in a faithful rebuild."""
    from . import reference as _r
    s = _sess()
    norm = []
    for a in (add or []):
        if not isinstance(a, dict):
            raise ValueError("inventory add entries are {part, color, count, evidence?} dicts")
        stem = s._part_name(str(a.get("part", "")).strip()).removesuffix(".dat")
        col = a.get("color", a.get("colour"))
        if col is None or str(col).strip() == "":
            raise ValueError(f"inventory {stem}: color is needed")
        code = int(s.lib.colours.find(col))
        f = s.lib.file(stem + ".dat")
        norm.append(dict(part=stem, title=(f.title if f else ""), color=s.lib.colours.name(code),
                         color_code=code, count=int(a.get("count", 1)), evidence=str(a.get("evidence", ""))))
    inv = _r.inventory_update(_ref_root(), name, add=norm, remove=remove, clear=clear)
    out = dict(name=name, inventory=inv)
    if show:
        out["status"] = _r.inventory_diff(inv, s.bom())
    return _j(out)


@mcp.tool()
def reference_verify(name: str, view: str = "front", lat: float = 0.0, lon: float = 0.0,
                     min_iou: float = 0.55) -> str:
    """Render the current model in an orthographic view matching the reference photo and compare: silhouette
    IoU (after cropping each to its content box and fitting the render to the reference box), colour
    difference (MAE on the overlap), aspect-ratio difference, and a side-by-side + overlay image to inspect.
    Returns the metrics and the image path; `passed` is true when the silhouette IoU is at least min_iou."""
    from . import reproduce as _rep
    s = _sess()
    lv = _rep.verify(_ref_root(), name, s, view=view, render_fn=render, lat=lat, lon=lon, min_iou=min_iou)
    out = dict(lv)
    out["note"] = "inspect `image` and the metrics; fix missing/extra parts and proportions, then verify again"
    return _j(out)


@mcp.tool()
def reproduce_start(name: str = "") -> str:
    """Start (or reset) the guided reproduction checklist for a reference name created by reference_add:
    inventory -> measure -> build -> verify, with status, inventory target-vs-placed diff and next steps."""
    from . import reproduce as _rep
    nm = (name or "").strip()
    if not nm:
        raise ValueError("reproduce_start needs the reference name used with reference_add")
    return _j(_rep.start(_ref_root(), nm, s=_sess()))


@mcp.tool()
def reproduce_status(name: str) -> str:
    """Progress of a reproduction: stages (done or not), reference views and calibration, target-vs-placed
    inventory (missing / extras), model health (collisions, pieces, loose), last reference comparison, and the
    next recommended calls."""
    from . import reproduce as _rep
    return _j(_rep.status(_ref_root(), name, _sess()))


@mcp.tool()
def reproduce_next(name: str) -> str:
    """The next recommended steps of a reproduction, as tool calls with arguments and why (inventory, measure,
    build the missing parts by place_on_grid/seats/attach, verify against the photo, close)."""
    from . import reproduce as _rep
    return _j(_rep.next_steps(_ref_root(), name, _sess()))


@mcp.tool()
def reproduce_verify(name: str, view: str = "front", min_iou: float = 0.55) -> str:
    """Full verification checkpoint of a reproduction: reference comparison (render vs photo, metrics + image),
    model check (collisions, loose parts, pieces) and build-order check (assembly_check); returns pass flags and
    what to fix."""
    from . import reproduce as _rep
    s = _sess()
    lv = _rep.verify(_ref_root(), name, s, view=view, render_fn=render, lat=0.0, lon=0.0, min_iou=min_iou)
    try:
        chk = s.check()
    except Exception as e:
        chk = {"error": f"{type(e).__name__}: {e}"[:200]}
    try:
        asm = s.assembly_check()
    except Exception as e:
        asm = {"error": f"{type(e).__name__}: {e}"[:200]}
    ok_chk = bool(chk.get("ok"))
    passed = bool(lv.get("passed") and ok_chk)
    return _j(dict(passed=passed, reference=lv,
                   check={k: chk.get(k) for k in ("ok", "parts", "joints", "n_collisions", "pieces", "loose")},
                   assembly={k: asm.get(k) for k in ("says", "in_that_order", "can_be_put_together")},
                   next=("call reproduce_finish" if passed else
                         "fix what the check and comparison report, then reproduce_verify again")))


@mcp.tool()
def reproduce_finish(name: str, accept_deviations: str = "") -> str:
    """Close a reproduction: requires the inventory to be fully placed (no missing, no unlisted extras), the model
    check ok, and a passed reference comparison; otherwise returns the issues. accept_deviations="<reason>"
    records the remaining issues as user-accepted deviations and still finishes. Writes report.md beside the
    reference images. A later verification that fails reopens the reproduction (finished=false)."""
    from . import reproduce as _rep
    return _j(_rep.finish(_ref_root(), name, _sess(), accept_deviations=accept_deviations))


@mcp.tool()
def reproduce_report(name: str) -> str:
    """(Re)write references/<name>/report.md from the current state (inventory vs placed, model health, last
    comparison, accepted deviations) without closing or reopening the reproduction (its finished state is
    unchanged). Returns the path and the issues a finish would still report."""
    from . import reproduce as _rep
    return _j(_rep.report(_ref_root(), name, _sess()))


def main():
    if _replay.J is not None:
        _replay.J.on = False          # (one long process: nothing in it is run twice)
    mcp.run()


if __name__ == "__main__":
    main()
