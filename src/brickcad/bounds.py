"""Where new parts go further than they should, said by the call that puts them in (round 34):

- past the plot the model is built within (reserve(mine=True)) - or, with none kept, past the base the scene
  stands on (the plates 8 x 8 studs or larger at its bottom): a doorman's hand half a stud past his block's
  plot, leaves over the baseplate's edge, a chair's back into the next plot. Round 33's builders met these in
  review() or bring_in() long after - "a plot-bounds guard" was one builder's most missed, and the site
  planner's merge found a hand 0.4 LDU out by a box search on every side;
- in the way of a storey lifting off: a part of the main model (a plant on the pavement, a window shopper's
  hand) over the outline of a building's storey - the storey, lifted straight up, runs into it. Round 33's
  builder of block A met it at lift_off(), after the plants and figures were in ("placement doesn't check the
  path a storey lifts along").

Both look at the new parts alone (their own boxes, then their shapes against the few parts under them), on the
boxes the call has just made - a 13,900-part city centre pays for no box twice."""
from __future__ import annotations

import numpy as np

STOREY_PARTS = 30          # a placed submodel this big, as wide as 8 x 8 studs: a storey, a roof, a building
STOREY_SPAN = 159.0
STOREY_UP = 48.0           # and its bottom this far over the model's (two bricks): a ground floor does not lift off


def plot_extent(s):
    """(x0, x1, z0, z1) in LDU of the plot the main model is built within, or None."""
    mdl = s.models.get(s.main)
    p = getattr(mdl, "plot", None) if mdl is not None else None
    if not p:
        return None
    i0, k0, i1, k1 = p
    return (20.0 * i0, 20.0 * (i1 + 1), 20.0 * k0, 20.0 * (k1 + 1))


def in_main(s, model, ids) -> set:
    """The ids in the main model of these ids of `model`: themselves in the main model, and each placing of a
    submodel - p40.p17 for p17 of a storey placed as p40 (as scene.M_past finds them)."""
    mname = s._model_name(model) if model else s.main
    ids = {str(x) for x in ids}
    if mname == s.main:
        return ids
    tops = {x.split(".")[0] for x in ids}
    _, owners = s._parts(s.main)
    heads, out = {}, set()
    for o in owners:
        ps = o.split(".")
        for i in range(1, len(ps)):
            if ps[i] not in tops:
                continue
            head = ".".join(ps[:i])
            if head not in heads:
                try:
                    _, r_, _ = s.locate(head)
                    heads[head] = s._model_name(r_.name) == mname
                except KeyError:
                    heads[head] = False
            if heads[head]:
                out.add(".".join(ps[:i + 1]))
                break
    return out


def _mine(owners, only: set) -> list:
    out = []
    for k, o in enumerate(owners):
        ps = (o or "").split(".")
        if any(".".join(ps[:j]) in only for j in range(1, len(ps) + 1)):
            out.append(k)
    return out


def storeys(s, lo, hi, owners) -> dict:
    """The placed submodels, at any depth, that could lift off as a storey does: {their id in the main model:
    [instance indices]} - STOREY_PARTS parts or more, as wide and as deep as 8 studs, standing two bricks or more
    over the model's bottom (a ground floor on the base, a block on its own baseplate, does not lift off: the
    storeys over it do), and with no such submodel inside them (a building whose storeys are submodels of their
    own is no storey itself: its storeys are)."""
    ok = np.isfinite(lo).all(1)
    if not ok.any():
        return {}
    bottom = float(hi[ok, 1].max())                      # (y down: the lowest point is the largest y)
    by: dict = {}
    for k, o in enumerate(owners):
        if not ok[k] or not o or "." not in o:
            continue
        ps = o.split(".")
        for j in range(1, len(ps)):
            by.setdefault(".".join(ps[:j]), []).append(k)
    cand = {}
    for h, ks in by.items():
        if len(ks) < STOREY_PARTS:
            continue
        ks_ = np.asarray(ks)
        L, H = lo[ks_].min(0), hi[ks_].max(0)
        if H[0] - L[0] >= STOREY_SPAN and H[2] - L[2] >= STOREY_SPAN and H[1] < bottom - STOREY_UP:
            cand[h] = ks
    return {h: ks for h, ks in cand.items() if not any(o_.startswith(h + ".") for o_ in cand)}


def lift_blockers(s, only: set, limit: int = 8) -> list:
    """New parts of the main model (ids there: `only`) that a storey placed in it would run into lifted straight
    up: each with the storey, its part that meets it and after how many LDU. A new part inside a storey is that
    storey's own, and in no way of a storey under its own (the storey above lifts first, top first)."""
    insts, owners, lo, hi = s._boxes(s.main)
    mine = [k for k in _mine(owners, only) if np.isfinite(lo[k]).all()]
    if not mine:
        return []
    st = storeys(s, lo, hi, owners)
    if not st:
        return []
    import copy
    from .collide import Collider
    scope = s.doc().scope
    col = Collider(lambda ins: scope.flat(ins.part), s.an.cache)
    key = lambda k: s.an._key(scope, insts[k].part)
    rows, said = [], set()
    # (each storey's bottom: a new part of a storey standing higher than another is lifted off first, so it is in
    # no way of that one - a post office's designer was told so of nearly every part of its second floor's,
    # against the floor under it; round 34)
    # (by the middle of its parts' undersides, not the lowest of them: a tower's third floor with a part or two
    # reaching down past the floor under it heard of that floor on every slab it laid - round 35)
    bot = {h: float(np.median(hi[np.asarray(ks), 1])) for h, ks in st.items()}
    # (a storey begun - its slab and nothing more, fewer parts than a storey is taken for - is the submodel it is
    # in all the same: standing higher than the storey under it, it lifts off first. A corner bookshop's second
    # floor's first slab was said to be in the first floor's way, round 37's Modular trial)
    sub_bot: dict = {}

    def bottom_of(pre):
        if pre not in sub_bot:
            ks_ = [j for j, o_ in enumerate(owners) if o_ and o_.startswith(pre + ".") and np.isfinite(hi[j]).all()]
            sub_bot[pre] = float(np.median(hi[np.asarray(ks_), 1])) if ks_ else None
        return sub_bot[pre]

    for k in mine:
        o_k = owners[k] or ""
        own_ = next((h2 for h2 in st if o_k.startswith(h2 + ".")), None)
        in_ = o_k.rsplit(".", 1)[0] if "." in o_k else None
        for h, ks in st.items():
            if (k, h) in said or o_k.startswith(h + "."):
                continue
            if own_ is not None and bot[own_] < bot[h] - 0.5:
                continue                    # (its own storey stands higher: it lifts off first)
            if own_ is None and in_ is not None and not h.startswith(in_ + ".") and \
                    (bottom_of(in_) or np.inf) < bot[h] - 0.5:
                continue                    # (so does the submodel it is in, a storey begun)
            qs = np.asarray(ks)
            # its parts under this one: across its box (in x and z) and with their tops below its top (y down)
            sel = qs[(lo[qs, 0] < hi[k, 0] - 0.5) & (hi[qs, 0] > lo[k, 0] + 0.5) & (lo[qs, 2] < hi[k, 2] - 0.5)
                     & (hi[qs, 2] > lo[k, 2] + 0.5) & (lo[qs, 1] > lo[k, 1] + 0.5)]
            if not len(sel):
                continue
            # nearest first: the one whose top is closest under it
            sel = sel[np.argsort(lo[sel, 1])][:24]
            hit = None
            for q in sel:
                q = int(q)
                if col.test(insts[q], insts[k], key(q), key(k), delta=0.45) is not None:
                    continue                    # (touching already: a collision, said by the check)
                far = float(hi[q, 1] - lo[k, 1]) + 1.0      # until its bottom has passed this part's top
                step = float(np.clip(0.8 * (hi[q, 1] - lo[q, 1]), 1.5, 24.0))
                d = 1.5
                while d <= far:
                    mv = copy.copy(insts[q])
                    mv.m = insts[q].m.copy()
                    mv.m[1, 3] -= d                  # (up is -y)
                    if col.test(mv, insts[k], key(q), key(k), delta=0.45) is not None:
                        hit = (q, d)
                        break
                    d += step
                if hit:
                    break
            if hit:
                q, d = hit
                said.add((k, h))
                try:
                    nm = str(s.locate(h)[1].name)
                except Exception:
                    nm = h
                rows.append(dict(part=owners[k], what=insts[k].part.removesuffix(".dat"), storey=h, storey_is=nm,
                                 its_part=owners[q], after_ldu=round(d, 1)))
                if len(rows) >= limit:
                    return rows
    return rows


def below_the_base(s, only: set):
    """New parts (ids in the main model: `only`) that reach down past the underside of the base the scene stands
    on - a fishing rod held down through a table and the baseplate under it (round 33's harbour: said by nothing
    until review() found the scene did not stand): [{id, part, ldu}] or None. No base, nothing said: a car's
    wheels go under its body."""
    from .scene import _base_mask
    insts, owners, lo, hi = s._boxes(s.main)
    mine = _mine(owners, only)
    if not mine:
        return None
    lo2, hi2 = lo.copy(), hi.copy()
    lo2[mine], hi2[mine] = np.nan, np.nan
    base = _base_mask(lo2, hi2)
    if base is None or not base.any():
        return None
    under = float(hi2[base, 1].max())                    # (y down: the base's underside)
    rows = []
    for k in mine:
        if np.isfinite(hi[k]).all() and hi[k, 1] > under + 0.5:
            rows.append(dict(id=owners[k], part=insts[k].part.removesuffix(".dat"), ldu=round(float(hi[k, 1] - under), 1)))
    return rows or None


def say(s, model, ids, reply: dict, scene_said: bool) -> dict:
    """What to put first in a reply that put `ids` into `model`: `past_the_plot` (a plot kept) or `past_the_base`
    (none kept; not where a scene tool said `reaches_past_the_base` already), and `in_a_storeys_way_up`."""
    from .mcp_server import _past_the_base
    only = in_main(s, model, ids)
    if not only:
        return {}
    out = {}
    ext = plot_extent(s)
    if ext is not None or not scene_said:
        past = _past_the_base(s, s.main, only=only, extent=ext)
        if past:
            key = "past_the_plot" if ext is not None else "past_the_base"
            row = dict(n=past["n"], parts=past["parts"][:8], what=past["what"],
                       how=(past["how"] + (" - the plot is reserve(mine=True)'s" if ext is not None else "")))
            if past.get("all_ids"):
                row["all_ids"] = past["all_ids"]
            out[key] = row
    try:
        dn = below_the_base(s, only)
    except Exception:
        dn = None
    if dn:
        out["below_the_base"] = dict(parts=dn[:8], what="these new parts reach down past the underside of the base the "
                                                       "scene stands on (`ldu`: how far) - through what is under them: "
                                                       "turn them (a held thing: attach(..., hang=)) or move them up")
    try:
        bl = lift_blockers(s, only)
    except Exception:
        bl = []
    if bl:
        out["in_a_storeys_way_up"] = dict(
            parts=bl, what="lifted straight up, a storey placed here runs into these new parts (`after_ldu`: how far "
                           "it goes first): if it is to lift off, move them off its outline or put them in it - "
                           "lift_off() says the same of the whole")
    return out
