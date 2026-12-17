"""What the official sets of a LEGO theme are made of: its sets, the parts most of them use and in what colours, its
palette, what kinds of parts it is built of, and the parts that mark it - used far more in its sets than in LEGO's
sets at large. From Rebrickable's public tables in data/ (themes, sets, inventories and inventory_parts, fetched by
scripts/bootstrap.sh and not distributed with brickcad).

Round 37: each of eight themes has a skill (skills/lego-*/SKILL.md) that tells a designer how the theme builds; this
says in numbers what its sets are made of, and does so for any theme, not only those eight.

Counting: one inventory per set (its first version), spare parts left out, and sets of fewer than MIN_PARTS parts
left out (a key chain, a magnet or a pen says nothing of how a theme builds). A printed part counts as the part it is
printed on (Rebrickable's "P" relation), so a printed tile is a tile. A part's `in_sets` is the share of the theme's
sets that have it. Its `lift` is that share divided by its share among all sets: 1 is what LEGO does anyway, 5 is a
part this theme takes up five times as often."""
from __future__ import annotations

import collections
import csv
import gzip
import json
import re

from .config import paths

TABLES = ("themes", "sets", "inventories", "inventory_parts")
MIN_PARTS = 20

# what people call a theme -> Rebrickable's theme ids (several: their sets together). The Chinese names are the
# ones fans in China use (城市组 is LEGO City, 机械组 Technic)
ALIASES = {
    "city": [52], "城市组": [52], "城市": [52], "乐高城市": [52],
    "modular": [155], "modular buildings": [155], "modulars": [155], "街景": [155], "街景模块": [155],
    "模块化建筑": [155], "模块街景": [155],
    "technic": [1], "机械组": [1], "科技": [1],
    "speed champions": [601], "超级赛车": [601], "超级赛车系列": [601],
    "architecture": [252], "建筑组": [252], "建筑系列": [252],
    "botanicals": [769], "botanical": [769], "botanical collection": [769], "植物": [769], "植物系列": [769],
    "star wars": [158], "星球大战": [158], "星战": [158],
    # the trains of LEGO's train lines (9V, RC, 12V ...) and of City since 2006
    "train": [233, 66], "trains": [233, 66], "火车": [233, 66], "city trains": [66],
}
# the skill that tells a designer how the theme builds (skills/<name>/SKILL.md in the brickcad repository)
SKILLS = {52: "lego-city", 155: "lego-modular-buildings", 1: "lego-technic", 601: "lego-speed-champions",
          252: "lego-architecture", 769: "lego-botanicals", 158: "lego-star-wars", 233: "lego-trains",
          66: "lego-trains"}

# Rebrickable's numbers for parts LDraw numbers otherwise, or draws as one (theme() gives the LDraw one as
# `ldraw`): the train bogie plate with the 5 mm pin, in nearly half the train sets, read "not in LDraw"; the
# Technic differential in a quarter of the sets since 2015 (closed centre, 62821b) is LDraw's 62821 (round 37)
RB_LDRAW = {"4025": "4092b", "62821a": "62821", "62821b": "62821", "62821c": "62821"}

_T = None


def _table_paths():
    d = paths().ldraw.parent
    return {t: d / f"rebrickable_{t}.csv.gz" for t in TABLES}


def available() -> str | None:
    """None when the four tables are in data/, else what is missing (said to the agent as it is)."""
    miss = [p.name for p in _table_paths().values() if not p.exists()]
    if miss:
        return ("Rebrickable's tables " + ", ".join(miss) + " are not in data/ - scripts/bootstrap.sh fetches them "
                "(cdn.rebrickable.com, public)")
    return None


class Tables:
    """The four tables, read once (a few seconds) and kept as arrays in the cache folder until a table changes."""

    def __init__(self):
        import numpy as np
        tp = _table_paths()
        self.themes: dict[int, tuple[str, int | None]] = {}
        with gzip.open(tp["themes"], "rt", encoding="utf-8", errors="replace") as fh:
            for r in csv.DictReader(fh):
                self.themes[int(r["id"])] = (r["name"], int(r["parent_id"]) if r["parent_id"] else None)
        self.kids = collections.defaultdict(list)
        for i, (_, par) in self.themes.items():
            if par is not None:
                self.kids[par].append(i)
        # sets: number -> (name, year, theme, parts)
        self.sets: dict[str, tuple[str, int, int, int]] = {}
        with gzip.open(tp["sets"], "rt", encoding="utf-8", errors="replace") as fh:
            for r in csv.DictReader(fh):
                try:
                    self.sets[r["set_num"]] = (r["name"], int(r["year"]), int(r["theme_id"]), int(r["num_parts"]))
                except (KeyError, ValueError):
                    pass
        stamp = "|".join(f"{p.name}:{p.stat().st_mtime_ns}:{p.stat().st_size}" for p in tp.values())
        cache = paths().cache / "themes_v1.npz"
        side = paths().cache / "themes_v1.json"
        got = None
        if cache.exists() and side.exists():
            try:
                meta = json.loads(side.read_text(encoding="utf-8"))
                if meta.get("stamp") == stamp:
                    z = np.load(cache)
                    got = meta, z
            except (OSError, ValueError):
                got = None
        if got is None:
            meta, arrays = self._read(tp, stamp)
            try:
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(cache, **arrays)
                side.write_text(json.dumps(meta), encoding="utf-8")
            except OSError:
                pass
            z = arrays
        else:
            meta, z = got
        self.set_nums: list[str] = meta["sets"]                  # the sets with an inventory, by index
        self.parts: list[str] = meta["parts"]                    # part numbers (printed ones as their plain part)
        self.names: dict[str, str] = meta["names"]
        self.printed: dict[str, int] = {k: int(v) for k, v in meta.get("printed", {}).items()}
        self.row_set = np.asarray(z["row_set"])
        self.row_part = np.asarray(z["row_part"])
        self.row_colour = np.asarray(z["row_colour"])
        self.row_qty = np.asarray(z["row_qty"])
        self.row_printed = np.asarray(z["row_printed"])
        self.set_index = {s: k for k, s in enumerate(self.set_nums)}
        self.part_index = {p: k for k, p in enumerate(self.parts)}
        self._all = None

    @staticmethod
    def _read(tp, stamp):
        import numpy as np
        from .catalog import rebrickable_colours, rebrickable_names
        first: dict[str, tuple[int, int]] = {}                   # set -> (version, inventory id)
        with gzip.open(tp["inventories"], "rt", encoding="utf-8", errors="replace") as fh:
            for r in csv.DictReader(fh):
                try:
                    v, i, s = int(r["version"]), int(r["id"]), r["set_num"]
                except (KeyError, ValueError):
                    continue
                if s not in first or v < first[s][0]:
                    first[s] = (v, i)
        set_of_inv = {i: s for s, (_, i) in first.items()}
        # a printed part is the part it is printed on: Rebrickable's relationships, "P,<printed>,<plain>"
        plain: dict[str, str] = {}
        rel = tp["themes"].parent / "rebrickable_part_relationships.csv.gz"
        if rel.exists():
            try:
                with gzip.open(rel, "rt", encoding="utf-8", errors="replace") as fh:
                    for r in csv.DictReader(fh):
                        if r.get("rel_type") == "P":
                            plain[r["child_part_num"].lower()] = r["parent_part_num"].lower()
            except (OSError, KeyError, csv.Error):
                pass
        to_ld = rebrickable_colours()
        sets, set_idx, parts, part_idx = [], {}, [], {}
        rows_s, rows_p, rows_c, rows_q, rows_pr = [], [], [], [], []
        with gzip.open(tp["inventory_parts"], "rt", encoding="utf-8", errors="replace") as fh:
            for r in csv.DictReader(fh):
                try:
                    s = set_of_inv.get(int(r["inventory_id"]))
                except (KeyError, ValueError):
                    continue
                if s is None or str(r.get("is_spare", "")).lower() in ("t", "true", "1"):
                    continue
                c = r["color_id"]
                if to_ld:
                    if c not in to_ld:
                        continue
                    c = to_ld[c]
                try:
                    c, q = int(c), int(r["quantity"])
                except ValueError:
                    continue
                p = r["part_num"].lower()
                pr = 0
                for _ in range(3):
                    if p in plain:
                        p, pr = plain[p], 1
                    else:
                        break
                if s not in set_idx:
                    set_idx[s] = len(sets)
                    sets.append(s)
                if p not in part_idx:
                    part_idx[p] = len(parts)
                    parts.append(p)
                rows_s.append(set_idx[s])
                rows_p.append(part_idx[p])
                rows_c.append(c)
                rows_q.append(q)
                rows_pr.append(pr)
        nm = rebrickable_names()
        names = {p: nm.get(p, "") for p in parts}
        meta = dict(stamp=stamp, sets=sets, parts=parts, names=names)
        arrays = dict(row_set=np.array(rows_s, np.int32), row_part=np.array(rows_p, np.int32),
                      row_colour=np.array(rows_c, np.int32), row_qty=np.array(rows_q, np.int32),
                      row_printed=np.array(rows_pr, np.int8))
        return meta, arrays

    # -- themes --------------------------------------------------------------------------------------------------
    def path(self, i: int) -> str:
        out = []
        while i is not None and i in self.themes:
            out.append(self.themes[i][0])
            i = self.themes[i][1]
        return " / ".join(reversed(out))

    def subtree(self, i: int) -> list[int]:
        out, todo = [], [i]
        while todo:
            j = todo.pop()
            out.append(j)
            todo.extend(self.kids.get(j, []))
        return out

    def find(self, name) -> tuple[list[int], list[str]]:
        """The theme ids a name stands for, and (when it stands for none, or for several no one would mean together)
        the candidates to choose from. Several names joined by "+" stand for their sets together."""
        if isinstance(name, int) or (isinstance(name, str) and name.strip().isdigit()):
            i = int(name)
            return ([i], []) if i in self.themes else ([], [])
        ids, cands = [], []
        for part in [x.strip() for x in str(name).split("+") if x.strip()]:
            key = re.sub(r"\s+", " ", part.lower().replace("_", " ").replace("-", " "))
            # "City/Fire" is "City / Fire" (a skill wrote it so, and was told there is no such theme; round 37)
            key = re.sub(r"\s*/\s*", " / ", key).strip()
            if key in ALIASES and any(i in self.themes for i in ALIASES[key]):
                ids += [i for i in ALIASES[key] if i in self.themes]
                continue
            exact = [i for i in self.themes if self.path(i).lower() == key]
            if not exact:
                exact = [i for i, (n, _) in self.themes.items() if n.lower() == key]
                roots = [i for i in exact if self.themes[i][1] is None]
                if roots:
                    exact = roots[:1]
            if len(exact) == 1:
                ids += exact
                continue
            pool = exact or [i for i in self.themes if key in self.path(i).lower()]
            if not pool:
                # ("Technics", "Speed Champion", "Botanical Collection"): the names nearest it
                import difflib
                near = difflib.get_close_matches(key, sorted({n.lower() for n, _ in self.themes.values()}
                                                             | set(ALIASES)), n=6, cutoff=0.6)
                for w in near:
                    pool += [i for i in ALIASES.get(w, []) if i in self.themes]
                    pool += [i for i, (n, _) in self.themes.items() if n.lower() == w]
            pool = list(dict.fromkeys(pool))
            pool.sort(key=lambda i: -self.n_sets(i))
            cands += [self.path(i) for i in pool[:12]]
        return (sorted(set(ids)), []) if ids and not cands else ([], cands)

    def n_sets(self, i: int) -> int:
        th = set(self.subtree(i))
        return sum(1 for s in self.set_nums if self.sets.get(s, ("", 0, -1, 0))[2] in th)

    # -- what sets are made of -----------------------------------------------------------------------------------
    def sets_of(self, ids, since=None, until=None, min_parts=MIN_PARTS) -> list[int]:
        th = set()
        for i in ids:
            th |= set(self.subtree(i))
        out = []
        for k, s in enumerate(self.set_nums):
            nm, yr, t, n = self.sets.get(s, ("", 0, -1, 0))
            if t in th and n >= min_parts and (since is None or yr >= since) and (until is None or yr <= until):
                out.append(k)
        return out

    def _mask(self, set_ids):
        import numpy as np
        want = np.zeros(len(self.set_nums), bool)
        want[np.asarray(set_ids, np.int64)] = True
        return want[self.row_set]

    def all_sets_using(self):
        """Per part: how many of all sets (of MIN_PARTS parts and more) have it - the baseline of `lift`."""
        import numpy as np
        if self._all is None:
            big = [k for k, s in enumerate(self.set_nums) if self.sets.get(s, ("", 0, 0, 0))[3] >= MIN_PARTS]
            m = self._mask(big)
            key = np.unique(self.row_set[m].astype(np.int64) * len(self.parts) + self.row_part[m])
            self._all = (np.bincount((key % len(self.parts)).astype(np.int64), minlength=len(self.parts)), len(big))
        return self._all

    def stats(self, set_ids):
        """Per part: sets having it, pieces; per colour: pieces; per (part, colour): pieces - over the given sets."""
        import numpy as np
        m = self._mask(set_ids)
        P = len(self.parts)
        rs, rp, rc, rq = self.row_set[m], self.row_part[m], self.row_colour[m], self.row_qty[m]
        key = np.unique(rs.astype(np.int64) * P + rp)
        using = np.bincount((key % P).astype(np.int64), minlength=P)
        pieces = np.bincount(rp, weights=rq, minlength=P)
        cu, inv = np.unique(rc, return_inverse=True)
        cq = np.bincount(inv, weights=rq)
        colours = {int(c): float(q) for c, q in zip(cu, cq)}
        printed = float(self.row_qty[m][self.row_printed[m] > 0].sum())
        return dict(rows=m, using=using, pieces=pieces, colours=colours, printed=printed)


def tables() -> Tables:
    global _T
    if _T is None:
        _T = Tables()
    return _T


def _kind(name: str) -> str:
    from .style import kind
    n = (name or "").lower()
    if n.startswith("sticker"):
        return "sticker"
    return kind(name or "")


def describe(name: str = "", kind: str = "", part: str = "", colour: str = "", since: int | None = None,
             until: int | None = None, top: int = 25, colour_name=None, colour_code=None, has_part=None) -> dict:
    """See mcp_server.theme for what it answers. colour_name(code) and colour_code(name) come from the session's
    colours; has_part(number) says whether brickcad's parts library has the part."""
    import numpy as np
    why = available()
    if why:
        return dict(error=why)
    T = tables()
    cn = colour_name or (lambda c: str(c))
    if not name:
        roots = [i for i, (_, par) in T.themes.items() if par is None]
        rows = sorted(((T.n_sets(i), i) for i in roots), reverse=True)
        return dict(themes=[dict(theme=T.themes[i][0], id=i, sets=n,
                                 **({"skill": SKILLS[i]} if i in SKILLS else {})) for n, i in rows[:40] if n],
                    with_skills={T.path(i): s for i, s in SKILLS.items() if i in T.themes},
                    note="theme(name) for what a theme's sets are made of; ALIASES take Chinese names too "
                         "(城市组, 机械组, 超级赛车, 建筑组, 植物, 星球大战, 火车, 街景)")
    ids, cands = T.find(name)
    if not ids:
        return dict(error=f"no theme {name!r}" + (": did you mean one of these?" if cands else ""),
                    candidates=cands)
    set_ids = T.sets_of(ids, since, until)
    if not set_ids:
        return dict(theme=" + ".join(T.path(i) for i in ids), sets=0,
                    error=f"no set of {MIN_PARTS} parts or more in it" + (" in those years" if since or until else ""))
    st = T.stats(set_ids)
    n = len(set_ids)
    all_using, n_all = T.all_sets_using()
    using, pieces = st["using"], st["pieces"]
    total = float(pieces.sum()) or 1.0
    share = using / n
    base = np.maximum(all_using, 1) / n_all
    lift = share / base
    years = sorted(T.sets[T.set_nums[k]][1] for k in set_ids)
    sizes = sorted(T.sets[T.set_nums[k]][3] for k in set_ids)
    q = lambda v, f: v[min(len(v) - 1, int(f * len(v)))]
    nm = T.names
    has = has_part or (lambda p: None)

    def row(k, with_colours=True):
        p = T.parts[k]
        d = dict(part=p, name=nm.get(p, ""), in_sets=round(float(share[k]), 3), pieces=int(pieces[k]),
                 lift=round(float(lift[k]), 1))
        h = has(p)
        if h is False:
            d["in_ldraw"] = False
        elif isinstance(h, str):
            d["ldraw"] = h
        if with_colours:
            m = st["rows"] & (T.row_part == k)
            cu, inv = np.unique(T.row_colour[m], return_inverse=True)
            cq = np.bincount(inv, weights=T.row_qty[m])
            order = np.argsort(-cq)
            d["colours"] = [cn(int(cu[j])) for j in order[:5]]
        return d
    kinds = collections.Counter()
    for k in np.nonzero(pieces)[0]:
        kinds[_kind(nm.get(T.parts[k], ""))] += float(pieces[k])
    themes_ = [T.path(i) for i in ids]
    subs = []
    for i in ids:
        for j in T.subtree(i)[1:]:
            c = sum(1 for k in set_ids if T.sets[T.set_nums[k]][2] == j)
            if c:
                subs.append((c, T.path(j)))
    out = dict(theme=" + ".join(themes_), sets=n, years=[years[0], years[-1]], median_year=q(years, 0.5),
               parts_per_set=dict(median=q(sizes, 0.5), middle_half=[q(sizes, 0.25), q(sizes, 0.75)],
                                  most=sizes[-1]))
    if subs:
        out["sub_themes"] = [dict(theme=t, sets=c) for c, t in sorted(subs, reverse=True)[:12]]
    sk = sorted({SKILLS[i] for i in ids if i in SKILLS})
    if sk:
        out["skill"] = sk[0] if len(sk) == 1 else sk
    code = None
    if colour:
        try:
            code = colour_code(colour) if colour_code else int(colour)
        except Exception:
            return dict(error=f"no colour {colour!r}: colours({colour!r}) lists the names")
    if part:
        p = part.lower().removesuffix(".dat")
        k = T.part_index.get(p)
        if k is None:
            stem = re.match(r"^(\d+)", p)
            alts = [x for x in T.parts if stem and re.match(rf"^{stem.group(1)}[a-z]?$", x)]
            k = max(alts, key=lambda x: using[T.part_index[x]], default=None)
            k = T.part_index[k] if k is not None else None
        if k is None or not using[k]:
            d0 = dict(out, part=part, in_sets=0, note=f"no set of {out['theme']} has {part} (as itself or printed)")
            # the parts of a like name its sets do use: an official model file drew the bouquet's stem sleeve as
            # 26287 (four round walls), the sets have 42195 (two flat) - "no set has 26287" left a designer
            # without the sleeve (round 37)
            w0 = re.findall(r"[a-z0-9]+", re.split(r"[\[(]", nm.get(p, "") or (nm.get(T.parts[k], "") if k is not None
                                                                                else ""))[0].lower())
            if len(w0) >= 2:
                like_ = []
                for kk in np.nonzero(using)[0]:
                    w_ = re.findall(r"[a-z0-9]+", nm.get(T.parts[kk], "").lower())
                    n_ = next((i for i, (a_, b_) in enumerate(zip(w0, w_)) if a_ != b_), min(len(w0), len(w_)))
                    if n_ >= max(2, len(w0) - 1):
                        like_.append((n_, float(share[kk]), kk))
                if like_:
                    d0["its_sets_use"] = [row(kk, with_colours=True) for _, _, kk in sorted(like_, reverse=True)[:4]]
                    d0["note"] += f" - of a like name its sets use {', '.join(r_['part'] for r_ in d0['its_sets_use'])}"
            return d0
        d = row(k)
        m = st["rows"] & (T.row_part == k)
        cu, inv = np.unique(T.row_colour[m], return_inverse=True)
        cq = np.bincount(inv, weights=T.row_qty[m])
        d["colours"] = [dict(colour=cn(int(c)), share=round(float(x / cq.sum()), 3)) for c, x in
                        sorted(zip(cu, cq), key=lambda t: -t[1])[:10]]
        per_set = collections.Counter()
        for s_, q_ in zip(T.row_set[m], T.row_qty[m]):
            per_set[int(s_)] += int(q_)
        yrs = sorted(T.sets[T.set_nums[s_]][1] for s_ in per_set)
        d["years"] = [yrs[0], yrs[-1]]
        d["sets_using_most"] = [dict(set=T.set_nums[s_], name=T.sets[T.set_nums[s_]][0],
                                     year=T.sets[T.set_nums[s_]][1], pieces=c)
                                for s_, c in per_set.most_common(8)]
        d["per_set_using_it"] = round(float(pieces[k]) / max(int(using[k]), 1), 1)
        return dict(out, part_in_theme=d)
    pool = np.nonzero(using)[0]
    pool = [k for k in pool if _kind(nm.get(T.parts[k], "")) != "sticker"]
    if kind:
        words = [w for w in re.split(r"[\s,]+", kind.lower()) if w]
        pool = [k for k in pool if all(w in (nm.get(T.parts[k], "") or "").lower() or w == _kind(nm.get(T.parts[k], ""))
                                       for w in words)]
        if not pool:
            # (kind="transparent" gave parts: [] and nothing more - an Architecture designer took it for "none",
            # round 37)
            ks = sorted({_kind(nm.get(T.parts[k], "")) for k in np.nonzero(using)[0]} - {"sticker", ""})
            out["parts"] = []
            out["no_part_of_that_kind"] = (
                f"no part of its sets is of kind {kind!r} or has {'all those words' if len(words) > 1 else 'that word'} "
                f"in its name (Rebrickable's names). kind= takes one of its kinds - {', '.join(ks)} - or words of a "
                "part's name (\"tile\", \"slope curved\", \"wheel\"); a colour goes in colour= (\"Trans_Clear\")")
            return out
    if code is not None:
        m_c = st["rows"] & (T.row_colour == code)
        in_c = np.bincount(T.row_part[m_c], weights=T.row_qty[m_c], minlength=len(T.parts))
        pool = [k for k in pool if in_c[k] > 0]
        pool.sort(key=lambda k: -in_c[k])
        out["in_colour"] = dict(colour=cn(code), share_of_pieces=round(float(in_c.sum() / total), 3),
                                parts=[dict(row(k, False), pieces_in_colour=int(in_c[k])) for k in pool[:top]])
        return out
    pool.sort(key=lambda k: (-share[k], -pieces[k]))
    if not kind:
        cols = sorted(st["colours"].items(), key=lambda t: -t[1])
        out["palette"] = [dict(colour=cn(c), share=round(v / total, 3)) for c, v in cols[:14] if v / total >= 0.005]
        out["kinds"] = {k: round(v / total, 3) for k, v in kinds.most_common() if v / total >= 0.005}
        out["printed_share"] = round(st["printed"] / total, 3)
    out["parts_most_sets_use" if not kind else "parts"] = [row(k) for k in pool[:top]]
    # the parts that mark it: in a good share of its sets, and far more often than in LEGO's sets at large
    floor = max(0.05, 3.0 / n)
    marks = [k for k in pool if share[k] >= floor and lift[k] >= 2.0]
    marks.sort(key=lambda k: -lift[k] * min(1.0, share[k] / 0.15))
    if marks:
        out["parts_that_mark_it"] = [row(k) for k in marks[:max(8, top // 2)]]
    out["read"] = (f"in_sets: share of its {n} sets (of {MIN_PARTS} parts or more, first inventory, spares left out) "
                   "that have the part, printed versions counted as the part; lift: that share over its share in "
                   f"all {n_all} sets - 1 is what LEGO does anyway. Rebrickable's numbers: most are LDraw's too "
                   "(ldraw: the number LDraw draws it as, where that differs; in_ldraw false where brickcad's library "
                   "has no part of that number - parts_search by its name). kind=, colour=, part=, since=/until= "
                   "narrow it")
    return out


def omr_models(ids, root=None) -> list[str]:
    """The official models of the LDraw OMR in corpus/omr that belong to these themes (file names), if the corpus
    is here - for measuring how a theme's sets are built."""
    from pathlib import Path
    T = tables()
    d = Path(root) if root else Path(__file__).resolve().parents[2] / "corpus" / "omr"
    if not d.is_dir():
        return []
    th = set()
    for i in ids:
        th |= set(T.subtree(i))
    out = []
    for f in sorted(d.glob("*.mpd")):
        s = T.sets.get(f.stem)
        if s and s[2] in th:
            out.append(f.name)
    return out
