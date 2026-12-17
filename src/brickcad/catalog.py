"""Finding parts: a title index over the LDraw library with simple ranked keyword search."""
from __future__ import annotations

import json
import os
import re

from pathlib import Path

from .config import paths

_WORD = re.compile(r"[a-z]+|\d+(?:\.\d+)?")
_ALIASES = {"tire": "tyre", "tires": "tyre", "tyres": "tyre", "wheels": "wheel", "gears": "gear",
            "beams": "beam", "liftarm": "beam", "liftarms": "beam", "bricks": "brick", "plates": "plate",
            "tiles": "tile", "axles": "axle", "pins": "pin", "connector": "connector", "slopes": "slope",
            "panels": "panel", "x": "x"}


def _write(path: Path, text: str) -> None:
    """A cache file written whole or not at all: the cache is shared by every brickcad on the computer (several
    agents at once), so it goes into a file of this writer's own first and is then put in place."""
    import threading
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(text)
        tmp.replace(path)
    except OSError:
        pass


def _words(s: str) -> list[str]:
    return [_ALIASES.get(w, w) for w in _WORD.findall(s.lower())]


_VARIANT = re.compile(r"^(\d+)([a-z])?$")
_RB_NAMES: dict | None = None


def rebrickable_names() -> dict:
    """Part number -> Rebrickable's name for it, when its public parts table is in data/ (else {}). Its names
    say things LDraw's titles leave out: which pins have friction ridges."""
    global _RB_NAMES
    if _RB_NAMES is None:
        import csv
        import gzip
        _RB_NAMES = {}
        f = paths().ldraw.parent / "rebrickable_parts.csv.gz"
        if f.exists():
            try:
                with gzip.open(f, "rt", encoding="utf-8", errors="replace") as fh:
                    for r in csv.DictReader(fh):
                        _RB_NAMES[r["part_num"].lower()] = r["name"]
            except (OSError, KeyError, csv.Error):
                pass
    return _RB_NAMES


_RB_COLOURS: dict | None = None


def rebrickable_colours() -> dict[str, int]:
    """Rebrickable's colour id -> the LDraw colour code of that colour. Most are the same number, but not all:
    Rebrickable's 41 is Trans-Light Blue (LDraw 43; LDraw's 41 is Trans_Medium_Blue, Rebrickable's 143),
    182 Trans-Orange (LDraw 57), 326 Olive Green (LDraw 330; LDraw's 326 is Yellowish_Green, Rebrickable's
    158), 1050 Coral (LDraw 353). Matched by number where the two give the colour the same RGB, else by name,
    else by number where the RGB is near, else the nearest RGB of the same transparency; a colour that matches
    nothing ("[No Color/Any Color]") is left out. Without data/rebrickable_colors.csv.gz: {} (the numbers are
    then taken as they are)."""
    global _RB_COLOURS
    if _RB_COLOURS is not None:
        return _RB_COLOURS
    import csv
    import gzip
    out: dict[str, int] = {}
    f = paths().ldraw.parent / "rebrickable_colors.csv.gz"
    cfg = paths().ldraw / "LDConfig.ldr"
    if not (f.exists() and cfg.exists()):
        _RB_COLOURS = out
        return out
    ld: dict[int, tuple] = {}
    try:
        for line in cfg.read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.match(r"\s*0\s+!COLOUR\s+(\S+)\s+CODE\s+(\d+)\s+VALUE\s+#([0-9A-Fa-f]{6})", line)
            if m:
                ld[int(m.group(2))] = (m.group(1), m.group(3).upper(), "ALPHA" in line)
        rows = list(csv.DictReader(gzip.open(f, "rt", encoding="utf-8", errors="replace")))
    except (OSError, csv.Error):
        _RB_COLOURS = out
        return out

    def norm(n):
        n = n.lower().replace("gray", "grey").replace("-", " ").replace("_", " ")
        n = re.sub(r"\blt\b", "light", n)
        n = re.sub(r"\bdk\b", "dark", n)
        return " ".join(n.split())
    rgb = lambda h: tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
    dist = lambda a, b: sum((x - y) ** 2 for x, y in zip(rgb(a), rgb(b))) ** 0.5
    byname = {norm(v[0]): k for k, v in ld.items()}
    for r in rows:
        try:
            i, nm, h, tr = int(r["id"]), r["name"], r["rgb"].strip().upper(), str(r["is_trans"]).lower() == "true"
            rgb(h)
        except (KeyError, ValueError):
            continue
        if nm.startswith("[") or i < 0 or i == 9999:
            continue                                    # "[Unknown]", "[No Color/Any Color]"
        if i in ld and ld[i][2] == tr and dist(h, ld[i][1]) <= 12:
            out[str(i)] = i
        elif norm(nm) in byname:
            out[str(i)] = byname[norm(nm)]
        elif i in ld and ld[i][2] == tr and dist(h, ld[i][1]) <= 60:
            out[str(i)] = i
        else:
            near = min((k for k, v in ld.items() if v[2] == tr), key=lambda k: dist(h, ld[k][1]), default=None)
            if near is not None and dist(h, ld[near][1]) <= 24:
                out[str(i)] = near
    _RB_COLOURS = out
    return out


class PartColours:
    """Which colours a part has been made in, and in how many set inventories. From Rebrickable's public
    inventory table when it is in data/ (rebrickable_inventory_parts.csv.gz - local, not distributed);
    otherwise from the part/colour pairs seen in official models (data/part_colours_omr.json, far fewer)."""

    def __init__(self):
        self.source = ""
        self.table: dict[str, dict[str, int]] = self._load()
        # ... and what official models show of a part the inventories do not list by itself: the top of a
        # turntable is in them only as half of the turntable (in the colour of the other half), and in 9
        # official models as itself, black
        self.seen: dict[str, dict[str, int]] = self._seen() if self.source.startswith("Rebrickable") else {}
        self._by_stem: dict[str, list[str]] = {}
        for k in self.table:
            m = _VARIANT.match(k)
            if m:
                self._by_stem.setdefault(m.group(1), []).append(k)

    def _load(self):
        import csv
        import gzip
        src = paths().ldraw.parent / "rebrickable_inventory_parts.csv.gz"
        # (v2: the colours by their LDraw codes - the first cache had Rebrickable's numbers as if they were
        # LDraw's, which they are not for Trans-Light Blue, Trans-Orange, Olive Green, Yellowish Green ...)
        # (v3: kept with the table's size and time as they were - a newer table fetched with the server's older
        # time was taken for the one cached: 105162, in 17 Speed Champions sets, "colours unknown"; round 37)
        cache = paths().cache / "part_colours_v3.json"
        if src.exists():
            self.source = "Rebrickable set inventories"
            st_ = src.stat()
            stamp = f"{st_.st_size}:{st_.st_mtime_ns}"
            if cache.exists():
                try:
                    got = json.loads(cache.read_text(encoding="utf-8"))
                    if got.get("stamp") == stamp:
                        return got["table"]
                except (ValueError, KeyError, AttributeError):
                    pass
            tab: dict[str, dict[str, int]] = {}
            to_ld = rebrickable_colours()
            try:
                with gzip.open(src, "rt", encoding="utf-8", errors="replace") as fh:
                    for r in csv.DictReader(fh):
                        c = r["color_id"]
                        if to_ld:
                            if c not in to_ld:
                                continue                # (no LDraw colour: "[No Color/Any Color]" and the like)
                            c = str(to_ld[c])
                        d = tab.setdefault(r["part_num"].lower(), {})
                        d[c] = d.get(c, 0) + 1
            except (OSError, KeyError, csv.Error):
                tab = {}
            if tab:
                _write(cache, json.dumps(dict(stamp=stamp, table=tab)))
                return tab
        f = Path(__file__).resolve().parent / "data" / "part_colours_omr.json"
        if f.exists():
            self.source = "official models in the LDraw OMR (incomplete)"
            return json.loads(f.read_text(encoding="utf-8"))
        return {}

    @staticmethod
    def _seen():
        f = Path(__file__).resolve().parent / "data" / "part_colours_omr.json"
        try:
            return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        except (OSError, ValueError):
            return {}

    def of(self, part: str) -> dict[int, int]:
        """colour code -> number of set inventories, for a part and its mould variants (3648a/3648b/3648 are
        one part to a builder)."""
        k = part.lower().removesuffix(".dat")
        keys = [k] if k in self.table else []
        m = _VARIANT.match(k)
        if m:
            keys = sorted(set(keys) | set(self._by_stem.get(m.group(1), [])))
        out: dict[int, int] = {}
        for key in keys:
            for c, n in self.table[key].items():
                try:
                    out[int(c)] = out.get(int(c), 0) + n
                except ValueError:
                    pass
        if not out:
            for c, n in self.seen.get(k, {}).items():
                try:
                    out[int(c)] = out.get(int(c), 0) + n
                except ValueError:
                    pass
        return out

    def known(self, part: str) -> bool:
        return bool(self.of(part))


ARMS_ON_A_TORSO = ("3818", "3819")      # minifig arms: sold on a torso (973), listed in the inventories as it


class Catalog:
    def __init__(self, lib):
        self.lib = lib
        self.entries = self._load()
        pop = Path(__file__).resolve().parent / "data" / "popularity.json"
        self.pop = json.loads(pop.read_text(encoding="utf-8")) if pop.exists() else {}
        self._add_other_names()
        self._pc = None
        self._bl = None

    # ---- which colours a part comes in
    def _numbers(self, part: str) -> set[str]:
        """The numbers a part goes by: its own, what LDraw moved it to, the BrickLink numbers its header
        names (LDraw's 32123b is BrickLink's and Rebrickable's 4265c; 59426 is 32209), and Rebrickable's
        mould variants."""
        if self._bl is None:
            self._bl = {}
            for e in self.entries:
                ids = set()
                for kw in e.get("kw", []):
                    m = re.match(r"(?i)\s*(?:bricklink|rebrickable)\s+([0-9a-z]+)\s*$", kw)
                    if m:
                        ids.add(m.group(1).lower())
                if ids:
                    self._bl[e["part"].lower()] = ids
            self._mould = {}
            self._within = {}
            import csv
            import gzip
            f = paths().ldraw.parent / "rebrickable_part_relationships.csv.gz"
            if f.exists():
                try:
                    with gzip.open(f, "rt", encoding="utf-8", errors="replace") as fh:
                        for r in csv.DictReader(fh):
                            if r["rel_type"] == "M":
                                a, b = r["child_part_num"].lower(), r["parent_part_num"].lower()
                                self._mould.setdefault(a, set()).add(b)
                                self._mould.setdefault(b, set()).add(a)
                            elif r["rel_type"] == "B":          # (a part of an assembly that is listed as one)
                                self._within.setdefault(r["child_part_num"].lower(), set()).add(r["parent_part_num"].lower())
                except (OSError, KeyError, csv.Error):
                    pass
        k = part.lower().removesuffix(".dat")
        out = {k}
        f = self.lib.file(k + ".dat")
        for _ in range(4):
            if f is None or not f.alias_of:
                break
            out.add(f.alias_of.lower().removesuffix(".dat"))
            f = self.lib.file(f.alias_of)
        for _ in range(2):
            for x in list(out):
                out |= self._bl.get(x, set()) | self._mould.get(x, set())
        return out

    def colours_of(self, part: str) -> dict[int, int]:
        """colour code -> number of set inventories the part appears in, in that colour ({}: not known at
        all - a new part, a printed one, or a number the inventories write differently)."""
        if self._pc is None:
            self._pc = PartColours()
        out: dict[int, int] = {}
        for k in self._numbers(part):
            for c, n in self._pc.of(k).items():
                out[c] = out.get(c, 0) + n
        # a torso is sold with its arms on, and the inventories list the torso: a dark purple (Medium_Lilac)
        # torso is in two sets, its arms in none - a market street's figure was told its arms were never made
        # in the torso's colour (round 33). The arms take the torso's colours too, where their own have not.
        if part.lower().removesuffix(".dat") in ARMS_ON_A_TORSO:
            for c, n in self.colours_of("973").items():
                out.setdefault(c, n)
        return out

    def listed_within(self, part: str) -> dict[str, dict[int, int]]:
        """The assemblies that set inventories list a part within: assembly number -> its colours, as
        colours_of() gives them. (The two halves of a turntable are in no inventory: the turntable is. A
        designer asked for the colours of 48168 and of 48452, was told nothing, and took a colour by guess.)"""
        if self._pc is None:
            self._pc = PartColours()
        out: dict[str, dict[int, int]] = {}
        for k in sorted(self._numbers(part)):
            for a in sorted(self._within.get(k, ())):
                c = self._pc.of(a)
                if c:
                    out[a] = c
        return out

    @property
    def colour_source(self) -> str:
        if self._pc is None:
            self._pc = PartColours()
        return self._pc.source

    def _add_other_names(self):
        """Parts lists (Rebrickable, BrickLink) name parts differently from LDraw titles ("Axle Pin 3L with
        Friction Ridges Lengthwise and 1L Axle" is LDraw's "Axle Pin Long with Friction with 2L Pin"). If
        Rebrickable's public parts table is in data/ (local only, not distributed), its names are searched
        too and shown as `also`."""
        import csv
        import gzip
        f = paths().ldraw.parent / "rebrickable_parts.csv.gz"
        if not f.exists():
            return
        names = {}
        try:
            with gzip.open(f, "rt", encoding="utf-8", errors="replace") as fh:
                for r in csv.DictReader(fh):
                    names[r["part_num"].lower()] = r["name"]
        except (OSError, KeyError, csv.Error):
            return
        for e in self.entries:
            n = names.get(e["part"].lower())
            if n and n.lower() != e["title"].lower():
                e["also"] = n

    def _load(self) -> list[dict]:
        cache = paths().cache / f"catalog-{self.lib.version()}.json"
        if cache.exists():
            try:
                return json.loads(cache.read_text(encoding="utf-8"))
            except ValueError:
                pass
        out = []
        base = self.lib.root / "parts"
        for e in os.scandir(base):
            if not e.is_file() or not e.name.lower().endswith(".dat"):
                continue
            with open(e.path, encoding="utf-8", errors="replace") as fh:
                head = [next(fh, "") for _ in range(12)]
            title = head[0][1:].strip() if head and head[0].startswith("0") else ""
            cat = ""
            kws = []
            org = ""
            for h in head:
                h = h.strip()
                if h.startswith("0 !CATEGORY"):
                    cat = h[11:].strip()
                elif h.startswith("0 !KEYWORDS"):
                    kws += [k.strip() for k in h[11:].split(",")]
                elif h.startswith("0 !LDRAW_ORG"):
                    org = h[12:].strip()
            out.append(dict(part=e.name[:-4], title=title, cat=cat, kw=kws, org=org))
        _write(cache, json.dumps(out))
        return out

    def features(self) -> dict:
        """part -> what it offers (scripts/build_part_features.py): connector kinds, teeth, free or fixed on an axle."""
        if not hasattr(self, "_features"):
            p = Path(__file__).parent / "data" / "part_features.json"
            try:
                self._features = json.loads(p.read_text(encoding="utf-8")).get("parts", {})
            except Exception:
                self._features = {}
            self._kinds = {k for r in self._features.values() for k in r.get("k", {})}
        return self._features

    def _has(self, part: str, wants: list[str]) -> bool:
        """Does a part offer everything asked for? A want is a connector kind ("pin hole", "axle hole", "stud",
        "clip", "hinge" ...), "gear" / "worm" / "rack", a tooth count ("24 teeth"), or how a gear sits on its
        axle: "free on axle" (a round hole on its own axis: it turns on the axle) / "fixed on axle" (a cross
        hole)."""
        import re
        f = self.features().get(part.lower())
        if f is None:
            return False
        kinds, g = f.get("k", {}), f.get("g") or []
        for w in wants:
            w = " ".join(w.lower().split())
            m_ = re.fullmatch(r"(?:teeth )?(\d+)(?: ?(?:teeth|tooth|t))?", w)
            if w in ("gear", "worm", "rack"):
                ok = bool(g) and g[0] == w
            elif m_:
                ok = bool(g) and int(m_.group(1)) in g[1:]
            elif w in ("free on axle", "free on an axle", "turns on an axle", "turns freely", "turns freely on an axle",
                       "idler", "round hole", "round centre hole", "round center hole"):
                ok = bool(f.get("free"))
            elif w in ("fixed on axle", "fixed on an axle", "cross hole", "cross centre hole", "cross center hole"):
                ok = bool(f.get("fixed"))
            elif w in self._kinds:
                ok = w in kinds
            else:
                ok = any(w in k for k in kinds)
            if not ok:
                return False
        return True

    def search(self, query: str, limit: int = 20, include_obsolete: bool = False, colour: int | None = None,
               has: list[str] | None = None) -> list[dict]:
        """colour: only parts known to come in that colour (each row then says in how many sets).
        has: only parts that offer all of these (see _has); the query may then be empty."""
        q = _words(query)
        if not q and not has:
            return []
        exact = query.strip().lower().removesuffix(".dat")
        scored = []
        for e in self.entries:
            t = e["title"]
            if has and not self._has(e["part"], has):
                continue
            if not include_obsolete and (t.startswith(("~", "_")) or "Obsolete" in t or "Moved to" in t):
                if e["part"].lower() != exact:
                    continue
            if "Sticker" in t and "sticker" not in q:
                continue
            if "Pattern" in t and "pattern" not in q and len(q) < 6:
                pen = 2.0
            else:
                pen = 0.0
            tw = _words(t + " " + e["cat"] + " " + " ".join(e["kw"]) + " " + e.get("also", ""))
            tws = set(tw)
            hit = sum(1 for w in q if w in tws)
            if e["part"].lower() == exact:
                hit += 10
            if not hit and q:
                continue
            # numbers must match as numbers ("2 x 4" should not match "2 x 14")
            miss = sum(1 for w in q if w not in tws)
            # how often official models use the part breaks near-ties toward the common one
            used = self.pop.get(e["part"].lower(), 0)
            score = hit * 3 - miss * 2 - pen - len(tw) * 0.05 - (1 if t.startswith("=") else 0) \
                + min(2.0, 0.4 * __import__("math").log10(1 + used))
            scored.append((score, e, [w for w in q if w not in tws] if miss and e["part"].lower() != exact else []))
        scored.sort(key=lambda x: -x[0])
        out = []
        for _, e, lacks in scored:
            row = dict(part=e["part"], title=e["title"], category=e["cat"], used=self.pop.get(e["part"].lower(), 0),
                       **({"also": e["also"]} if e.get("also") else {}),
                       **({"words_not_matched": lacks} if lacks else {}))
            if has:
                f = self.features().get(e["part"].lower(), {})
                row["connectors"] = f.get("k", {})
                if f.get("g"):
                    row["teeth"] = f["g"][1:] if f["g"][0] == "gear" else f["g"][0]
                    if f.get("free") or f.get("fixed"):
                        row["on_its_axle"] = "turns freely (round hole)" if f.get("free") else "fixed (cross hole)"
            if colour is not None:
                n = self.colours_of(e["part"]).get(colour, 0)
                if not n:
                    continue
                row["sets_in_this_colour"] = n
            out.append(row)
            if len(out) >= limit:
                break
        return out
