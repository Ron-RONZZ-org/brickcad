"""Which piece is each icon in a booklet step's parts box?

A LEGO book prints every piece a step needs above (or beside) the step number, each icon its own picture with
its count ("2x") under it. The set's parts list (parts.csv beside the PDF, Rebrickable numbers and colours) gives
the candidates. Each candidate's silhouette is drawn from views all round (its mesh projected, no renderer) and
compared with the icon's outline; the book draws its icons at one scale, so a candidate must also be the right
size (a 2L pin is not a 3L pin, a half bush is not a bush) - the scale is estimated from the book's own icons -
and roughly the right colour.
"""
from __future__ import annotations

import collections
import csv
import math
import re
from pathlib import Path

import numpy as np

N = 48                                     # silhouette grid
VIEWS = [(la, lo) for la in (-75, -50, -25, 0, 25, 50, 75) for lo in range(0, 360, 12)] + [(90, 0), (-90, 0)]
VIEWS_KEY = "v3"


def _view_axes(lat, lon):
    la, lo = math.radians(lat), math.radians(lon)
    d = np.array([math.sin(lo) * math.cos(la), -math.sin(la), -math.cos(lo) * math.cos(la)])   # towards the eye
    up = np.array([0.0, -1.0, 0.0])
    if abs(d @ up) > 0.99:
        up = np.array([0.0, 0.0, -1.0])
    r = np.cross(up, d); r /= np.linalg.norm(r)
    u = np.cross(d, r)
    return r, u


def _raster(P2, tris_idx, n=N):
    """Fill projected triangles into an n x n mask, the drawing scaled to fit (proportions kept, centred) - the
    same normalisation as booklet._norm."""
    from PIL import Image, ImageDraw
    lo, hi = P2.min(0), P2.max(0)
    ext = hi - lo
    s = (n - 2) / max(ext.max(), 1e-6)
    off = (np.array([n, n]) - ext * s) / 2
    Q = (P2 - lo) * s + off
    im = Image.new("L", (n, n), 0)
    dr = ImageDraw.Draw(im)
    T = Q[tris_idx]                                       # (k, 3, 2)
    # tiny triangles cannot change a 48-pixel outline: skip them (big speed-up on detailed parts)
    a_, b_ = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    area = np.abs(a_[:, 0] * b_[:, 1] - a_[:, 1] * b_[:, 0]) / 2
    for t in T[area > 0.05]:
        dr.polygon([(float(t[0][0]), float(n - t[0][1])), (float(t[1][0]), float(n - t[1][1])),
                    (float(t[2][0]), float(n - t[2][1]))], fill=255)
    return np.asarray(im) > 127, float(ext.max())


def silhouettes(flat, cache: Path | None = None, key: str = ""):
    """(views, N, N) masks and each view's largest projected extent (LDU)."""
    if cache is not None and key:
        f = Path(cache) / f"sil_{key}_{VIEWS_KEY}.npz"
        if f.exists():
            z = np.load(f)
            return z["m"], z["e"]
    tris = np.asarray(flat.tris, float).reshape(-1, 3)
    V, inv = np.unique(np.round(tris, 3), axis=0, return_inverse=True)
    idx = inv.reshape(-1, 3)
    ms, es = [], []
    for la, lo in VIEWS:
        r, u = _view_axes(la, lo)
        P2 = np.stack([V @ r, V @ u], 1)
        m, e = _raster(P2, idx)
        ms.append(m); es.append(e)
    ms, es = np.array(ms), np.array(es)
    if cache is not None and key:
        Path(cache).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(Path(cache) / f"sil_{key}_{VIEWS_KEY}.npz", m=ms, e=es)
    return ms, es


def candidates(session, parts_csv) -> list[dict]:
    """The set's pieces (part, colour), spares left out, with their LDraw file and colour."""
    out = []
    with open(parts_csv, newline="", encoding="utf-8", errors="replace") as fh:
        for r in csv.DictReader(fh):
            if str(r.get("spare", "")).strip().lower() in ("yes", "true", "1"):
                continue
            p = r["part"].strip()
            if session.doc().scope.file(p + ".dat") is None:
                continue
            try:
                col = session._color(r.get("color", ""))
            except KeyError:
                try:
                    from .catalog import rebrickable_colours
                    rc_ = str(r.get("rebrickable_color_id", "")).strip()
                    col = session._color(str(rebrickable_colours().get(rc_, rc_)))
                except KeyError:
                    continue
            c = session.lib.colours.get(col) if hasattr(session.lib.colours, "get") else None
            rgb = np.array(getattr(c, "rgb", (128, 128, 128)), float)
            out.append(dict(part=p, colour=session.lib.colours.name(col), code=col, rgb=rgb,
                            quantity=int(float(r.get("quantity", 1) or 1))))
    return out


def icon_features(path, placed_w, placed_h):
    """The icon's outline (normalised), its size on the page (points, largest side of the drawing) and colour."""
    from PIL import Image
    from .booklet import _mask_of_picture, _norm
    m = _mask_of_picture(path)
    ys, xs = np.nonzero(m)
    if not len(xs):
        return None
    im = np.asarray(Image.open(path).convert("RGB"), float)
    px_w, px_h = m.shape[1], m.shape[0]
    sx, sy = placed_w / px_w, placed_h / px_h
    size = max((xs.max() - xs.min() + 1) * sx, (ys.max() - ys.min() + 1) * sy)
    ink = im[m]
    lum = ink.mean(1)
    sat = ink.max(1) - ink.min(1)
    col = ink[sat > 30]
    return dict(mask=_norm(m, N), size=float(size), l50=float(np.median(lum)), l75=float(np.percentile(lum, 75)),
                sat=float(np.median(sat)), hue=_hue(np.median(col, 0)) if len(col) > 0.2 * len(ink) else None)



def _hue(rgb):
    import colorsys
    r, g, b = (float(x) / 255 for x in rgb)
    return colorsys.rgb_to_hsv(r, g, b)[0] * 360


def _chromatic(rgb) -> bool:
    return float(np.max(rgb) - np.min(rgb)) > 40


class ColourModel:
    """How each of the set's colours looks in this book's icons. Coloured parts by hue; greys and black by
    lightness - books draw black as mid grey, so the levels are learned from the book's own icons (start: a
    guess from the colour's value, then the icons each colour was matched to)."""

    def __init__(self, cands):
        self.lv = {}
        val = {}
        for c in cands:
            if not _chromatic(c["rgb"]):
                v = float(np.mean(c["rgb"]))
                self.lv[c["colour"]] = (75 + 0.5 * v, 125 + 0.35 * v)
                val[c["colour"]] = v
        # black is drawn two ways in one book: small parts mid grey with highlights (median 64, upper quartile
        # 147 in 42026), large ones flat black (7 and 11). A very dark icon is the set's darkest colour whatever
        # the learned level says
        self.darkest = min(val, key=val.get) if val else None

    def pen(self, f, c) -> float:
        if f is None:
            return 0.0
        if _chromatic(c["rgb"]):
            if f["sat"] < 30 or f["hue"] is None:
                return 1.0
            d = abs((f["hue"] - _hue(c["rgb"]) + 180) % 360 - 180)
            return min(1.0, d / 60)
        if f["sat"] > 50:
            return 1.0
        if f["l75"] < 45:
            return 0.0 if c["colour"] == self.darkest else 1.0
        p50, p75 = self.lv[c["colour"]]
        return float(min(1.0, np.hypot((f["l50"] - p50) / 25, (f["l75"] - p75) / 25) / 2))

    def learn(self, pairs):
        """pairs: (icon features, colour name) of confident matches."""
        by = {}
        for f, name in pairs:
            if name in self.lv and f is not None and f["sat"] <= 50 and f["l75"] >= 45:
                by.setdefault(name, []).append((f["l50"], f["l75"]))
        for name, xs in by.items():
            if len(xs) >= 2:
                a = np.array(xs)
                self.lv[name] = (float(np.median(a[:, 0])), float(np.median(a[:, 1])))


def identify(icons: list[dict], cands: list[dict], session, cache) -> list[dict]:
    """For each icon (dict with features), the candidates ranked: outline overlap at the best view, size against
    the book's scale (estimated from all icons), colour."""
    sil = {}
    for c in cands:
        if c["part"] not in sil:
            f = session.doc().scope.flat(c["part"] + ".dat")
            sil[c["part"]] = silhouettes(f, cache, c["part"]) if f is not None and len(f.tris) else None
    # outline overlap per icon and part, and the scale (points per LDU) that view implies
    raw = []
    for ic in icons:
        row = {}
        if ic.get("feat") is None:
            raw.append(row)
            continue
        im = ic["feat"]["mask"]
        for p, s in sil.items():
            if s is None:
                continue
            ms, es = s
            inter = (ms & im).sum((1, 2)); union = (ms | im).sum((1, 2))
            iou = inter / np.maximum(union, 1)
            row[p] = (iou, ic["feat"]["size"] / np.maximum(es, 1e-6))   # per view: overlap, scale it implies
        raw.append(row)
    # the book's scale: from icons whose best outline match is clear
    ks = []
    for row in raw:
        if row:
            p, (iou, k) = max(row.items(), key=lambda kv: kv[1][0].max())
            v = int(np.argmax(iou))
            if iou[v] > 0.7:
                ks.append(float(k[v]))
    book_k = float(np.median(ks)) if ks else None
    cm = ColourModel(cands)
    # a book prints one bitmap for one part wherever it is used: icons with the same outline and colour are the
    # same part, and their counts add up to how many of it the book uses - a candidate the set has fewer of
    # cannot be it, one the set has exactly that many of very likely is (42031: one icon at steps 27, 31, 35, 38,
    # seven in all; the set has seven 6536 and one 32039, which the outline alone put first)
    alen = {}
    def axle_len(p):
        if p not in alen:
            f_ = session.doc().scope.file(p + ".dat")
            m_ = _AXLE.match(getattr(f_, "title", "") or "") if f_ is not None else None
            alen[p] = float(m_.group(1)) if m_ else None
        return alen[p]
    lok = {}
    def length_ok(ic, row):
        # a small number beside an icon is a length only if the set has an axle or beam of that length whose
        # outline fits the icon (callout sub-step numbers and counts of other things are printed alike)
        if ic.get("length") is None:
            return False
        if id(ic) not in lok:
            lok[id(ic)] = any(axle_len(c["part"]) == ic["length"] and c["part"] in row
                              and float(row[c["part"]][0].max()) >= 0.6 for c in cands)
        return lok[id(ic)]
    import hashlib
    def bitmap(ic):
        f = ic.get("feat")
        if f is None:
            return None
        return hashlib.sha1(np.packbits(f["mask"]).tobytes()).hexdigest() + ":%d:%d:%s" % (
            round(f["l50"] / 12), round(f["sat"] / 12), "n" if f["hue"] is None else round(f["hue"] / 30))
    used = collections.Counter()
    for ic in icons:
        b = bitmap(ic)
        if b is not None:
            used[b] += int(ic.get("count") or 1)
    qty = collections.Counter()
    for c in cands:
        qty[(c["part"], c["colour"])] += int(c.get("quantity", 1) or 1)

    def rank(ic, row):
        ranked = []
        for c in cands:
            if c["part"] not in row:
                continue
            iou_v, k_v = row[c["part"]]
            # the view that fits outline and size together (the best outline alone may imply the wrong scale)
            fit_v = iou_v - (1.5 * np.abs(np.log(k_v / book_k)) if book_k else 0.0)
            v = int(np.argmax(fit_v))
            iou, k = float(iou_v[v]), float(k_v[v])
            col_pen = cm.pen(ic.get("feat"), c)
            score = float(fit_v[v]) - 0.5 * col_pen
            if length_ok(ic, row):
                # the book prints an axle's or a beam's length beside its icon: that length, not a look-alike a
                # stud longer or shorter
                score += 0.25 if axle_len(c["part"]) == ic["length"] else -0.25

            score0 = score
            t_, q_ = used.get(bitmap(ic), 0), qty[(c["part"], c["colour"])]
            if t_ > q_:
                score -= 0.15                     # the book shows more of this icon than the set has of the part
            elif t_ == q_ and t_ > 0:
                score += 0.08
            ranked.append(dict(part=c["part"], colour=c["colour"], score=round(score, 3), outline=round(iou, 3),
                               size_ratio=round(k / book_k, 2) if book_k else None, colour_off=round(col_pen, 2),
                               in_set=q_, book_uses_icon=t_, score0=round(score0, 3)))
        ranked.sort(key=lambda r: -r["score"])
        return ranked

    for _ in range(3):                       # learn the book's grey levels from its clear matches
        pairs = []
        for ic, row in zip(icons, raw):
            r = rank(ic, row)
            if len(r) >= 2 and r[0]["score"] - r[1]["score"] > 0.05 and r[0]["outline"] > 0.7:
                pairs.append((ic.get("feat"), r[0]["colour"]))
        cm.learn(pairs)
    out = []
    for ic, row in zip(icons, raw):
        r = rank(ic, row)
        # the look-alike check (swaps) keeps to what the icon itself shows: its margins were set on outline and
        # colour alone, and the set's counts say nothing about which step a part belongs to
        r0 = [dict(x, score=x["score0"]) for x in sorted(r, key=lambda x: -x["score0"])[:3]]
        out.append(dict(page=ic["page"], count=ic["count"], picture=str(ic["src"]), best=r[:3], best0=r0,
                        all={(x["part"], x["colour"]): x["score"] for x in r}))
    return out, book_k


def step_parts(session) -> dict:
    """Every part line in every model, by the step it was given: {step: Counter((part, colour name))}."""
    import collections
    from .ldraw import base_name
    out = collections.defaultdict(collections.Counter)
    for mname, mdl in session.models.items():
        for r in mdl.refs:
            nm = session._model_name(r.name)
            if nm in session.models:
                continue                                   # a placed submodel: its own lines count
            if r.step is None:
                continue
            out[int(r.step)][(base_name(r.name)[:-4], session.lib.colours.name(r.color))] += 1
    return out


_LEN = re.compile(r"^\d{1,2}(,5)?$")


def _length_label(pdf, ic):
    """The length the book prints beside an axle's icon ("3", "5,5": small digits at the icon's top right, in
    the text layer), or None."""
    from .booklet import _pages_cached
    if ic.get("x") is None:
        return None
    try:
        words = _pages_cached(pdf)[ic["page"] - 1]
    except Exception:
        return None
    x1, y0 = ic["x"] + ic["w"], ic["y"]
    best = None
    for w in words:
        if not _LEN.match(w["text"]) or not (8.0 <= w.get("h", 0) <= 11.0):
            continue
        if ic["x"] - 8 <= w["x"] <= x1 + 14 and y0 - 14 <= w["y"] <= y0 + 0.6 * ic["h"]:
            d = abs(w["x"] - x1) + abs(w["y"] - y0)
            if best is None or d < best[0]:
                best = (d, float(w["text"].replace(",", ".")))
    return best[1] if best else None


# "Technic Axle  5.5 with Stop", "Technic Beam 15" - not "Technic Beam  2 x  4 Liftarm Bent"
_AXLE = re.compile(r"^[~=_]?Technic (?:Axle|Beam)\s+(\d+(?:\.\d+)?)\b(?!\s*x)")


def book_icons(session, pdf, book, cache, steps=None):
    """All (or the given) steps' parts-box icons, identified. Cached per book in the session's library dict."""
    from .booklet import step_icons
    pdf = Path(pdf)
    key = (str(Path(pdf).resolve()), book.get("offset", 0), len(book["steps"]), tuple(steps) if steps else None)
    memo = session.lib.__dict__.setdefault("_book_icons", {})
    if key in memo:
        return memo[key]
    icons = []
    for st in (steps or [s["step"] for s in book["steps"]]):
        for ic in step_icons(pdf, book, st, Path(cache) / "book"):
            if not ic.get("src"):
                continue
            ic["step"] = st
            ic["feat"] = icon_features(ic["src"], ic["w"], ic["h"])
            ic["length"] = _length_label(pdf, ic)
            icons.append(ic)
    cands = candidates(session, pdf.parent / "parts.csv")
    res, k = identify(icons, cands, session, cache)
    for ic, r in zip(icons, res):
        r["step"] = ic["step"]
    memo[key] = (res, k)
    return res, k


def swaps(session, pdf, book, cache, margin=0.15, have=None) -> list[dict]:
    """Steps where the model has a part the parts box does not show, while the box shows - clearly - a part of
    the same colour that the model's step lacks: a look-alike taken for the book's part (2780 for 32054, a bush
    for a half bush). Both may be within the set's counts, so the BOM cannot see it."""
    res, _ = book_icons(session, pdf, book, cache)
    res = [dict(r, best=r.get("best0", r["best"])) for r in res]
    have = step_parts(session) if have is None else have
    same = lambda a, b: a == b or (session.doc().scope.file(a + ".dat") is not None and
                                   session.doc().scope.file(b + ".dat") is not None and
                                   session.same_part(a + ".dat", b + ".dat"))
    out = []
    by_step = {}
    for r in res:
        by_step.setdefault(r["step"], []).append(r)
    lead = lambda r: (r["best"][0]["score"] - r["best"][1]["score"]) if len(r["best"]) > 1 else 0.0
    for st, icons in sorted(by_step.items()):
        model = have.get(st, {})
        if not model:
            continue
        # pair icons with the model's parts of that step: each part explains one icon piece. The clearest icons
        # choose first; an icon may be explained by any candidate within the margin of its best.
        left = dict(model)
        unexplained = []
        for r in sorted(icons, key=lambda r: -lead(r)):
            if not r["best"]:
                continue
            need = r["count"]
            for b_ in r["best"][:3]:
                if b_["score"] < r["best"][0]["score"] - margin:
                    break
                for (p, c) in list(left):
                    if need and left[(p, c)] > 0 and c == b_["colour"] and same(p, b_["part"]):
                        take = min(need, left[(p, c)])
                        left[(p, c)] -= take; need -= take
            if need:
                unexplained.append(r)
        clear = lambda r: lead(r) >= margin and r["best"][0]["outline"] >= 0.6
        # an unclear icon makes no claim: it takes the spare parts among its five best candidates (a 6536 read
        # as a gear still lists 6536), so they are not held against a clear icon
        for r in unexplained:
            if clear(r):
                continue
            ranked = sorted(r.get("all", {}).items(), key=lambda kv: -kv[1])[:5]
            for (q, qc), _ in ranked:
                for (p, c) in list(left):
                    if left[(p, c)] > 0 and c == qc and same(p, q):
                        left[(p, c)] = 0
        spare = [(p, c) for (p, c), n_ in left.items() if n_ > 0]
        for r in unexplained:
            top = r["best"][0]
            if not clear(r):
                continue
            # a clear icon nothing in the model's step answers, and spare parts of its colour: a look-alike taken
            # for it (a longer pin, a full bush for a half one - sizes differ, so no likeness test by score)
            sc = lambda p, c: max((v for (q, qc), v in r.get("all", {}).items() if qc == c and same(p, q)),
                                  default=-9.0)
            odd = [(p, c) for (p, c) in spare if c == top["colour"]]
            odd.sort(key=lambda pc: -sc(*pc))
            if odd:
                out.append(dict(step=st, book_shows=f"{top['part']} {top['colour']}", count=r["count"],
                                model_has=[f"{p} {c}" for p, c in odd], picture=r["picture"],
                                confidence=round(lead(r), 2),
                                note="a hint, not a verdict: the icons are about 30 pixels wide and some are "
                                     "misread - look at the icon picture before changing the part"))
    return out


def kinds(session, pdf, book, cache, margin=0.15, min_lead=0.1, have=None) -> list[dict]:
    """Steps where the parts box, read with the set's quantities, does not agree with the model's parts of that
    step: an icon that clearly shows a part no part of the step answers, while the step holds parts no icon
    shows. Any colour, any shape (swaps() is the narrower same-colour look-alike test): a wrong part taken for
    the book's, or a part filed under another step than the book's."""
    res, _ = book_icons(session, pdf, book, cache)
    have = step_parts(session) if have is None else have
    same = lambda a, b: a == b or (session.doc().scope.file(a + ".dat") is not None and
                                   session.doc().scope.file(b + ".dat") is not None and
                                   session.same_part(a + ".dat", b + ".dat"))
    lead = lambda r: (r["best"][0]["score"] - r["best"][1]["score"]) if len(r["best"]) > 1 else 1.0
    rubber = lambda c: "Black" if c == "Rubber_Black" else c          # tyres: one black in a parts list
    samec = lambda a, b: rubber(a) == rubber(b)
    by_step, out = {}, []
    for r in res:
        by_step.setdefault(r["step"], []).append(r)
    for st, icons in sorted(by_step.items()):
        model = have.get(st, {})
        if not model:
            continue
        left = dict(model)
        open_ = []
        for r in sorted(icons, key=lambda r: -lead(r)):
            if not r["best"]:
                continue
            need = r["count"]
            for b_ in r["best"][:3]:
                if b_["score"] < r["best"][0]["score"] - margin:
                    break
                for (p, c) in list(left):
                    if need and left[(p, c)] > 0 and samec(c, b_["colour"]) and same(p, b_["part"]):
                        take = min(need, left[(p, c)])
                        left[(p, c)] -= take; need -= take
            if need:
                open_.append((r, need))
        # an unclear icon may be any of its five best: it takes matching spare parts before a clear one claims
        for r, need in open_:
            if lead(r) >= min_lead and r["best"][0]["outline"] >= 0.6:
                continue
            for (q, qc), _ in sorted(r.get("all", {}).items(), key=lambda kv: -kv[1])[:5]:
                for (p, c) in list(left):
                    if need and left[(p, c)] > 0 and samec(c, qc) and same(p, q):
                        take = min(need, left[(p, c)])
                        left[(p, c)] -= take; need -= take
        spare = [(p, c, n_) for (p, c), n_ in left.items() if n_ > 0]
        clear = [(r, need) for r, need in open_ if lead(r) >= min_lead and r["best"][0]["outline"] >= 0.6]
        if clear and spare:
            out.append(dict(step=st,
                            book_shows=[f"{need}x {r['best'][0]['part']} {r['best'][0]['colour']}" for r, need in clear],
                            model_has_instead=[f"{n_}x {p} {c}" for p, c, n_ in spare],
                            pictures=[r["picture"] for r, _ in clear],
                            confidence=round(min(lead(r) for r, _ in clear), 2),
                            note="the step's parts box against the step's parts in the model: a part taken for "
                                 "another, or a part given another step than the book's - look at the icon"))
    return out
