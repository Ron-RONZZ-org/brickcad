"""Reading a LEGO building-instruction PDF from its text layer: where each numbered step is and how many pieces
its parts box lists, so a model can be checked against the book step by step.

Uses poppler's pdftotext -bbox (words with their boxes). Step numbers are the large numbers that count up from 1
through the book; parts boxes print each part's count as "2x" in one small size, just above (or beside) their
step's number. Numbers in other sizes (page numbers, lengths, callout stages, "1:1") are left alone.
"""
from __future__ import annotations

import collections
import html
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

_WORD = re.compile(r'<word xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">([^<]*)</word>')
_COUNT = re.compile(r"(\d{1,2})x|x(\d{1,2})")


def _pages(pdf: Path) -> list[list[dict]]:
    if not shutil.which("pdftotext"):
        raise RuntimeError("pdftotext (poppler) is needed to read instruction PDFs")
    with tempfile.TemporaryDirectory(prefix="brickcad-book-") as tmp:
        out = Path(tmp) / "b.html"
        r = subprocess.run(["pdftotext", "-bbox", str(pdf), str(out)], capture_output=True)
        if r.returncode != 0 or not out.exists():
            # some poppler builds abort on some books (std::out_of_range in -bbox): read pdftohtml's XML instead
            return _pages_xml(pdf, Path(tmp))
        text = out.read_text(errors="replace")
    pages = []
    for chunk in text.split("<page ")[1:]:
        words = []
        for m in _WORD.finditer(chunk):
            x0, y0, x1, y1 = (float(v) for v in m.groups()[:4])
            words.append(dict(text=html.unescape(m.group(5)).strip(), x=x0, y=y0, w=x1 - x0, h=y1 - y0))
        pages.append(words)
    return pages


def _pages_xml(pdf: Path, tmp: Path) -> list[list[dict]]:
    """Words with boxes (points) from pdftohtml -xml: a text run's words share its box in proportion to length."""
    import xml.etree.ElementTree as ET
    base = tmp / "x"
    subprocess.run(["pdftohtml", "-xml", "-i", "-q", "-hidden", "-zoom", "1", str(pdf), str(base)], check=True,
                   capture_output=True)
    root = ET.parse(str(base) + ".xml").getroot()
    pages = []
    for pg in root.iter("page"):
        words = []
        for t in pg.iter("text"):
            s = "".join(t.itertext())
            if not s.strip():
                continue
            x, y, w, h = (float(t.get(k)) for k in ("left", "top", "width", "height"))
            n = max(len(s), 1)
            pos = 0
            for part in re.split(r"(\s+)", s):
                if part and not part.isspace():
                    words.append(dict(text=part, x=x + w * pos / n, y=y, w=w * len(part) / n, h=h))
                pos += len(part)
        pages.append(words)
    return pages


def _step_run(pages, h, tol=0.12, boxed=frozenset()):
    """Numbers of height ~h in reading order; the longest chain n, n+1, n+2 ... (by page) they make. It may start
    anywhere (a set's second book goes on from the first's last step) and passes over numbers between its
    members (a callout's own sub-steps 1, 2, 3 printed alike)."""
    seq = []
    for pi, words in enumerate(pages):
        nums = [w for w in words if re.fullmatch(r"\d{1,3}", w["text"]) and abs(w["h"] - h) <= tol * h]
        for w in sorted(nums, key=lambda w: int(w["text"])):          # a page's steps count up
            seq.append((int(w["text"]), pi, w))
    # chains compare by length, then by how many of their numbers sit on a page with a parts box (a cover's or
    # a "sort your parts" page's 1, 2 are not steps), then the earlier one
    key = lambda c: (len(c), sum(1 for _, p, _ in c if p in boxed))
    ending: dict = {}                     # value -> the best chain ending at a number of that value so far
    best = []
    for n, pi, w in seq:
        prev = ending.get(n - 1)
        chain = (prev + [(n, pi, w)]) if prev and prev[-1][1] <= pi else [(n, pi, w)]
        if n not in ending or key(chain) > key(ending[n]):
            ending[n] = chain
        if not best or key(chain) > key(best):
            best = chain
    return best


def booklet_steps(pdf) -> dict:
    """Every numbered step of the book: its page (1-based), the pieces its parts box lists and how many kinds.
    A book that goes on to a second model (numbered from 1 again) is read up to it."""
    pdf = Path(pdf)
    pages = _pages(pdf)
    nums = [round(w["h"], 1) for p in pages for w in p if re.fullmatch(r"\d{1,3}", w["text"])]
    boxed = frozenset(pi for pi, p in enumerate(pages) if any(_COUNT.fullmatch(w["text"]) for w in p))
    best = []
    for h, _ in collections.Counter(nums).most_common(8):
        run = _step_run(pages, h, boxed=boxed)
        # page numbers make a perfect run too (one per page, number - page index constant): not steps
        if len(run) >= 6:
            shift = collections.Counter(pi - n for n, pi, _ in run).most_common(1)[0][1]
            if shift >= 0.8 * len(run) and len({pi for _, pi, _ in run}) >= 0.8 * len(run):
                continue
        if len(run) > len(best):
            best = run
    if not best:
        return dict(pdf=str(pdf), pages=len(pages), steps=[], note="no step numbers in the text layer (scanned?)")
    labels = [(pi, w) for pi, p in enumerate(pages) for w in p if _COUNT.fullmatch(w["text"])]
    lh = collections.Counter(round(w["h"], 1) for _, w in labels).most_common(1)
    lh = lh[0][0] if lh else 0
    steps = {n: dict(step=n, page=pi + 1, pieces=0, kinds=0) for n, pi, _ in best}
    by_page = collections.defaultdict(list)
    for n, pi, w in best:
        by_page[pi].append((n, w))
    first_page = min(by_page) if by_page else 0
    for pi, w in labels:
        if abs(w["h"] - lh) > 0.25 * lh or pi < first_page:
            continue                     # a multiplier ("build this 2x"), or before the first step
        if not by_page.get(pi):
            # a page of a callout's own sub-steps: its parts go to the step that puts the callout in place,
            # the next one
            nxt = next((q for q in sorted(by_page) if q > pi), None)
            if nxt is None:
                continue
            n, _ = min(by_page[nxt], key=lambda item: item[0])
            m = _COUNT.fullmatch(w["text"])
            steps[n]["pieces"] += int(m.group(1) or m.group(2))
            steps[n]["kinds"] += 1
            steps[n].setdefault("_labels", []).append(dict(page=pi + 1, x=w["x"], y=w["y"], h=w["h"],
                                                          count=int(m.group(1) or m.group(2))))
            continue
        m = _COUNT.fullmatch(w["text"])
        q = int(m.group(1) or m.group(2))
        cx, cy = w["x"] + w["w"] / 2, w["y"] + w["h"]
        def cost(item):
            _, s = item
            dy = s["y"] - cy                         # parts boxes sit above their step number ...
            return (abs(dy) if dy >= -2 else 3 * abs(dy)) + 0.5 * abs(s["x"] - cx)   # ... or near it
        n, _ = min(by_page[pi], key=cost)
        steps[n]["pieces"] += q
        steps[n]["kinds"] += 1
        steps[n].setdefault("_labels", []).append(dict(page=pi + 1, x=w["x"], y=w["y"], h=w["h"], count=q))
    out = [steps[n] for n in sorted(steps)]
    # a step runs to the page before the next step's: one spread over several pages usually builds a callout
    # subassembly first (in tests, where agents went wrong most)
    for a, b in zip(out, out[1:] + [None]):
        a["last_page"] = max(a["page"], (b["page"] - 1) if b is not None else a["page"])
        if a["last_page"] > a["page"]:
            a["pages"] = a["last_page"] - a["page"] + 1
    res = dict(pdf=str(pdf), pages=len(pages), steps=out, pieces=sum(s["pieces"] for s in out))
    multi = [s["step"] for s in out if s.get("pages", 1) > 1]
    if multi:
        res["multi_page_steps"] = multi
    if not res["pieces"]:
        res["note"] = "the parts boxes have no counts in the text layer (printed as pictures): pages only"
    return res


def offset_book(book: dict, offset: int) -> dict:
    """A later book of a set whose steps start again at 1: its steps numbered on from the earlier books
    (model step = book step + offset), each keeping its printed number as book_step."""
    if not offset:
        return book
    out = dict(book)
    out["steps"] = [dict(s, step=s["step"] + offset, book_step=s.get("book_step", s["step"])) for s in book["steps"]]
    if book.get("multi_page_steps"):
        out["multi_page_steps"] = [k + offset for k in book["multi_page_steps"]]
    out["offset"] = offset
    return out


def compare_steps(session, book: dict) -> dict:
    """The model's parts per step (every part line in every model, by the step it was given) against the book's
    parts boxes."""
    have = collections.Counter()
    doc = session.doc()
    # a generated flexible part (a bent hose or axle: a submodel of segments) is one piece where it is placed
    gen = {name for name, mdl in session.models.items()
           if any("!LDCAD GENERATED" in h for h in (getattr(mdl, "header", None) or []))}
    for name, mdl in session.models.items():
        if name in gen:
            continue
        for r in mdl.refs:
            if doc.is_part(r.name) or session._model_name(r.name) in gen:
                have[r.step] += 1
    rows, off = [], []
    for s in book.get("steps", []):
        n = have.get(s["step"], 0)
        rows.append(dict(step=s["step"], book=s["pieces"], model=n))
        if n != s["pieces"]:
            off.append(dict(step=s["step"], page=s["page"], book=s["pieces"], model=n))
    in_book = {s["step"] for s in book.get("steps", [])}
    lo = min(in_book) if in_book else 0
    # with several books, steps before this book's are the earlier books', not extra
    extra = sorted(k for k in have if k not in in_book and k >= lo)
    return dict(steps=len(rows), steps_that_differ=off[:60], model_steps_not_in_book=extra[:20],
                book_pieces=sum(r["book"] for r in rows), model_pieces=sum(have.values()))


# ---------------------------------------------------------------- the step's picture against the model

def _page_dir(pdf, page: int, cache: Path) -> Path:
    """Where a page's extracted pictures are kept: per PDF (two books of a set share page numbers - book 2's
    page 17 must not be book 1's)."""
    import hashlib
    p = Path(pdf).resolve()
    key = p.stem + "_" + hashlib.sha1(str(p).encode()).hexdigest()[:8]
    return Path(cache) / key / f"p{page}"


def _page_pictures(pdf, page: int, cache: Path):
    """A page's pictures (extracted as printed), rulers, banners and parts boxes left out; and its words."""
    import xml.etree.ElementTree as ET
    d = _page_dir(pdf, page, cache)
    xmlf = d / "p.xml"
    if not xmlf.exists():
        d.mkdir(parents=True, exist_ok=True)
        subprocess.run(["pdftohtml", "-xml", "-f", str(page), "-l", str(page), "-zoom", "1", str(pdf), str(d / "p")],
                       check=True, capture_output=True)
    root = ET.parse(xmlf).getroot()
    pg = root.find("page")
    W, H = float(pg.get("width")), float(pg.get("height"))
    imgs = [dict(x=float(i.get("left")), y=float(i.get("top")), w=float(i.get("width")), h=float(i.get("height")),
                 src=i.get("src")) for i in pg.iter("image")]
    imgs = [i for i in imgs if i["w"] * i["h"] >= 0.005 * W * H and i["w"] < 0.95 * W
            and max(i["w"], i["h"]) < 4.5 * min(i["w"], i["h"])]          # not a ruler or a banner
    words = _pages_cached(pdf)[page - 1]
    # not a parts box: its counts ("2x") are printed along its bottom edge
    labels = [w for w in words if _COUNT.fullmatch(w["text"])]
    def parts_box(i):
        # the counts sit along the box's bottom edge; a callout's "4x" drawn inside a big model picture is not
        # at its bottom
        return any(i["x"] - 6 <= w["x"] <= i["x"] + i["w"] + 6 and i["y"] + 0.5 * i["h"] <= w["y"] <= i["y"] + i["h"] + 16
                   for w in labels)
    return [i for i in imgs if not parts_box(i)], words


def step_icons(pdf, book: dict, step: int, cache: Path) -> list[dict]:
    """The parts-box icons of a step: each the picture just above its count label ("2x"), with the count."""
    import xml.etree.ElementTree as ET
    st = next((s for s in book["steps"] if s["step"] == step), None)
    if st is None:
        return []
    out = []
    by_page = {}
    for lab in st.get("_labels", []):
        by_page.setdefault(lab["page"], []).append(lab)
    for page, labs in by_page.items():
        _page_pictures(pdf, page, cache)                     # extracts the page's images
        d = _page_dir(pdf, page, cache)
        pg = ET.parse(d / "p.xml").getroot().find("page")
        imgs = [dict(x=float(i.get("left")), y=float(i.get("top")), w=float(i.get("width")),
                     h=float(i.get("height")), src=i.get("src")) for i in pg.iter("image")]
        for lab in labs:
            # the icon sits right above its label, left edges together
            cand = [(abs(i["x"] - lab["x"]) + abs(i["y"] + i["h"] - lab["y"]), i) for i in imgs
                    if abs(i["x"] - lab["x"]) <= 12 and -6 <= lab["y"] - (i["y"] + i["h"]) <= 14]
            if not cand:
                out.append(dict(page=page, count=lab["count"], src=None))
                continue
            i = min(cand, key=lambda t: t[0])[1]
            src = Path(i["src"])
            if not src.is_absolute():
                src = d / src.name
            out.append(dict(page=page, count=lab["count"], src=src, w=i["w"], h=i["h"], x=i["x"], y=i["y"]))
    return out


def callout_pages(book: dict, step: int) -> list[int]:
    """Pages before a step's own page with no step number on them, back to the previous step's page: where a
    callout put in place by this step is built (its own sub-steps)."""
    pages = {s["page"] for s in book["steps"]}
    st = next((s for s in book["steps"] if s["step"] == step), None)
    if st is None:
        return []
    prev = max((s["page"] for s in book["steps"] if s["step"] < step), default=st["page"] - 1)
    return [p for p in range(prev + 1, st["page"]) if p not in pages]


def step_picture(pdf, book: dict, step: int, cache: Path, pick: int = -1):
    """The book's own pictures on a step's page (as printed, extracted from the PDF), parts boxes left out:
    (the one taken, all candidates). By default the picture nearest the step's number, larger ones first;
    pick=k takes the k-th candidate (largest first)."""
    import xml.etree.ElementTree as ET
    st = next((s for s in book["steps"] if s["step"] == step), None)
    if st is None:
        return None, []
    page = st["page"]
    imgs, words = _page_pictures(pdf, page, cache)
    if not imgs:
        return None, []
    imgs.sort(key=lambda i: -i["w"] * i["h"])
    # where the step's number is on its page (from the text layer)
    def label(k):
        # the number printed on the page (a later book of a set starts again at 1)
        k = next((s_.get("book_step", k) for s_ in book["steps"] if s_["step"] == k), k)
        num = [w for w in words if w["text"] == str(k) and abs(w["h"] - book.get("step_height", w["h"])) < 2]
        return max(num, key=lambda w: w["h"]) if num else None
    def cost(i, n):
        # the step's picture is level with or below its number, usually to the right; what sits above it is
        # the parts box or the model overview
        above = max(0.0, (n["y"] - 10) - (i["y"] + i["h"] / 2))
        return abs(i["x"] - n["x"]) + abs(i["y"] - n["y"]) + 6 * above - 0.002 * i["w"] * i["h"]
    n = label(step)
    if n is None:
        if 0 <= pick < len(imgs):
            return Path(imgs[pick]["src"]), [Path(i["src"]) for i in imgs]
        return Path(imgs[0]["src"]), [Path(i["src"]) for i in imgs]
    best = min(imgs, key=lambda i: cost(i, n))
    # several steps on one page: the pictures nearer another step's number are that step's - candidates are
    # this step's own pictures, the one nearest its number first (the rest of the page after them)
    others = [label(s["step"]) for s in book["steps"] if s["page"] == page and s["step"] != step]
    others = [o for o in others if o is not None]
    own = [i for i in imgs if all(cost(i, n) <= cost(i, o) for o in others)] or [best]
    own.sort(key=lambda i: cost(i, n))
    rest = [i for i in imgs if i not in own]
    order = own + rest              # picture=k and picture_index count in this order: this step's own first
    if 0 <= pick < len(order):
        return Path(order[pick]["src"]), [Path(i["src"]) for i in order], len(own)
    return Path(best["src"]), [Path(i["src"]) for i in order], len(own)


_PAGE_CACHE: dict = {}


def _pages_cached(pdf):
    k = str(pdf)
    if k not in _PAGE_CACHE:
        _PAGE_CACHE[k] = _pages(Path(pdf))
    return _PAGE_CACHE[k]


def _ink(rgb) -> "np.ndarray":
    """What is drawn, against the picture's own background: near-white pages as before (any channel below 235);
    a coloured page (books printed on blue) by the colour of the picture's border, the drawing being what
    differs from it."""
    import numpy as np
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    q = (border // 8).astype(int)
    keys, counts = np.unique(q[:, 0] * 1024 + q[:, 1] * 32 + q[:, 2], return_counts=True)
    top = keys[np.argmax(counts)]
    bg = border[(q[:, 0] * 1024 + q[:, 1] * 32 + q[:, 2]) == top].mean(0)
    if bg.min() <= 235 and counts.max() < 0.3 * len(border):
        # a picture cropped tight round its drawing (parts-box icons of 11 x 11 pixels: most of the border is the
        # part): the page's colour is still in the corners. Without this the whole square counted as drawn
        # (42031: the half bush and the round plate were matched as squares)
        cs = np.array([rgb[0, 0], rgb[0, -1], rgb[-1, 0], rgb[-1, -1]], float)
        med = np.median(cs, 0)
        if (np.abs(cs - med).max(1) < 25).sum() >= 3 and med.min() <= 235 and float(med.max() - med.min()) > 40:
            bg = med
        else:
            return rgb.min(-1) < 235
    elif bg.min() > 235:
        base = rgb.min(-1) < 235
        if _FILL_WHITE[0]:
            # a white part on a white page is only its outline: with white parts in the model, a light area the
            # drawing encloses (off the picture's edge, rim on ink, not a pin hole's size) is a part's face
            # (42057: white beams showed as solid red in the difference image, flagged as outside the book)
            from scipy.ndimage import label, binary_dilation, maximum_filter
            light = ~base
            lab, n = label(light)
            if n:
                edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
                rim = binary_dilation(light) & ~light
                near = maximum_filter(lab, size=3)[rim]
                tot = np.bincount(near, minlength=n + 1).astype(float)
                on = np.bincount(near, weights=base[rim].astype(float), minlength=n + 1)
                area = np.bincount(lab.ravel(), minlength=n + 1)
                keep = (tot > 0) & (on >= 0.8 * np.maximum(tot, 1)) & (area >= max(40, 0.003 * light.size))
                keep[edge] = False
                keep[0] = False
                base = base | keep[lab]
        return base
    # on a coloured or grey page, white parts are only a little lighter than the page (42116: page 225, white
    # beams 245): lighter than the page counts as drawn too
    # (grey pages only: on a blue page the light areas inside a picture are not parts - 9390 step 12 fell to 0.43)
    base = (np.linalg.norm(rgb - bg, axis=-1) > 45) & (rgb.min(-1) < 235)
    if float(bg.max() - bg.min()) < 15:
        base |= rgb.mean(-1) - bg.mean() > 12
    else:
        # ... but a white part is drawn inside its dark outline: a light area that the drawing encloses (not
        # touching the picture's edge, its rim on ink) is a part (42031's white beams and elbows on blue pages
        # were left out, the render had them, and the difference image painted them red)
        light = rgb.min(-1) >= 235
        if light.any():
            from scipy.ndimage import label, binary_dilation, maximum_filter
            lab, n = label(light)
            edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
            rim = binary_dilation(light) & ~light
            near = maximum_filter(lab, size=3)[rim]
            tot = np.bincount(near, minlength=n + 1).astype(float)
            on = np.bincount(near, weights=base[rim].astype(float), minlength=n + 1)
            keep = (tot > 0) & (on >= 0.8 * np.maximum(tot, 1))
            keep[edge] = False
            keep[0] = False
            base = base | keep[lab]
    return base


_BODY: dict = {}      # picture path -> which of its large pieces is the model's body (set while ranking poses)
_FILL_WHITE = [False]  # while comparing a model that has white parts: see _ink


def _mask_of_picture(path, main: bool = False) -> "np.ndarray":
    """What a book picture draws. main=True: when the picture has arrows (parts being inserted, drawn apart),
    only the model's own body - small pieces floating clear of it are the parts the arrows bring in, and with them
    in the box the whole model sits shifted and shrunk against a render that has them in place."""
    import numpy as np
    from PIL import Image
    im = Image.open(path)
    a = np.asarray(im.convert("RGBA"), float)
    rgb, al = a[..., :3], a[..., 3]
    ink = _ink(rgb) & (al > 30)
    # red arrows are not the model. Their red is (205-210, 30-41, 40-54) in the books measured (42044, 42026);
    # red parts are (205-219, 1, 1) and orange ones (242-250, 106, 13-26): the old test (g < 110, b < 110) cut
    # both out of the drawing (9390's and 42026's orange beams, 42116's red panels)
    arrow = (rgb[..., 0] > 170) & (rgb[..., 1] > 12) & (rgb[..., 1] < 80) & (rgb[..., 2] > 15) & (rgb[..., 2] < 95)
    m = ink & ~arrow
    if main and arrow.sum() >= 15:
        from scipy.ndimage import label, binary_dilation
        # an arrow's soft edge still ties the part it brings in to the model: cut a little wider than its red
        cut = m & ~binary_dilation(arrow, iterations=3)
        lab, n = label(cut)
        if n > 1:
            sizes = np.bincount(lab.ravel())[1:]
            keep = np.where(sizes >= 0.15 * sizes.max())[0] + 1
            k_body = _BODY.get(str(path))
            if k_body is not None and len(keep) > 1:
                # a whole subassembly drawn apart is as large as the model: the caller says which piece is the body
                keep = sorted(keep, key=lambda c_: -sizes[c_ - 1])[k_body:k_body + 1]
            m = cut & np.isin(lab, keep)
    return m


def _large_pieces(path) -> int:
    """How many large separate pieces a picture with arrows draws (2: the model and a subassembly brought in)."""
    import numpy as np
    from scipy.ndimage import label
    saved = _BODY.pop(str(path), None)
    try:
        m = _mask_of_picture(path, main=True)
    finally:
        if saved is not None:
            _BODY[str(path)] = saved
    lab, n = label(m)
    if n < 2:
        return 1
    sizes = np.bincount(lab.ravel())[1:]
    return int((sizes >= 0.15 * sizes.max()).sum())


def _norm(mask, n=96) -> "np.ndarray":
    """Crop to the drawing, keep its proportions, scale into an n x n square (top-left aligned on the centre)."""
    import numpy as np
    from PIL import Image
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return np.zeros((n, n), bool)
    m = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = m.shape
    s = (n - 2) / max(h, w)
    im = Image.fromarray((m * 255).astype(np.uint8)).resize((max(1, round(w * s)), max(1, round(h * s))),
                                                            Image.BILINEAR)
    out = np.zeros((n, n), bool)
    a = np.asarray(im) > 127
    oy, ox = (n - a.shape[0]) // 2, (n - a.shape[1]) // 2
    out[oy:oy + a.shape[0], ox:ox + a.shape[1]] = a
    return out


def _colour_classes(rgb, mask, n=96) -> "np.ndarray":
    """A drawing's colours in coarse classes (six hues; dark or mid; light), cropped and scaled like _norm;
    255 where nothing is drawn. Lets two views be told apart when their outlines agree (the orange beam on the
    left or the right, the dark motor in front or behind)."""
    import numpy as np
    from PIL import Image
    ys, xs = np.nonzero(mask)
    out = np.full((n, n), 255, np.uint8)
    if not len(xs):
        return out
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx, mn = rgb.max(-1), rgb.min(-1)
    sat = mx - mn
    d = np.maximum(sat, 1e-6)
    hue = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60
    cls = np.where(sat > 70, (hue // 60).astype(int) % 6, np.where(rgb.mean(-1) < 170, 6, 7)).astype(np.uint8)
    cls = np.where(mask, cls, 255).astype(np.uint8)[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = cls.shape
    s = (n - 2) / max(h, w)
    im = Image.fromarray(cls).resize((max(1, round(w * s)), max(1, round(h * s))), Image.NEAREST)
    a = np.asarray(im)
    oy, ox = (n - a.shape[0]) // 2, (n - a.shape[1]) // 2
    out[oy:oy + a.shape[0], ox:ox + a.shape[1]] = a
    return out


def _colour_iou(a, b) -> float:
    """Pixels drawn in both in the same colour class, over pixels drawn in either."""
    u = ((a != 255) | (b != 255)).sum()
    return float(((a == b) & (a != 255)).sum() / u) if u else 0.0


def _picture_classes(path) -> "np.ndarray":
    import numpy as np
    from PIL import Image
    rgb = np.asarray(Image.open(path).convert("RGB"), float)
    return _colour_classes(rgb, _mask_of_picture(path, main=True))


def _iou(a, b) -> float:
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


def _overlay(pic, rend, out, size=420):
    """The book's picture with the render's outlines and part edges drawn over it in red, both scaled so their
    drawings' boxes coincide: where a part is placed otherwise, red lines run where the book has none."""
    from PIL import Image, ImageFilter
    def crop(path, mask):
        im = Image.open(path).convert("RGB")
        ys, xs = np.nonzero(mask)
        if not len(xs):
            return im
        return im.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    p = crop(pic, _mask_of_picture(pic, main=True))
    r_im = Image.open(rend).convert("RGB")
    r = crop(rend, np.asarray(r_im, float).min(-1) < 235)
    s = size / max(p.width, p.height)
    p = p.resize((max(1, round(p.width * s)), max(1, round(p.height * s))))
    r = r.resize(p.size)
    g = r.convert("L").filter(ImageFilter.FIND_EDGES)
    e = np.asarray(g) > 40
    a = np.asarray(p).copy()
    a[e] = (a[e] * 0.2 + np.array([230, 0, 0]) * 0.8).astype(np.uint8)
    Image.fromarray(a).save(out)


def _difference(pic, rend, out, size=800, tol=2):
    """Where the two drawings disagree, once their boxes are matched: red = drawn by the model only, blue = drawn
    by the book only (a misplaced part shows as a red patch where it is and a blue one where the book has it)."""
    from PIL import Image
    from scipy.ndimage import binary_dilation, binary_opening
    def crop(path, mask):
        ys, xs = np.nonzero(mask)
        return Image.open(path).convert("RGB").crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    pm = _mask_of_picture(pic, main=True)
    r_im = Image.open(rend).convert("RGB")
    rm = np.asarray(r_im, float).min(-1) < 235
    if not pm.any() or not rm.any():
        return
    p, r = crop(pic, pm), crop(rend, rm)
    s = size / max(p.width, p.height)
    p = p.resize((max(1, round(p.width * s)), max(1, round(p.height * s))))
    r = r.resize(p.size)
    pa = np.asarray(p, float)
    a = _ink(pa)
    # a light area the drawing encloses may be a white part's face or page seen through a gap: it excuses the
    # model drawing there (no red on a white beam) but is never "the book only" (no blue patch in an enclosed
    # bit of background beside a panel: stage K, segment 5)
    fw_ = _FILL_WHITE[0]
    _FILL_WHITE[0] = False
    try:
        a_strict = _ink(pa) if fw_ else a
    finally:
        _FILL_WHITE[0] = fw_
    b = np.asarray(r, float).min(-1) < 235
    only_model = binary_opening(b & ~binary_dilation(a, iterations=tol), iterations=2)
    only_book = binary_opening(a_strict & ~binary_dilation(b, iterations=tol), iterations=2)
    base = 255 - (255 - pa) * 0.35                       # the book's picture, faded
    base[only_model] = [230, 30, 30]
    base[only_book] = [30, 90, 230]
    Image.fromarray(base.astype(np.uint8)).save(out)


def _arrow_heads(path) -> list:
    """The heads of the picture's arrows, in its pixels: each arrow runs from the piece drawn apart (its tail is
    next to that piece) to where the piece goes."""
    import numpy as np
    from PIL import Image
    from scipy.ndimage import label, distance_transform_edt
    rgb = np.asarray(Image.open(path).convert("RGB"), float)
    arrow = (rgb[..., 0] > 170) & (rgb[..., 1] > 12) & (rgb[..., 1] < 80) & (rgb[..., 2] > 15) & (rgb[..., 2] < 95)
    if arrow.sum() < 15:
        return []
    allm, main = _mask_of_picture(path), _mask_of_picture(path, main=True)
    apart = allm & ~main
    d_apart = distance_transform_edt(~apart) if apart.any() else None
    d_main = distance_transform_edt(~main) if main.any() else None
    lab, n = label(arrow)
    heads = []
    for k in range(1, n + 1):
        ys, xs = np.nonzero(lab == k)
        if len(xs) < 12:
            continue
        P = np.stack([xs, ys], 1).astype(float)
        c = P.mean(0)
        u, s_, vt = np.linalg.svd(P - c, full_matrices=False)
        t = (P - c) @ vt[0]
        e1, e2 = P[np.argmin(t)], P[np.argmax(t)]
        at = lambda d, e: float(d[int(e[1]), int(e[0])]) if d is not None else 1e9
        if min(at(d_apart, e1), at(d_apart, e2)) <= 30:
            head = e2 if at(d_apart, e1) < at(d_apart, e2) else e1      # the tail is by the piece drawn apart
        else:
            head = e1 if at(d_main, e1) < at(d_main, e2) else e2        # no such piece seen: the end at the model
        heads.append((float(head[0]), float(head[1])))
    return heads


def rank_poses(session, pdf, book: dict, step: int, out_dir, part, color, poses, page: int = 0, picture: int = -1,
               lat=None, lon=None, model: str | None = None, points=None) -> dict:
    """Candidate poses of one part (or subassembly) scored against the book's picture of `step`: the camera and
    the picture are fixed once from the model as it stands, then each pose is put in, drawn and taken out again.
    Returns per pose the outline overlap and the colour-layout overlap (same camera, so comparable)."""
    import numpy as np
    from PIL import Image
    from .session import render
    out_dir = Path(out_dir)
    mname = session._model_name(model) if model else session.main
    base = compare_step(session, pdf, book, step, out_dir, lat, lon, picture, mname, "rank_base", None, None, page)
    if "fit" not in base:
        return base
    pic = Path(base["picture"])
    n_big = _large_pieces(pic) if _arrow_heads(pic) else 1
    if n_big > 1:
        # the book draws a whole subassembly apart: which large piece is the model as it stands? The one the
        # model (without the part) fits best, each tried with its own camera search
        fixed = dict(page=base.get("from_page", page), picture=base.get("picture_index", picture)
                     if base.get("picture_index") is not None else picture)
        best = None
        for kb in range(min(n_big, 3)):
            _BODY[str(pic)] = kb
            b2 = compare_step(session, pdf, book, step, out_dir, lat, lon, fixed["picture"], mname, "rank_base",
                              None, None, fixed["page"])
            if "fit" in b2 and Path(b2["picture"]) == pic and (best is None or b2["fit"] > best[1]["fit"]):
                best = (kb, b2)
        if best is not None:
            _BODY[str(pic)] = best[0]
            base = best[1]
        else:
            _BODY.pop(str(pic), None)
    try:
        return _rank_poses_body(session, book, step, out_dir, part, color, poses, mname, base, pic, points)
    finally:
        _BODY.pop(str(pic), None)


def _rank_poses_body(session, book, step, out_dir, part, color, poses, mname, base, pic, points):
    import numpy as np
    from PIL import Image
    from .session import render
    la, lo, roll = base["lat"], base["lon"], base.get("roll", 0)
    pm = _mask_of_picture(pic, main=True)
    tm, tc = _norm(pm), _picture_classes(pic)
    tmp = out_dir / "rank.png"
    # arrows: where each pose would put the part in the book's picture, against the arrows' heads. The model as it
    # stands (without the part) and the book's model body share a box; the part alone is drawn in that same frame.
    heads = _arrow_heads(pic)
    to_book = None
    box = None
    if heads:
        drawn = [r.id for r in session.models[mname].refs if (r.step or 0) <= step]
        insts_, owners_ = session._instances_of(mname)
        bp = []
        for ins_, o_ in zip(insts_, owners_):
            if o_.split(".")[0] in drawn:
                f_ = session.doc().scope.flat(ins_.part)
                if f_ is not None and len(f_.tris):
                    lo_, hi_ = f_.bbox()
                    c_ = np.array([[x, y, z] for x in (lo_[0], hi_[0]) for y in (lo_[1], hi_[1])
                                   for z in (lo_[2], hi_[2])])
                    bp.append(c_ @ ins_.m[:3, :3].T + ins_.m[:3, 3])
        box = np.vstack(bp) if bp else None
        render(session, tmp, model=mname, lat=la, lon=lo, size=(480, 360), step=step, others="normal",
               frame=drawn or None)
        bm = np.asarray(Image.open(tmp).convert("RGB"), float).min(-1) < 235
        if roll:
            bm = bm[::-1, ::-1]
        if bm.any() and pm.any():
            ry, rx = np.nonzero(bm); by, bx = np.nonzero(pm)
            rc = np.array([(rx.min() + rx.max()) / 2, (ry.min() + ry.max()) / 2])
            bc = np.array([(bx.min() + bx.max()) / 2, (by.min() + by.max()) / 2])
            kk = max(bx.max() - bx.min(), by.max() - by.min()) / max(rx.max() - rx.min(), ry.max() - ry.min(), 1)
            to_book = lambda p: bc + (np.asarray(p, float) - rc) * kk
    rows = []
    for k, M in enumerate(poses):
        n0 = len(session._undo)
        try:
            rid = session.add(part, color, m=M, step=step, model=mname)
            render(session, tmp, model=mname, lat=la, lon=lo, size=(240, 180), step=step, others="normal")
            rgb = np.asarray(Image.open(tmp).convert("RGB"), float)
            if roll:
                rgb = rgb[::-1, ::-1]
            raw = rgb.min(-1) < 235
            row = dict(k=k, fit=round(_iou(_norm(raw), tm), 3),
                       colour_fit=round(_colour_iou(_colour_classes(rgb, raw), tc), 3))
            if to_book is not None and points is not None and box is not None and len(points[k]):
                # where this pose's joints are (the holes its pins go into), in the book's picture: each to the
                # nearest arrow head
                from .render import project, View
                pp = project(points[k], box, (480, 360), View(la, lo))
                if roll:
                    pp = np.array([480.0, 360.0]) - pp
                ds = [min(np.hypot(*(to_book(p_) - np.asarray(h))) for h in heads) for p_ in pp]
                row["arrow_px"] = round(float(np.mean(ds)), 1)
            elif to_book is not None:
                render(session, tmp, model=mname, lat=la, lon=lo, size=(480, 360), step=step, others="normal",
                       only=[rid], frame=drawn or None)
                pmk = np.asarray(Image.open(tmp).convert("RGB"), float).min(-1) < 235
                if roll:
                    pmk = pmk[::-1, ::-1]
                if pmk.any():
                    py, px = np.nonzero(pmk)
                    q = to_book([px.mean(), py.mean()])
                    row["arrow_px"] = round(float(min(np.hypot(q[0] - h[0], q[1] - h[1]) for h in heads)), 1)
            rows.append(row)
        except Exception as e:
            rows.append(dict(k=k, error=str(e)[:80]))
        finally:
            while len(session._undo) > n0:
                session.undo()
    return dict(lat=la, lon=lo, picture=str(pic), fit_without=base["fit"], rows=rows, arrows=len(heads),
                **{k_: base[k_] for k_ in ("drawn_apart", "note") if base.get(k_)})


def _part_outside(pic, rend, part_pngs, size=800, tol=2) -> dict:
    """For each part rendered alone in the same frame as `rend`: the share of its outline that falls where the
    book draws nothing (once the two drawings' boxes are matched as in _difference) - a part placed elsewhere
    than the book has it lies mostly outside the book's drawing."""
    from PIL import Image
    from scipy.ndimage import binary_dilation
    pm = _mask_of_picture(pic, main=True)
    r_im = Image.open(rend).convert("RGB")
    rm = np.asarray(r_im, float).min(-1) < 235
    if not pm.any() or not rm.any():
        return {}
    ys, xs = np.nonzero(pm)
    p = Image.open(pic).convert("RGB").crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    s = size / max(p.width, p.height)
    W, H = max(1, round(p.width * s)), max(1, round(p.height * s))
    a = _ink(np.asarray(p.resize((W, H)), float))
    a = binary_dilation(a, iterations=tol)
    ry, rx = np.nonzero(rm)
    box = (rx.min(), ry.min(), rx.max() + 1, ry.max() + 1)
    out = {}
    for pid, path in part_pngs.items():
        im = Image.open(path).convert("RGB")
        if im.size != r_im.size:
            continue
        m = np.asarray(im, float).min(-1) < 235
        if not m.any():
            continue
        mm = Image.fromarray((m * 255).astype(np.uint8)).crop(box).resize((W, H))
        b = np.asarray(mm) > 127
        if b.sum() < 20:
            continue
        out[pid] = round(float((b & ~a).sum() / b.sum()), 2)
    return out


def step_model(session, step: int) -> str:
    """The model whose parts carry that step most (a subassembly built in its own steps is drawn on its own)."""
    cnt = collections.Counter()
    doc = session.doc()
    for name, mdl in session.models.items():
        for r in mdl.refs:
            if r.step == step and doc.is_part(r.name):
                cnt[name] += 1
    name = cnt.most_common(1)[0][0] if cnt else session.main
    # a callout built as a submodel and put in place in the same step: the book draws the step's whole model
    seen = {name}
    while name != session.main:
        parent = next((pn for pn, mdl in session.models.items()
                       if any(r.name.lower() == name.lower() and r.step == step for r in mdl.refs)), None)
        if parent is None or parent in seen:
            break
        seen.add(parent)
        name = parent
    return name


def _piece_being_built(session, model: str, step: int):
    """Among the model's parts up to `step`, the top-level ids of the joined piece that the step's new parts
    belong to - None when everything built so far is one piece, or the step's parts are spread over pieces."""
    from .connect import find_joints
    refs = {r.id: r for r in session.models[model].refs}
    insts, owners = session._instances_of(model)
    top = [o.split(".")[0] if o else None for o in owners]
    keep = [k for k, t in enumerate(top) if t in refs and (refs[t].step or 0) <= step]
    if len(keep) < 2:
        return None
    try:
        js, _ = find_joints([insts[k] for k in keep], session.an.cdb, session.doc().scope)
    except Exception:
        return None
    parent = list(range(len(keep)))
    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for j in js:
        if j.kind != "align":
            parent[root(j.a)] = root(j.b)
    first = {}
    for i, k in enumerate(keep):                       # a placed submodel is one thing
        if top[k] in first:
            parent[root(i)] = root(first[top[k]])
        else:
            first[top[k]] = i
    comps = collections.defaultdict(set)
    for i, k in enumerate(keep):
        comps[root(i)].add(top[k])
    if len(comps) < 2:
        return None
    new = {t for t in first if refs[t].step == step}
    if not new:
        return None
    # the step's parts need not be joined to one another yet (two pins put into one beam are; a part laid next
    # to the piece is not): the piece holding most of them, when the rest are loose single parts
    best = max(comps.values(), key=lambda c: len(c & new))
    stray = [c for c in comps.values() if c is not best and c & new]
    if not (best & new) or any(len(c) > 1 for c in stray):
        return None
    piece = set(best)
    for c in stray:
        piece |= c
    if len(piece) == len(first):
        return None
    return sorted(piece, key=lambda t: (refs[t].step or 0, t))


def compare_step(session, pdf, book: dict, step: int, out_dir, lat=None, lon=None, picture: int = -1,
                 model: str | None = None, name: str = "", parts=None, explode=None, page: int = 0) -> dict:
    """See _compare_step. explode={id: [dx, dy, dz]}: parts (or a placed submodel) shifted by that much for the
    comparison only - as the book draws a subassembly pulled apart along its arrows - and put back after."""
    moved = []
    if explode:
        for rid, d in explode.items():
            mname = model and session._model_name(model) or session.main
            r = session.find(rid, mname)
            moved.append((r, r.m.copy()))
            r.m = r.m.copy(); r.m[:3, 3] += np.asarray(d, float)
        session._doc_cache = None
    try:
        # white parts in the model up to this step?
        mname_ = model and session._model_name(model) or step_model(session, step)
        def white(code):
            try:
                c_ = session.lib.colours.get(code)
                return c_ is not None and min(getattr(c_, "rgb", (0, 0, 0))) >= 235 and getattr(c_, "alpha", 255) >= 250
            except Exception:
                return False
        _FILL_WHITE[0] = any(white(r.color) for r in session.models[mname_].refs if (r.step or 0) <= step)
        return _compare_step(session, pdf, book, step, out_dir, lat, lon, picture, model, name, parts, page)
    finally:
        _FILL_WHITE[0] = False
        for r, m0 in moved:
            r.m = m0
        if moved:
            session._doc_cache = None


def _compare_step(session, pdf, book: dict, step: int, out_dir, lat=None, lon=None, picture: int = -1,
                  model: str | None = None, name: str = "", parts=None, page: int = 0) -> dict:
    """How well the model up to `step` matches the book's picture of that step: the outline overlap (0..1) of
    the book's drawing and a render from the camera that fits it best (searched unless lat/lon are given), and
    a side-by-side picture."""
    import numpy as np
    from PIL import Image
    from .session import render
    out_dir = Path(out_dir)
    stem = name or f"step{step}"
    st_ = next((s for s in book["steps"] if s["step"] == step), None)
    if page:
        # a named page (a step running over several pages, or a later picture of the model): its pictures,
        # largest first
        ims, _ = _page_pictures(pdf, page, out_dir / "book")
        cands = [Path(i["src"]) for i in sorted(ims, key=lambda i: -i["w"] * i["h"])]
        if not cands:
            return dict(step=step, error=f"no pictures on page {page}")
        if picture >= len(cands):
            return dict(step=step, error=f"picture={picture} but page {page} has {len(cands)} pictures "
                                         f"(0-{len(cands) - 1})")
        pic = cands[max(picture, 0)]
        n_own = min(len(cands), 4)
    else:
        pic, cands, *n_own = step_picture(pdf, book, step, out_dir / "book", picture)
        n_own = n_own[0] if n_own else len(cands)
    if pic is None:
        return dict(step=step, error="no picture found for that step")
    if picture >= len(cands):
        more = ""
        if st_ is not None and st_.get("last_page", st_["page"]) > st_["page"]:
            more = f"; the step runs on to page {st_['last_page']}: page={st_['last_page']} takes that page's pictures"
        return dict(step=step, error=f"picture={picture} but the page has {len(cands)} pictures "
                                     f"(0-{len(cands) - 1}){more}")
    # a page often has several pictures (callouts, parts drawn apart): unless one was picked, take the one the
    # model's renders match best
    pool = cands[:min(n_own, 4)] if picture < 0 and n_own > 1 else [pic]
    if picture < 0 and parts is None and len(pool) > 1:
        # the whole model is in the step's big picture; the small ones are a callout's sub-steps (parts drawn
        # alone), and one of them can outscore the big picture by accident (42031 step 9)
        def area(c):
            try:
                w_, h_ = Image.open(c).size
                return w_ * h_
            except Exception:
                return 0
        big = max(area(c) for c in pool)
        pool = [c for c in pool if area(c) >= 0.5 * big] or pool
    tgt = lambda c: (str(c), _norm(_mask_of_picture(c, main=True)), _picture_classes(c))
    targets = [tgt(c) for c in pool]
    model = session._model_name(model) if model else step_model(session, step)
    if not page and st_ is not None and picture < 0 and st_.get("last_page", st_["page"]) > st_["page"]:
        # a step running over several pages (its callout, then where it goes): its later pages' pictures too
        for p in range(st_["page"] + 1, st_["last_page"] + 1):
            ims, _ = _page_pictures(pdf, p, out_dir / "book")
            targets += [tgt(Path(i["src"])) for i in sorted(ims, key=lambda i: -i["w"] * i["h"])[:3]]
    if model != session.main and picture < 0 and not page:
        # a subassembly drawn on its own: its pictures may be on the callout pages before the step's page
        extra = []
        cps = callout_pages(book, step)
        # the whole subassembly against the finished callout (its last page); sub-steps (parts=) against all
        for p in (cps if parts else cps[-1:]):
            ims, _ = _page_pictures(pdf, p, out_dir / "book")
            extra += [Path(i["src"]) for i in sorted(ims, key=lambda i: -i["w"] * i["h"])[:3]]
        if extra:
            targets += [tgt(c) for c in extra[:8]]
    tmp = out_dir / "fit.png"
    only_ = [parts]
    free_ = [None]            # image rolls to try: a piece drawn on its own has its own pose in the book
    def score(la, lo, size=(240, 180)):
        parts = only_[0]
        if free_[0]:
            render(session, tmp, model=model, lat=la, lon=lo, size=size, step=step, others="normal", only=parts)
            im_ = Image.open(tmp).convert("RGB")
            best_ = None
            for ro in free_[0]:
                rgb_ = np.asarray(im_.rotate(ro, expand=True, fillcolor=(255, 255, 255)) if ro % 360 else im_, float)
                raw = rgb_.min(-1) < 235
                m, cm = _norm(raw), _colour_classes(rgb_, raw)
                c_ = max((0.5 * _iou(m, t) + 0.5 * _colour_iou(cm, tc), _iou(m, t), p, ro % 360)
                         for p, t, tc in targets)
                best_ = c_ if best_ is None else max(best_, c_)
            return best_
        # the camera is chosen by outline and colour layout together: outlines alone cannot tell a view from
        # its opposite (42026 step 7 was matched from behind); the reported fit stays the outline overlap
        render(session, tmp, model=model, lat=la, lon=lo, size=size, step=step, others="normal", only=parts)
        rgb_ = np.asarray(Image.open(tmp).convert("RGB"), float)
        raw = rgb_.min(-1) < 235
        m, cm = _norm(raw), _colour_classes(rgb_, raw)
        best_ = max((0.5 * _iou(m, t) + 0.5 * _colour_iou(cm, tc), _iou(m, t), p, 0) for p, t, tc in targets)
        if la < 0:
            # a model turned over is drawn upside down in the book: the render from below, rolled 180 degrees
            m2, cm2 = _norm(raw[::-1, ::-1]), _colour_classes(rgb_[::-1, ::-1], raw[::-1, ::-1])
            best_ = max(best_, max((0.5 * _iou(m2, t) + 0.5 * _colour_iou(cm2, tc), _iou(m2, t), p, 180)
                                   for p, t, tc in targets))
        return best_
    def at(la, lo):
        key_, f_, p_, r_ = score(la, lo)
        return (key_, la, lo, p_, r_, f_)
    def search():
        if lat is not None and lon is not None:
            return at(lat, lon)
        if free_[0]:
            # any pose: views all round (coarse), each turned in the picture's plane; then view and roll refined
            rolls = free_[0]
            best = max(at(la, lo) for la in (-55, -20, 15, 45, 75) for lo in range(-180, 180, 30))
            for span_v, span_r in ((12, 20), (6, 10)):
                free_[0] = tuple(best[4] + d for d in (-span_r, 0, span_r))
                for dla in (-span_v, 0, span_v):
                    for dlo in (-span_v, 0, span_v):
                        best = max(best, at(best[1] + dla, best[2] + dlo))
            free_[0] = rolls
            return best
        grid = [at(la, lo) for la in (-30, 15, 30, 45) for lo in range(-180, 180, 20)]
        best = max(grid)
        # books draw from above nearly always: a view from below must win clearly (outlines of a flat-ish
        # model match about as well from either side)
        above = max(g for g in grid if g[1] > 0)
        if best[1] < 0 and best[0] - above[0] < 0.03:
            best = above
        for dla in (-8, 0, 8):                        # refine around the best
            for dlo in (-10, -5, 0, 5, 10):
                if dla or dlo:
                    best = max(best, at(best[1] + dla, best[2] + dlo))
        # a book keeps its view over many steps: when the camera of the last comparison is as good as the best
        # found (within 0.02), keep it - the difference images of consecutive steps then line up (asked for by
        # three runs: "its lat/lon change from step to step")
        prev = getattr(session, "_book_cam", {}).get((str(pdf), model))
        if prev is not None and (prev[0], prev[1]) != (best[1], best[2]):
            keep = at(prev[0], prev[1])
            if keep[0] >= best[0] - 0.02:
                best = keep
        return best
    best = search()
    shows = None
    if parts is None:
        # a book often starts a second subassembly on its own and joins it later: its pictures then show that
        # piece alone, and a flat model (everything built so far) can never match them (42031 steps 6-16)
        # ... or builds a few steps' parts on their own and brings them in later, while the model has them in
        # place already (a flat official file; an agent that put them where they end up): the parts of steps
        # k..step alone. Which of these to try is told by the picture's colours (one small render each).
        refs_ = [r for r in session.models[model].refs if (r.step or 0) <= step]
        cands_ = []
        near_ids = set()                      # candidates of the last ten steps (the colour ranking's pool)
        piece = _piece_being_built(session, model, step)
        if piece:
            cands_.append((piece, "the piece this step builds on"))
        for k in range(step, max(step - 25, 0), -1):
            ids_ = [r.id for r in refs_ if (r.step or 0) >= k]
            if not ids_ or len(ids_) >= len(refs_):
                continue
            if all(set(ids_) != set(c) for c, _ in cands_):
                cands_.append((ids_, f"the parts of step {k}" if k == step else f"the parts of steps {k}-{step}"))
                if k > step - 10:
                    near_ids.add(id(ids_))
        if cands_:
            # which of them to try: outline and colours against the picture from the camera of the last
            # comparison (a book keeps its view), or from four standard ones - a colour histogram alone could
            # not tell "steps 37-40" from "steps 33-40" (stage J: 8 of 10 runs passed parts= by hand)
            big_t = max(targets, key=lambda t: Image.open(t[0]).size[0] * Image.open(t[0]).size[1])
            cam_ = getattr(session, "_book_cam", {}).get((str(pdf), model))
            cams_ = [cam_] if cam_ else [(30, 45), (30, 135), (30, -45), (30, -135)]
            def sim(ids_):
                v_ = 0.0
                for la_, lo_ in cams_:
                    render(session, tmp, model=model, lat=la_, lon=lo_, size=(160, 120), step=step,
                           others="normal", only=ids_)
                    rgb_ = np.asarray(Image.open(tmp).convert("RGB"), float)
                    raw_ = rgb_.min(-1) < 235
                    v_ = max(v_, 0.5 * _iou(_norm(raw_), big_t[1]) + 0.5 * _colour_iou(_colour_classes(rgb_, raw_), big_t[2]))
                return v_
            # ... and the colours alone, whatever the camera (the remembered camera is the wrong one right
            # after the book turns the model): the two rankings each put their two best forward
            def hist(cls):
                h_ = np.bincount(cls[cls != 255].ravel(), minlength=8)[:8].astype(float)
                return h_ / max(h_.sum(), 1.0)
            hp = hist(big_t[2])
            def sim_h(ids_):
                render(session, tmp, model=model, lat=30, lon=45, size=(160, 120), step=step, others="normal",
                       only=ids_)
                rgb_ = np.asarray(Image.open(tmp).convert("RGB"), float)
                return 1.0 - 0.5 * float(np.abs(hist(_colour_classes(rgb_, rgb_.min(-1) < 235)) - hp).sum())
            # first the colour ranking over the last ten steps (and the piece), as before; then what the outline
            # ranking adds from up to 25 steps back - each can only replace the result by fitting 0.05 better
            h_whole = sim_h(None)
            ranked_h = sorted(((sim_h(c), c, w) for c, w in cands_ if id(c) in near_ids or c is piece),
                              key=lambda x: -x[0])
            tries = [x for x in ranked_h if x[0] >= h_whole + 0.05][:2]
            if piece and all(x[1] is not piece for x in tries):
                tries.append((0.0, piece, "the piece this step builds on"))     # joined pieces always get a try
            n_first = len(tries)
            s_whole = sim(None)
            ranked = sorted(((sim(c), c, w) for c, w in cands_), key=lambda x: -x[0])
            for x in [x for x in ranked if x[0] >= s_whole + 0.05][:2]:
                if all(x[1] is not t_[1] for t_ in tries):
                    tries.append(x)
            freed = False
            for i_try, (_s, c, w) in enumerate(tries):
                if i_try == n_first:
                    freed = False                # the added candidates get one free search of their own
                only_[0] = c
                alt = search()
                if alt[5] < 0.70 and lat is None and not freed:
                    freed = True                 # once per group: the first candidate the upright views do not fit
                    # drawn on its own a piece has its own pose (the book turns it between steps; a loose piece
                    # in the model lies however it was built): any view, any roll - taken only if clearly better
                    free_[0] = tuple(range(0, 360, 45))
                    alt2 = search()
                    free_[0] = None
                    if alt2[5] >= alt[5] + 0.05:
                        alt = alt2
                if alt[5] >= best[5] + 0.05:
                    best, parts, shows = alt, c, (c, w)
            only_[0] = parts
    # the step's own parts drawn apart from the model, and large (a beam held off with arrows): the book's body is
    # the model before this step, and a render with the new parts in place cannot match it - choose the camera
    # and the fit on the model without them (42031 step 34: 0.53 with the L beam in place)
    body_only = False
    if lat is None or lon is None:
        try:
            pb_ = Path(best[3])
            main_ = _mask_of_picture(pb_, main=True)
            big_apart = (_mask_of_picture(pb_) & ~main_).sum() >= 0.06 * max(int(main_.sum()), 1)
        except Exception:
            big_apart = False
        # ... or a second large piece in the picture (a beam as big as a tenth of the model, held off with
        # arrows, is kept in the outline as if it were a subassembly): the body is the largest piece alone
        two_ = False
        try:
            two_ = not big_apart and str(pb_) not in _BODY and _large_pieces(pb_) >= 2
        except Exception:
            pass
        if big_apart or two_:
            rs_ = {r.id: (r.step or 0) for r in session.models[model].refs}
            cur_ = list(parts) if parts is not None else [i for i, s_ in rs_.items() if s_ <= step]
            body_ = [i for i in cur_ if rs_.get(i.split(".")[0], 0) < step]
            if body_ and len(body_) < len(cur_):
                saved_t = list(targets)
                if two_:
                    _BODY[str(pb_)] = 0
                    targets[:] = [tgt(Path(t[0])) if t[0] == str(pb_) else t for t in targets]
                only_[0] = body_
                alt = search()
                only_[0] = parts
                if alt[5] >= best[5] + 0.05:
                    best, body_only = alt, True
                elif two_:
                    _BODY.pop(str(pb_), None)
                    targets[:] = saved_t
    _key, la, lo, pic, roll, f = best
    if (lat is None or lon is None) and roll in (0, 180):
        if not hasattr(session, "_book_cam"):
            session._book_cam = {}
        session._book_cam[(str(pdf), model)] = (la, lo)
    pic = Path(pic)
    rend = out_dir / f"{stem}_render.png"
    # the frame fixed to everything drawn, so each new part drawn alone below lands on the same pixels
    _refs = {r.id: r for r in session.models[model].refs}
    drawn = [r.id for r in session.models[model].refs if (r.step or 0) <= step and (not parts or r.id in parts)]
    render(session, rend, model=model, lat=la, lon=lo, size=(480, 360), step=step, only=parts, frame=drawn or None)
    if roll:
        Image.open(rend).convert("RGB").rotate(roll, expand=True, fillcolor=(255, 255, 255)).save(rend)
    new_ids = [r.id for r in session.models[model].refs if r.step == step and (not parts or r.id in parts)]
    part_pngs = {}
    for pid in new_ids[:16]:
        pp = out_dir / f"{stem}_part_{pid}.png"
        try:
            render(session, pp, model=model, lat=la, lon=lo, size=(480, 360), step=step, only=[pid],
                   frame=drawn or None)
        except Exception:
            continue
        if roll:
            Image.open(pp).convert("RGB").rotate(roll, expand=True, fillcolor=(255, 255, 255)).save(pp)
        part_pngs[pid] = pp
    a, b = Image.open(pic).convert("RGB"), Image.open(rend).convert("RGB")
    h = 300
    a = a.resize((max(1, a.width * h // a.height), h)); b = b.resize((max(1, b.width * h // b.height), h))
    sheet = Image.new("RGB", (a.width + b.width + 10, h), "white")
    sheet.paste(a, (0, 0)); sheet.paste(b, (a.width + 10, 0))
    sp = out_dir / f"{stem}_compare.png"
    sheet.save(sp)
    ov = out_dir / f"{stem}_overlay.png"
    _overlay(pic, rend, ov)
    df = out_dir / f"{stem}_difference.png"
    _difference(pic, rend, df)
    outside = _part_outside(pic, rend, part_pngs) if part_pngs else {}
    for pp in part_pngs.values():
        try:
            Path(pp).unlink()
        except OSError:
            pass
    extra_ = {}
    if shows:
        extra_["shows_only"] = dict(parts=shows[0][:40], n=len(shows[0]),
                                    why=f"the book's picture matches {shows[1]} alone (the book builds them apart "
                                        "from the rest and brings them in later): everything else is left out of "
                                        "the comparison")
    # parts drawn apart (left out of the book's outline above): the fit cannot say where they go
    try:
        from scipy.ndimage import label as _label
        apart = _mask_of_picture(pic) & ~_mask_of_picture(pic, main=True)
        lab_, n_ = _label(apart)
        k_apart = int(sum(1 for s_ in np.bincount(lab_.ravel())[1:] if s_ >= 20)) if n_ else 0
        if k_apart:
            extra_["drawn_apart"] = ("the book's picture draws some pieces apart from the model (arrows): they "
                                     "are left out of the comparison, so the fit says nothing about where they "
                                     "go - follow the arrow, or the next step's picture")
            if body_only:
                extra_["drawn_apart"] += ("; the camera and the fit are those of the model without this step's "
                                          "parts (the book draws them held off) - in the difference image they "
                                          "show red where your model has them")
    except Exception:
        pass
    # a detail view: the book's drawing runs out of its picture (the model is cut at the frame), so its outline is
    # not the model's and neither the fit nor the difference means anything
    try:
        pm_ = _mask_of_picture(pic, main=True)
        edge = np.concatenate([pm_[0], pm_[-1], pm_[:, 0], pm_[:, -1]])
        if edge.mean() > 0.08:
            extra_["note"] = ("the book's picture shows only part of the model (the drawing is cut at the "
                              "picture's edge): fit and difference are not meaningful here - compare by eye, or "
                              "use another picture (picture=k, page=N)")
    except Exception:
        pass
    # only when the views agree (a poor fit - a picture drawn apart, a wrong camera - puts everything "outside"),
    # and only parts mostly off the book's drawing: a hint where to look, not a verdict (hidden parts and shifts
    # along the line of sight do not show; on 9390 steps 12-16 it caught 2 of ~12 misplaced parts, 0 false)
    if outside and f >= 0.65 and not body_only:
        sus = {k: v for k, v in sorted(outside.items(), key=lambda kv: -kv[1]) if v >= 0.3}
        if sus:
            extra_["new_parts_outside_book"] = sus
    return dict(step=step, model=model, fit=round(f, 3), lat=la, lon=lo, **({"roll": int(roll)} if roll else {}), **extra_, picture=str(pic), compare=str(sp),
                overlay=str(ov), difference=str(df), pictures_on_page=len(cands),
                picture_index=([str(c) for c in cands].index(str(pic)) if str(pic) in [str(c) for c in cands] else None),
                **({"from_page": int(Path(pic).parent.name.lstrip("p"))} if str(pic) not in [str(c) for c in cands]
                   else {}))
