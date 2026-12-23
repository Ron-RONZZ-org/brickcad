"""Print-ready box and gusseted-paper-bag nets: faces, cut/fold lines, SVG/PDF dielines, tiled printing.

A box net is a straight tuck-end carton (front, back, two sides, top and bottom lids with tuck flaps, dust
flaps and a glue tab); a bag net is a single-sheet gusseted paper bag strip (front, two gussets, back,
top hem, bottom closure flaps and a glue tab).  Faces and their shared edges are held in millimetres.

Tiled printing (`plan_tiles`) packs whole faces onto the printable area of the chosen paper whenever they
fit.  A face is split across pages only when it is larger than a page; the split seams get an extra glue
fold tab, and fold edges between separate pieces get glue tabs too so the printed sheets can be glued
back into a box/bag.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

MM = 72.0 / 25.4               # points per millimetre

GLUE_TAB_MM = 15.0
TUCK_MM = 15.0


@dataclass
class Face:
    id: str
    label: str
    x: float
    y: float
    w: float
    h: float
    art: str | None = None
    kind: str = "panel"          # panel | flap | tuck | tab | hem
    tab_sides: set = field(default_factory=set)


@dataclass
class Net:
    format: str
    width_mm: float
    height_mm: float
    faces: list
    folds: list                  # [((x0,y0),(x1,y1)), ...]
    cuts: list
    adjacency: list = field(default_factory=list)   # [(face_id, side, other_id, other_side)]
    box_mm: tuple = (0.0, 0.0, 0.0)


def _edges(f: Face):
    x0, y0, x1, y1 = f.x, f.y, f.x + f.w, f.y + f.h
    return {
        "top": ((x0, y0), (x1, y0)),
        "bottom": ((x0, y1), (x1, y1)),
        "left": ((x0, y0), (x0, y1)),
        "right": ((x1, y0), (x1, y1)),
    }


def _fold_cut(faces):
    segs = {}
    owners = {}
    for f in faces:
        for side, (a, b) in _edges(f).items():
            key = tuple(sorted((tuple(round(v, 3) for v in a), tuple(round(v, 3) for v in b))))
            segs[key] = segs.get(key, 0) + 1
            owners.setdefault(key, []).append((f, side))
    folds, cuts, adj = [], [], []
    seen_adj = set()
    for key, n in segs.items():
        seg = (key[0], key[1])
        if n >= 2:
            folds.append(seg)
            if len(owners[key]) == 2:
                (f1, s1), (f2, s2) = owners[key]
                pair = (min(f1.id, f2.id), max(f1.id, f2.id), s1, s2)
                if pair not in seen_adj:
                    seen_adj.add(pair)
                    adj.append((f1.id, s1, f2.id, s2))
        else:
            cuts.append(seg)
    return folds, cuts, adj


def box_net(w_mm: float, h_mm: float, d_mm: float, glue: float = GLUE_TAB_MM) -> Net:
    """Straight tuck-end carton net, origin at top-left; returns the faces and fold/cut lines."""
    w, h, d = float(w_mm), float(h_mm), float(d_mm)
    if min(w, h, d) <= 0:
        raise ValueError(f"box dimensions must be positive, got {w_mm}x{h_mm}x{d_mm}")
    t = min(TUCK_MM, max(8.0, d * 0.25))
    dust = max(10.0, d * 0.55)
    band_y = max(d + t, dust)
    faces = []
    x = 0.0
    faces.append(Face("glue", "glue tab", x, band_y, glue, h, None, "tab")); x += glue
    faces.append(Face("left_side", "left side", x, band_y, d, h, "side", "panel")); x += d
    front_x = x
    faces.append(Face("front", "front", x, band_y, w, h, "front", "panel")); x += w
    right_x = x
    faces.append(Face("right_side", "right side", x, band_y, d, h, "side", "panel")); x += d
    back_x = x
    faces.append(Face("back", "back", x, band_y, w, h, "back", "panel")); x += w
    # lids and tuck flaps
    faces.append(Face("top_lid", "top lid", back_x, band_y - d, w, d, "top", "flap"))
    faces.append(Face("top_tuck", "top tuck", back_x, band_y - d - t, w, t, None, "tuck"))
    faces.append(Face("bottom_lid", "bottom lid", front_x, band_y + h, w, d, None, "flap"))
    faces.append(Face("bottom_tuck", "bottom tuck", front_x, band_y + h + d, w, t, None, "tuck"))
    # dust flaps on the sides
    for fid, fx, name in (("left_side", glue, "left"), ("right_side", right_x, "right")):
        faces.append(Face(f"{fid}_dust_top", f"{name} dust top", fx, band_y - dust, d, dust, None, "flap"))
        faces.append(Face(f"{fid}_dust_bottom", f"{name} dust bottom", fx, band_y + h, d, dust, None, "flap"))
    folds, cuts, adj = _fold_cut(faces)
    total_w = glue + 2 * d + 2 * w
    total_h = band_y + h + max(d + t, dust)
    return Net("box", total_w, total_h, faces, folds, cuts, adj, (w, h, d))


def bag_net(w_mm: float, h_mm: float, d_mm: float, glue: float = GLUE_TAB_MM,
            hem: float = 30.0, bottom: float | None = None) -> Net:
    """Gusseted paper-bag net: front, gussets, back, top hem, bottom flaps and a glue tab."""
    w, h, d = float(w_mm), float(h_mm), float(d_mm)
    if min(w, h, d) <= 0:
        raise ValueError(f"bag dimensions must be positive, got {w_mm}x{h_mm}x{d_mm}")
    bf = float(bottom) if bottom is not None else max(25.0, d * 0.55)
    band_y = hem
    faces = []
    x = 0.0
    faces.append(Face("glue", "glue tab", x, band_y, glue, h, None, "tab")); x += glue
    front_x = x
    faces.append(Face("front", "front", x, band_y, w, h, "front", "panel")); x += w
    g1 = x
    faces.append(Face("gusset_left", "gusset left", x, band_y, d, h, "side", "panel")); x += d
    back_x = x
    faces.append(Face("back", "back", x, band_y, w, h, "back", "panel")); x += w
    g2 = x
    faces.append(Face("gusset_right", "gusset right", x, band_y, d, h, "side", "panel")); x += d
    # hem pieces above every panel
    for fid, fx, fw, name in (("front", front_x, w, "hem front"), ("gusset_left", g1, d, "hem left"),
                              ("back", back_x, w, "hem back"), ("gusset_right", g2, d, "hem right")):
        faces.append(Face(f"{fid}_hem", name, fx, 0.0, fw, hem, None, "hem"))
    # bottom closure flaps below every panel
    for fid, fx, fw, name in (("front", front_x, w, "bottom front"), ("gusset_left", g1, d, "bottom left"),
                              ("back", back_x, w, "bottom back"), ("gusset_right", g2, d, "bottom right")):
        faces.append(Face(f"{fid}_bottom", name, fx, band_y + h, fw, bf, None, "flap"))
    folds, cuts, adj = _fold_cut(faces)
    total_w = glue + 2 * w + 2 * d
    total_h = hem + h + bf
    return Net("bag", total_w, total_h, faces, folds, cuts, adj, (w, h, d))


# ---------------------------------------------------------------- SVG / PDF dielines
def _svg_line(seg, cls):
    (x0, y0), (x1, y1) = seg
    return (f'<line class="{cls}" x1="{x0:.2f}" y1="{y0:.2f}" x2="{x1:.2f}" y2="{y1:.2f}"/>')


def dieline_svg(net: Net, path, labels: bool = True, bleed_mm: float = 3.0) -> str:
    """A vector SVG of the dieline: cut lines solid magenta, fold lines dashed cyan, panel labels."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    W, H = net.width_mm + 2 * bleed_mm, net.height_mm + 2 * bleed_mm
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W:.2f}mm" height="{H:.2f}mm" '
           f'viewBox="0 0 {W:.2f} {H:.2f}">',
           '<style>',
           '.cut{stroke:#e5007d;stroke-width:0.25;fill:none}',
           '.fold{stroke:#00a0e0;stroke-width:0.25;stroke-dasharray:2 1.5;fill:none}',
           '.face{fill:none;stroke:none}',
           '.lbl{font:2.2px sans-serif;fill:#444}',
           '</style>',
           f'<rect x="0" y="0" width="{W:.2f}" height="{H:.2f}" fill="#fff"/>',
           f'<g transform="translate({bleed_mm} {bleed_mm})">']
    for f in net.faces:
        out.append(f'<rect class="face" x="{f.x:.2f}" y="{f.y:.2f}" width="{f.w:.2f}" height="{f.h:.2f}"/>')
    for seg in net.cuts:
        out.append(_svg_line(seg, "cut"))
    for seg in net.folds:
        out.append(_svg_line(seg, "fold"))
    if labels:
        for f in net.faces:
            label = f.label + (f" ({f.w:.0f}x{f.h:.0f})" if f.kind == "panel" else "")
            out.append(f'<text class="lbl" x="{f.x + f.w / 2:.2f}" y="{f.y + f.h / 2:.2f}" '
                       f'text-anchor="middle">{_xml(label)}</text>')
    out.append('</g></svg>')
    path.write_text("\n".join(out), encoding="utf-8")
    return str(path)


def _xml(s):
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def _cmyk_col(c, m, y, k):
    from reportlab.lib.colors import CMYKColor
    return CMYKColor(c, m, y, k)


def dieline_pdf(net: Net, path, labels: bool = True, bleed_mm: float = 3.0,
                icc_profile=None) -> str:
    """A CMYK vector PDF of the dieline (cut solid, fold dashed)."""
    from reportlab.pdfgen import canvas
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    W, H = net.width_mm + 2 * bleed_mm, net.height_mm + 2 * bleed_mm
    c = canvas.Canvas(str(path), pagesize=(W * MM, H * MM))
    c.setTitle("brickcad dieline")
    cut = _cmyk_col(0.0, 1.0, 0.45, 0.0)
    fold = _cmyk_col(1.0, 0.0, 0.0, 0.0)
    grey = _cmyk_col(0, 0, 0, 0.75)

    def Y(y):
        return (H - bleed_mm - y) * MM

    def X(x):
        return (x + bleed_mm) * MM

    for seg in net.cuts:
        (x0, y0), (x1, y1) = seg
        c.setStrokeColor(cut)
        c.setLineWidth(0.25 * MM)
        c.setDash([])
        c.line(X(x0), Y(y0), X(x1), Y(y1))
    for seg in net.folds:
        (x0, y0), (x1, y1) = seg
        c.setStrokeColor(fold)
        c.setLineWidth(0.25)
        c.setDash([2 * MM * 0.4, 1.5 * MM * 0.4])
        c.line(X(x0), Y(y0), X(x1), Y(y1))
    c.setDash([])
    if labels:
        for f in net.faces:
            c.setFillColor(grey)
            c.setFont("Helvetica", min(8, max(4, f.h * 0.3)))
            label = f.label + (f" ({f.w:.0f}x{f.h:.0f})" if f.kind == "panel" else "")
            c.drawCentredString(X(f.x + f.w / 2), Y(f.y + f.h / 2), label)
    c.showPage()
    c.save()
    return str(path)


# ---------------------------------------------------------------- tiled printing
def _box_dims_fit(foot_w, foot_h, printable_w, printable_h):
    return foot_w <= printable_w + 1e-6 and foot_h <= printable_h + 1e-6


def _split_face(f: Face, tab_sides: set, printable_w: float, printable_h: float, glue: float):
    """Pieces of one face; never split if the face (plus its tabs) fits one page."""
    tabs_l = glue if "left" in tab_sides else 0.0
    tabs_r = glue if "right" in tab_sides else 0.0
    tabs_t = glue if "top" in tab_sides else 0.0
    tabs_b = glue if "bottom" in tab_sides else 0.0
    for cols in range(1, 9):
        for rows in range(1, 9):
            ok = True
            pieces = []
            for j in range(rows):
                for i in range(cols):
                    px = f.x + f.w * i / cols
                    py = f.y + f.h * j / rows
                    pw = f.w / cols
                    ph = f.h / rows
                    tl = tabs_l if i == 0 else glue
                    tr = tabs_r if i == cols - 1 else glue
                    tt = tabs_t if j == 0 else glue
                    tb = tabs_b if j == rows - 1 else glue
                    # tabs: (side, width); only sides facing a neighbour tab exist
                    tabs = {}
                    if i > 0:
                        tabs["left"] = tl
                    elif tabs_l:
                        tabs["left"] = tabs_l
                    if i < cols - 1 or tabs_r:
                        tabs["right"] = tr
                    if j > 0:
                        tabs["top"] = tt
                    elif tabs_t:
                        tabs["top"] = tabs_t
                    if j < rows - 1 or tabs_b:
                        tabs["bottom"] = tb
                    foot_w = pw + (tabs.get("left", 0) + tabs.get("right", 0))
                    foot_h = ph + (tabs.get("top", 0) + tabs.get("bottom", 0))
                    if not _box_dims_fit(foot_w, foot_h, printable_w, printable_h):
                        ok = False
                        break
                    pieces.append(dict(face=f, x=px, y=py, w=pw, h=ph, tabs=tabs,
                                       index=len(pieces) + 1,
                                       label=f.label + (f" [{len(pieces) + 1}]" if cols * rows > 1 else "")))
                if not ok:
                    break
            if ok:
                return pieces
    raise ValueError(f"face {f.id} ({f.w:.0f}x{f.h:.0f} mm) cannot be split to fit the printable area")


def plan_tiles(net: Net, paper_mm=(210.0, 297.0), margin_mm: float = 10.0,
               glue_mm: float = GLUE_TAB_MM, gap_mm: float = 4.0) -> dict:
    """Pack whole faces (split only when too big) onto pages; returns page placements."""
    pw, ph = float(paper_mm[0]), float(paper_mm[1])
    printable_w = pw - 2 * margin_mm
    printable_h = ph - 2 * margin_mm
    if printable_w <= 20 or printable_h <= 20:
        raise ValueError(f"paper {pw:.0f}x{ph:.0f} mm leaves no printable area at {margin_mm} mm margins")
    by_id = {f.id: f for f in net.faces}
    tabs_by_face = {}
    # fold edges between separate faces: give the larger face a glue tab on that edge
    for a_id, a_side, b_id, b_side in net.adjacency:
        fa, fb = by_id.get(a_id), by_id.get(b_id)
        if fa is None or fb is None:
            continue
        if fa.kind == "tab" or fb.kind == "tab":
            continue                      # the net's own glue tab already joins this edge
        if fa.kind == "tuck":
            owner, side = fb, b_side
        elif fb.kind == "tuck":
            owner, side = fa, a_side
        elif fa.w * fa.h <= fb.w * fb.h:
            owner, side = fa, a_side
        else:
            owner, side = fb, b_side
        if owner.kind != "tab":
            tabs_by_face.setdefault(owner.id, set()).add(side)
    pieces = []
    for f in net.faces:
        tabs = tabs_by_face.get(f.id, set()) if net.format in ("box", "bag") else set()
        for p in _split_face(f, tabs, printable_w, printable_h, glue_mm):
            p["face_id"] = f.id
            # footprint with tabs
            p["foot_w"] = p["w"] + p["tabs"].get("left", 0) + p["tabs"].get("right", 0)
            p["foot_h"] = p["h"] + p["tabs"].get("top", 0) + p["tabs"].get("bottom", 0)
            pieces.append(p)
    pieces.sort(key=lambda q: (-q["foot_h"], -q["foot_w"]))
    pages = []
    page = []
    cx, cy, row_h = margin_mm, margin_mm, 0.0
    for p in pieces:
        if cx + p["foot_w"] > margin_mm + printable_w + 1e-6:
            cx = margin_mm
            cy += row_h + gap_mm
            row_h = 0.0
        if cy + p["foot_h"] > margin_mm + printable_h + 1e-6:
            pages.append(page)
            page = []
            cx, cy, row_h = margin_mm, margin_mm, 0.0
        p = dict(p)
        p["page_x"] = cx
        p["page_y"] = cy
        page.append(p)
        cx += p["foot_w"] + gap_mm
        row_h = max(row_h, p["foot_h"])
    if page:
        pages.append(page)
    return dict(paper_mm=(pw, ph), margin_mm=margin_mm, glue_mm=glue_mm, gap_mm=gap_mm,
                printable_mm=(printable_w, printable_h), pages=pages)


def tiled_pdf(plan: dict, panel_images: dict, net: Net, path, palette=None, labels: bool = True,
              title: str = "", dpi: int = 300, icc_profile=None) -> str:
    """Render the tiled pages as a true-size multi-page CMYK PDF with glue tabs and scale bars."""
    from PIL import Image
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas as rl_canvas
    from .layout2d import to_cmyk
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pw, ph = plan["paper_mm"]
    pages = plan["pages"]
    c = rl_canvas.Canvas(str(path), pagesize=(pw * MM, ph * MM))
    c.setTitle(title or "brickcad tiled print")
    cut = _cmyk_col(0.0, 1.0, 0.45, 0.0)
    fold = _cmyk_col(1.0, 0.0, 0.0, 0.0)
    glue_fill = _cmyk_col(0.0, 0.0, 0.05, 0.08)
    black = _cmyk_col(0.0, 0.0, 0.0, 1.0)
    grey = _cmyk_col(0.0, 0.0, 0.0, 0.65)
    accent = _cmyk_col(0.0, 0.22, 0.84, 0.11)
    card = _cmyk_col(0.0, 0.02, 0.05, 0.02)
    mm = MM

    def Y(y):
        return (ph - y) * mm

    for pi, page in enumerate(pages):
        c.setFillColor(_cmyk_col(0, 0, 0, 0))
        c.rect(0, 0, pw * mm, ph * mm, stroke=0, fill=1)
        for p in page:
            f = p["face"]
            tabs = p["tabs"]
            fx, fy = p["page_x"], p["page_y"]
            tl, tt = tabs.get("left", 0.0), tabs.get("top", 0.0)
            art_x, art_y = fx + tl, fy + tt
            # artwork crop
            if f.art and f.art in panel_images:
                src = panel_images[f.art]
                sw, sh = src.size
                x0 = int(round((p["x"] - f.x) / f.w * sw))
                y0 = int(round((p["y"] - f.y) / f.h * sh))
                x1 = int(round((p["x"] - f.x + p["w"]) / f.w * sw))
                y1 = int(round((p["y"] - f.y + p["h"]) / f.h * sh))
                crop = src.crop((max(0, x0), max(0, y0), min(sw, x1), min(sh, y1)))
                c.drawImage(ImageReader(to_cmyk(crop, icc_profile) if panel_images.get("_cmyk", True) else crop),
                            art_x * mm, Y(art_y + p["h"]), width=p["w"] * mm, height=p["h"] * mm)
            else:
                c.setFillColor(card if f.kind in ("panel", "flap", "hem") else accent)
                c.rect(art_x * mm, Y(art_y + p["h"]), p["w"] * mm, p["h"] * mm, stroke=0, fill=1)
            # glue tabs
            for side, wtab in tabs.items():
                if not wtab:
                    continue
                if side == "left":
                    rx, ry, rw, rh = fx, art_y, wtab, p["h"]
                    fold_pts = ((art_x, art_y), (art_x, art_y + p["h"]))
                elif side == "right":
                    rx, ry, rw, rh = art_x + p["w"], art_y, wtab, p["h"]
                    fold_pts = ((art_x + p["w"], art_y), (art_x + p["w"], art_y + p["h"]))
                elif side == "top":
                    rx, ry, rw, rh = art_x, fy, p["w"], wtab
                    fold_pts = ((art_x, art_y), (art_x + p["w"], art_y))
                else:
                    rx, ry, rw, rh = art_x, art_y + p["h"], p["w"], wtab
                    fold_pts = ((art_x, art_y + p["h"]), (art_x + p["w"], art_y + p["h"]))
                c.setFillColor(glue_fill)
                c.setStrokeColor(cut)
                c.setLineWidth(0.25)
                c.setDash([])
                c.rect(rx * mm, Y(ry + rh), rw * mm, rh * mm, stroke=1, fill=1)
                c.setStrokeColor(fold)
                c.setDash([1.5, 1.0])
                c.line(fold_pts[0][0] * mm, Y(fold_pts[0][1]), fold_pts[1][0] * mm, Y(fold_pts[1][1]))
                c.setDash([])
                if labels and min(rw, rh) > 5:
                    c.setFillColor(grey)
                    c.setFont("Helvetica", 6)
                    c.saveState()
                    c.translate((rx + rw / 2) * mm, Y(ry + rh / 2))
                    if rh > rw:
                        c.rotate(90)
                    c.drawCentredString(0, -2, "GLUE")
                    c.restoreState()
            # cut outline around the face and its tabs (simple rect around footprint)
            c.setStrokeColor(cut)
            c.setLineWidth(0.25)
            c.setDash([])
            c.rect(fx * mm, Y(fy + p["foot_h"]), p["foot_w"] * mm, p["foot_h"] * mm, stroke=1, fill=0)
            # fold outline around the art piece itself
            c.setStrokeColor(fold)
            c.setLineWidth(0.2)
            c.setDash([1.5, 1.0])
            c.rect(art_x * mm, Y(art_y + p["h"]), p["w"] * mm, p["h"] * mm, stroke=1, fill=0)
            c.setDash([])
            if labels:
                c.setFillColor(black)
                c.setFont("Helvetica-Bold", 7)
                lab = p["label"]
                c.drawString(art_x * mm + 2, Y(art_y) - 6, f"{lab}  ({p['w']:.0f}x{p['h']:.0f} mm)")
        # page furniture: title, scale bar 50 mm, crop corners
        c.setFillColor(black)
        c.setFont("Helvetica-Bold", 9)
        c.drawString(plan["margin_mm"] * mm, Y(4.0), f"{title}  -  sheet {pi + 1}/{len(pages)}  "
                     "-  print at 100% (actual size)")
        c.setStrokeColor(black)
        c.setLineWidth(0.5)
        sx = plan["margin_mm"] * mm
        sy = Y(plan["margin_mm"] / 2 + 1.5)
        c.line(sx, sy, sx + 50 * mm, sy)
        c.line(sx, sy - 3, sx, sy + 3)
        c.line(sx + 50 * mm, sy - 3, sx + 50 * mm, sy + 3)
        c.setFont("Helvetica", 6)
        c.drawString(sx + 50 * mm + 2 * mm, sy - 2, "50 mm")
        c.setStrokeColor(grey)
        c.setLineWidth(0.2)
        for mx, my in ((5, 5), (pw - 5, 5), (5, ph - 5), (pw - 5, ph - 5)):
            c.line(mx * mm - 3 * mm, Y(my), mx * mm + 3 * mm, Y(my))
            c.line(mx * mm, Y(my) - 3 * mm, mx * mm, Y(my) + 3 * mm)
        c.showPage()
    c.save()
    return str(path)
