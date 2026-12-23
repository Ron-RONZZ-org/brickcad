"""A small 2-D page scene with two renderers: Pillow (PNG previews) and ReportLab (CMYK print PDF).

Everything is laid out in pixels on a page of `dpi` dots per inch. Vector operations (rectangles,
text, lines) stay vector in the PDF; raster images (the model render, photos, procedural backgrounds)
are embedded at the page's resolution, converted to CMYK for print. Text fitting is shared, so the
Pillow preview and the PDF place the same lines at the same places.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import stickers as _stk


def mm_to_px(mm: float, dpi: int) -> int:
    return max(1, int(round(float(mm) / 25.4 * dpi)))


def px_to_mm(px: float, dpi: int) -> float:
    return float(px) * 25.4 / dpi


def _cmyk(rgb, alpha=1.0):
    r, g, b = (max(0.0, min(1.0, float(v) / 255.0)) for v in tuple(rgb)[:3])
    k = 1.0 - max(r, g, b)
    if k >= 0.999:
        return (0.0, 0.0, 0.0, 1.0)
    inv = 1.0 - k
    return ((1.0 - r - k) / inv, (1.0 - g - k) / inv, (1.0 - b - k) / inv, k)


def to_cmyk(img, icc_profile=None):
    """A PIL image as CMYK (generic conversion, or through an ICC profile when given)."""
    from PIL import Image, ImageCms
    if img.mode in ("RGBA", "LA"):
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img.convert("RGBA"))
    if img.mode != "RGB":
        img = img.convert("RGB")
    if icc_profile:
        try:
            srgb = ImageCms.createProfile("sRGB")
            dst = ImageCms.getOpenProfile(str(icc_profile))
            return ImageCms.profileToProfile(img, srgb, dst, outputMode="CMYK")
        except Exception as e:
            raise ValueError(f"could not convert to CMYK with ICC profile {icc_profile}: {e}") from e
    return img.convert("CMYK")


def _font_index(font) -> int:
    return int(getattr(font, "index", 0) or 0)


@dataclass
class TextLayout:
    lines: list          # [(text, draw_x, top_y, baseline_y, width)]
    path: str
    index: int
    px: int
    letter_px: float
    height: float


def _measure_layout(lines, box, kind, bold, align, size=None, spacing=0.04):
    """Shared fitting: lines, box (x,y,w,h), size = requested letter height px, spacing = line gap."""
    from PIL import Image, ImageDraw
    from .stickers import _font_at, _size_for, MIN_PX
    x, y, w, h = box
    lines = [str(ln) for ln in lines] or [""]
    text = "".join(lines)
    draw = ImageDraw.Draw(Image.new("L", (1, 1)))

    def measure(px):
        font, path, _miss = _font_at(text, kind, bold, px)
        boxes = [draw.textbbox((0, 0), ln or " ", font=font) for ln in lines]
        lw = max((b[2] - b[0] for b in boxes), default=1)
        asc, desc = font.getmetrics() if hasattr(font, "getmetrics") else (px, px // 4)
        lh = asc + desc
        th = lh * len(lines) + int(lh * spacing) * max(0, len(lines) - 1)
        return font, path, boxes, lw, lh, th

    target_px = None
    if size:
        target_px = _size_for(text, kind, bold, float(size))

    def ink(m_):
        font, _path, boxes, _lw, lh, th = m_
        tops, feet = [], []
        for i_, b_ in enumerate(boxes):
            if b_[3] > b_[1]:
                tops.append(i_ * lh * (1 + spacing) + b_[1])
                feet.append(i_ * lh * (1 + spacing) + b_[3])
        return (min(tops), max(feet)) if tops else (0.0, float(th))

    def fits(m_):
        if target_px:
            t0, t1 = ink(m_)
            return m_[3] <= w + 1 and t1 - t0 <= h + 1
        return m_[3] <= w and m_[5] <= h

    if target_px:
        base = max(int(target_px), MIN_PX)
        m = measure(base)
        if fits(m):
            best, lo, px = m, base, base
        else:
            best = None
            lo, hi = MIN_PX, base
            while lo < hi:
                mid = (lo + hi + 1) // 2
                mm_ = measure(mid)
                if fits(mm_):
                    lo, best = mid, mm_
                else:
                    hi = mid - 1
            if best is None:
                best = measure(MIN_PX)
                lo = MIN_PX
            px = lo
    else:
        lo, best, px = MIN_PX, None, MIN_PX
        hi = int(max(h, MIN_PX))
        # first ensure lo fits (else use lo anyway)
        mlo = measure(lo)
        if fits(mlo):
            best = mlo
        while lo < hi:
            mid = (lo + hi + 1) // 2
            mm_ = measure(mid)
            if fits(mm_):
                lo, best, px = mid, mm_, mid
            else:
                hi = mid - 1
        if best is None:
            best = measure(lo)
            px = lo
    font, path, boxes, lw, lh, th = best
    if target_px:
        t0, t1 = ink(best)
        ty = y + (h - (t1 - t0)) / 2 - t0
    else:
        ty = y + (h - th) / 2
    asc = font.getmetrics()[0] if hasattr(font, "getmetrics") else int(px * 0.8)
    out_lines = []
    for ln, b_ in zip(lines, boxes):
        tw = b_[2] - b_[0]
        tx = x + (w - tw) / 2 if align == "center" else (x + w - tw if align == "right" else x)
        draw_x = tx - b_[0]
        out_lines.append((ln, draw_x, ty, ty + asc, tw))
        ty += lh * (1 + spacing)
    return TextLayout(lines=out_lines, path=path, index=_font_index(font), px=px,
                      letter_px=_stk._letter_px(text, kind, bold, px), height=th)


class Scene:
    """A raster base image plus vector operations, in page pixels at `dpi`."""

    def __init__(self, width_px: int, height_px: int, dpi: int = 300, base=None):
        self.W, self.H, self.dpi = int(width_px), int(height_px), int(dpi)
        self.base = base
        self.ops = []

    # ---- build ---------------------------------------------------------
    def image(self, img, x, y, w=None, h=None, opacity=1.0):
        self.ops.append(("image", img, float(x), float(y),
                         float(w if w is not None else img.width),
                         float(h if h is not None else img.height), float(opacity)))

    def rect(self, x, y, w, h, fill=None, outline=None, width=0.0, radius=0.0, opacity=1.0):
        self.ops.append(("rect", float(x), float(y), float(w), float(h), fill, outline, float(width),
                         float(radius), float(opacity)))

    def line(self, x0, y0, x1, y1, colour=(0, 0, 0), width=1.0, dash=None, opacity=1.0):
        self.ops.append(("line", float(x0), float(y0), float(x1), float(y1), colour, float(width), dash or [],
                         float(opacity)))

    def text(self, lines, box, kind="sans", bold=True, align="center", colour=(0, 0, 0), size=None,
             spacing=0.04, opacity=1.0):
        if isinstance(lines, str):
            lines = [lines]
        layout = _measure_layout(lines, box, kind, bold, align, size=size, spacing=spacing)
        self.ops.append(("text", layout, tuple(colour), float(opacity)))
        return layout

    # ---- Pillow preview -------------------------------------------------
    def render_pillow(self):
        from PIL import Image, ImageDraw, ImageFont
        import os as _os
        if self.base is not None:
            im = self.base.convert("RGBA")
            if im.size != (self.W, self.H):
                im = im.resize((self.W, self.H), Image.LANCZOS)
        else:
            im = Image.new("RGBA", (self.W, self.H), (255, 255, 255, 255))
        for op in self.ops:
            kind = op[0]
            if kind == "image":
                _, img, x, y, w, h, opacity = op
                pat = img.convert("RGBA")
                if pat.size != (max(1, int(round(w))), max(1, int(round(h)))):
                    pat = pat.resize((max(1, int(round(w))), max(1, int(round(h)))), Image.LANCZOS)
                if opacity < 1.0:
                    a = pat.getchannel("A").point(lambda v: int(v * opacity))
                    pat.putalpha(a)
                im.alpha_composite(pat, (int(round(x)), int(round(y))))
            elif kind == "rect":
                _, x, y, w, h, fill, outline, width, radius, opacity = op
                if opacity >= 1.0:
                    d = ImageDraw.Draw(im)
                    box = [x, y, x + w, y + h]
                    f = tuple(fill) + (255,) if fill is not None else None
                    o = tuple(outline) + (255,) if outline is not None else None
                    if radius > 0:
                        d.rounded_rectangle(box, radius, fill=f, outline=o, width=int(round(width)) if outline else 0)
                    else:
                        d.rectangle(box, fill=f, outline=o, width=int(round(width)) if outline else 0)
                else:
                    layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
                    d = ImageDraw.Draw(layer)
                    box = [x, y, x + w, y + h]
                    f = tuple(fill) + (int(round(255 * opacity)),) if fill is not None else None
                    o = tuple(outline) + (int(round(255 * opacity)),) if outline is not None else None
                    if radius > 0:
                        d.rounded_rectangle(box, radius, fill=f, outline=o, width=int(round(width)) if outline else 0)
                    else:
                        d.rectangle(box, fill=f, outline=o, width=int(round(width)) if outline else 0)
                    im = Image.alpha_composite(im, layer)
            elif kind == "line":
                _, x0, y0, x1, y1, colour, width, dash, opacity = op
                target = im if opacity >= 1.0 else Image.new("RGBA", im.size, (0, 0, 0, 0))
                d = ImageDraw.Draw(target)
                c = tuple(colour) + (int(round(255 * opacity)),)
                if dash:
                    _dashed_line(d, x0, y0, x1, y1, c, max(1, int(round(width))), dash)
                else:
                    d.line([x0, y0, x1, y1], fill=c, width=max(1, int(round(width))))
                if opacity < 1.0:
                    im = Image.alpha_composite(im, target)
            elif kind == "text":
                _, layout, colour, opacity = op
                if _os.path.isfile(layout.path):
                    font = ImageFont.truetype(layout.path, layout.px, index=layout.index)
                else:
                    try:
                        font = ImageFont.load_default(size=layout.px)
                    except TypeError:
                        font = ImageFont.load_default()
                d = ImageDraw.Draw(im)
                c = tuple(colour) + (int(round(255 * opacity)),)
                for ln, dx, top, _base, _w in layout.lines:
                    if ln:
                        d.text((dx, top), ln, font=font, fill=c)
        return im.convert("RGB")

    # ---- ReportLab PDF --------------------------------------------------
    def draw_on_pdf(self, c, ox=0.0, oy=0.0, cmyk=True, icc_profile=None, _fonts=None):
        """Draw the scene on a ReportLab canvas at (ox, oy) page points (top-left origin page)."""
        from reportlab.lib.utils import ImageReader
        from reportlab.lib.colors import CMYKColor
        from reportlab.pdfbase.pdfmetrics import stringWidth  # noqa: F401 (kept for reference)

        scale = 72.0 / self.dpi
        Wpt, Hpt = self.W * scale, self.H * scale
        fonts = _fonts if _fonts is not None else {}
        _register_fonts = _pdf_register_fonts()

        def X(x):
            return ox + x * scale

        def Y(y):
            return oy + Hpt - y * scale

        def colour(rgb, alpha=1.0):
            if cmyk:
                cc, mm_, yy, kk = _cmyk(rgb)
                col = CMYKColor(cc, mm_, yy, kk)
            else:
                from reportlab.lib.colors import Color
                col = Color(rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0)
            if alpha < 1.0:
                col = col.clone(alpha=alpha)
            return col

        if self.base is not None:
            base = self.base
            if base.size != (self.W, self.H):
                base = base.resize((self.W, self.H))
            img = to_cmyk(base, icc_profile) if cmyk else base.convert("RGB")
            c.drawImage(ImageReader(img), X(0), Y(self.H), width=Wpt, height=Hpt)
        for op in self.ops:
            kind = op[0]
            if kind == "image":
                _, img_, x, y, w, h, opacity = op
                img_ = to_cmyk(img_, icc_profile) if cmyk else img_.convert("RGB")
                c.saveState()
                if opacity < 1.0:
                    c.setFillAlpha(opacity)
                c.drawImage(ImageReader(img_), X(x), Y(y + h), width=w * scale, height=h * scale, mask="auto")
                c.restoreState()
            elif kind == "rect":
                _, x, y, w, h, fill, outline, width, radius, opacity = op
                c.saveState()
                if opacity < 1.0:
                    c.setFillAlpha(opacity)
                    c.setStrokeAlpha(opacity)
                if fill is not None:
                    c.setFillColor(colour(fill))
                if outline is not None:
                    c.setStrokeColor(colour(outline))
                    c.setLineWidth(max(0.1, width * scale))
                if radius > 0:
                    c.roundRect(X(x), Y(y + h), w * scale, h * scale, radius * scale,
                                stroke=1 if outline is not None else 0, fill=1 if fill is not None else 0)
                else:
                    c.rect(X(x), Y(y + h), w * scale, h * scale,
                           stroke=1 if outline is not None else 0, fill=1 if fill is not None else 0)
                c.restoreState()
            elif kind == "line":
                _, x0, y0, x1, y1, col, width, dash, opacity = op
                c.saveState()
                if opacity < 1.0:
                    c.setStrokeAlpha(opacity)
                c.setStrokeColor(colour(col))
                c.setLineWidth(max(0.1, width * scale))
                if dash:
                    c.setDash([d * scale for d in dash], 0)
                c.line(X(x0), Y(y0), X(x1), Y(y1))
                c.restoreState()
            elif kind == "text":
                _, layout, col, opacity = op
                name = _register_fonts(layout.path, layout.index, fonts)
                c.saveState()
                if opacity < 1.0:
                    c.setFillAlpha(opacity)
                c.setFillColor(colour(col))
                c.setFont(name, layout.px * scale)
                for ln, _dx, _top, base, _w in layout.lines:
                    if ln:
                        c.drawString(X(_dx), Y(base), ln)
                c.restoreState()


def _dashed_line(draw, x0, y0, x1, y1, fill, width, dash):
    import math
    dx, dy = x1 - x0, y1 - y0
    dist = math.hypot(dx, dy)
    if dist <= 0:
        return
    ux, uy = dx / dist, dy / dist
    on, off = (dash + dash)[:2] if len(dash) == 1 else (dash[0], dash[1])
    pos = 0.0
    while pos < dist:
        end = min(dist, pos + on)
        draw.line([x0 + ux * pos, y0 + uy * pos, x0 + ux * end, y0 + uy * end], fill=fill, width=width)
        pos = end + off


def _pdf_register_fonts():
    cache = {}

    def register(path, index, fonts):
        key = (path, index)
        if key in fonts:
            return fonts[key]
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        name = f"bc{len(_pdf_register_fonts._names)}_{len(fonts)}"
        import os as _os
        try:
            if _os.path.isfile(path):
                pdfmetrics.registerFont(TTFont(name, path, subfontIndex=int(index or 0)))
            else:
                raise OSError("font file missing")
        except Exception:
            # some fonts (or indices) reportlab cannot open: try index 0, then Helvetica
            try:
                if _os.path.isfile(path):
                    pdfmetrics.registerFont(TTFont(name, path))
                else:
                    raise OSError("font file missing")
            except Exception:
                name = "Helvetica"
                fonts[key] = name
                return name
        fonts[key] = name
        _pdf_register_fonts._names.add(name)
        return name
    return register


_pdf_register_fonts._names = set()


def write_pdf(scenes, path, cmyk=True, icc_profile=None):
    """Write one page per Scene to a (CMYK) PDF."""
    from reportlab.pdfgen import canvas
    scenes = list(scenes)
    if not scenes:
        raise ValueError("write_pdf needs at least one page")
    fonts = {}
    first = scenes[0]
    c = canvas.Canvas(str(path), pagesize=(first.W * 72.0 / first.dpi, first.H * 72.0 / first.dpi))
    if cmyk:
        c.setTitle("brickcad print")
    for i, sc in enumerate(scenes):
        wpt, hpt = sc.W * 72.0 / sc.dpi, sc.H * 72.0 / sc.dpi
        if i:
            c.setPageSize((wpt, hpt))
        else:
            c.setPageSize((wpt, hpt))
        sc.draw_on_pdf(c, 0.0, 0.0, cmyk=cmyk, icc_profile=icc_profile, _fonts=fonts)
        c.showPage()
    c.save()
    return str(path)
