"""Custom text and graphic overlays for covers, boxes and bags (CUSTOM_TEXT / CUSTOM_GRAPHIC).

Default style matches the basic info printed on a box front: bold sans in the surface's palette
colour, with a local scrim when needed.  Any item may override position, alignment, size, font,
colour and background (none, scrim, plate, palette role or #RRGGBB).
"""
from __future__ import annotations

from . import properties as _properties
from .artkit import inherit_colour, read_image, resolve_asset, resolve_colour
from .layout2d import _measure_layout


def select(props: dict, surface: str, kind: str, override=None, panel: str | None = None) -> list:
    """Overlay items for a surface ('cover' or 'box'); override (if given) replaces the stored list."""
    field = "custom_text" if kind == "text" else "custom_graphic"
    raw = override if override is not None else (props or {}).get(field)
    items = _properties.clean_custom_list(field, raw) if raw else []
    if not items:
        return []
    out = []
    for it in items:
        where = it.get("where", "both")
        if where not in (surface, "both"):
            continue
        if surface == "box" and panel is not None and it.get("panel", "front") != panel:
            continue
        out.append(it)
    return out


def _anchor_box(item, panel_w, panel_h, default_x=0.06, default_y=0.86, size_frac=0.035):
    align = item.get("align", "left")
    x = float(item.get("x", default_x)) * panel_w
    y = float(item.get("y", default_y)) * panel_h
    letter = max(8.0, float(item.get("size", size_frac)) * panel_h)
    margin = 0.03 * panel_w
    if align == "left":
        avail = max(10.0, panel_w - x - margin)
    elif align == "right":
        avail = max(10.0, x - margin)
    else:
        avail = max(10.0, 2 * min(x - margin, panel_w - margin - x))
    box_w = avail
    box_h = max(letter * 1.8, 8)
    if align == "left":
        bx = x
    elif align == "right":
        bx = x - box_w
    else:
        bx = x - box_w / 2
    return (bx, y - box_h / 2, box_w, box_h), letter


def text_style(item, palette, panel_w, panel_h, base_size_frac=0.035, base_colour=None,
               default_x=0.06, default_y=0.86):
    """(layout, colour, background spec, background colour) for one CUSTOM_TEXT item."""
    box, letter = _anchor_box(item, panel_w, panel_h, default_x=default_x, default_y=default_y,
                              size_frac=float(item.get("size", base_size_frac))
                              if "size" in item else base_size_frac)
    colour = resolve_colour(item.get("color"), palette, default=base_colour or palette.title)
    bg_spec = item.get("background", "scrim")
    bg_rgb = None
    if bg_spec in ("none", None):
        bg_spec = "none"
    elif bg_spec == "scrim":
        bg_rgb = (0, 0, 0) if palette.dark else (255, 255, 255)
    elif bg_spec == "plate":
        bg_spec = "plate"
        bg_rgb = tuple(palette.accent)
        colour = inherit_colour(colour, bg_rgb)
    else:
        bg_rgb = resolve_colour(bg_spec, palette)
        bg_spec = "plate"
        colour = inherit_colour(colour, bg_rgb)
    layout = _measure_layout([item["text"]], box, item.get("font", "sans"), True, item.get("align", "left"),
                             size=letter)
    return layout, colour, bg_spec, bg_rgb


def _layout_bounds(layout):
    xs, ys = [], []
    for _ln, dx, top, base, w in layout.lines:
        xs.append(dx)
        xs.append(dx + w)
        ys.append(top)
        ys.append(base)
    x0, x1 = (min(xs), max(xs)) if xs else (0, 0)
    y0, y1 = (min(ys), max(ys)) if ys else (0, 0)
    # ink box: a line's top..baseline is a little short: pad to the font's letter height
    pad_y = layout.letter_px * 0.35
    return (x0, y0 - pad_y, x1, y1 + pad_y)


def add_text_to_scene(scene, item, palette, base_colour=None, panel_w=None, panel_h=None,
                      default_x=0.06, default_y=0.86):
    W = panel_w or scene.W
    H = panel_h or scene.H
    layout, colour, bg_spec, bg_rgb = text_style(item, palette, W, H, base_colour=base_colour,
                                                 default_x=default_x, default_y=default_y)
    x0, y0, x1, y1 = _layout_bounds(layout)
    padx = layout.letter_px * 0.5
    pady = layout.letter_px * 0.25
    if bg_spec == "scrim":
        alpha = 0.42 if palette.dark else 0.55
        scene.rect(x0 - padx, y0 - pady, (x1 - x0) + 2 * padx, (y1 - y0) + 2 * pady,
                   fill=bg_rgb, radius=max(4, layout.letter_px * 0.28), opacity=alpha)
    elif bg_spec == "plate" and bg_rgb is not None:
        scene.rect(x0 - padx, y0 - pady, (x1 - x0) + 2 * padx, (y1 - y0) + 2 * pady,
                   fill=bg_rgb, radius=max(4, layout.letter_px * 0.45), opacity=1.0)
    scene.ops.append(("text", layout, tuple(colour), 1.0))
    return layout


def add_text_to_pillow(img, item, palette, base_colour=None, default_x=0.06, default_y=0.90):
    """Draw one CUSTOM_TEXT overlay straight onto a PIL image (legacy Pillow path)."""
    from PIL import Image, ImageDraw, ImageFont
    W, H = img.size
    layout, colour, bg_spec, bg_rgb = text_style(item, palette, W, H, base_colour=base_colour,
                                                 default_x=default_x, default_y=default_y)
    x0, y0, x1, y1 = _layout_bounds(layout)
    padx = layout.letter_px * 0.5
    pady = layout.letter_px * 0.25
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    if bg_spec == "scrim":
        alpha = int(255 * (0.42 if palette.dark else 0.55))
        d.rounded_rectangle([x0 - padx, y0 - pady, x1 + padx, y1 + pady],
                            radius=max(4, layout.letter_px * 0.28), fill=tuple(bg_rgb) + (alpha,))
    elif bg_spec == "plate" and bg_rgb is not None:
        d.rounded_rectangle([x0 - padx, y0 - pady, x1 + padx, y1 + pady],
                            radius=max(4, layout.letter_px * 0.45), fill=tuple(bg_rgb) + (255,))
    font = ImageFont.truetype(layout.path, layout.px, index=layout.index)
    for ln, dx, top, _base, _w in layout.lines:
        d.text((dx, top), ln, font=font, fill=tuple(colour) + (255,))
    out = Image.alpha_composite(img.convert("RGBA"), layer)
    return out.convert(img.mode)


def graphic_place(item, panel_w, panel_h, default_size=0.18):
    align = item.get("align", "left")
    x = float(item.get("x", 0.06)) * panel_w
    y = float(item.get("y", 0.06)) * panel_h
    h = max(8.0, float(item.get("size", default_size)) * panel_h)
    return x, y, h, align


def paste_graphic_pillow(img, item, session, out_path, what="graphic"):
    """Composite one CUSTOM_GRAPHIC onto a PIL image; returns (img, placed info)."""
    from PIL import Image
    W, H = img.size
    path = resolve_asset(session, item["path"], out_path, what)
    x, y, h, align = graphic_place(item, W, H)
    # read at requested height (max box 60% of panel width)
    max_w = int(W * 0.6)
    im = read_image(path, max_w, max(1, int(h)), what)
    if align == "center":
        gx = x - im.width / 2
    elif align == "right":
        gx = x - im.width
    else:
        gx = x
    gy = y - im.height / 2 if item.get("y") is not None else y
    # (y is the top edge when not aligned through the anchor convention: keep top edge for graphics)
    gy = y
    opacity = float(item.get("opacity", 1.0))
    im = im.convert("RGBA")
    if opacity < 1.0:
        a = im.getchannel("A").point(lambda v: int(v * opacity))
        im.putalpha(a)
    out = img.convert("RGBA")
    out.alpha_composite(im, (int(round(gx)), int(round(gy))))
    return out.convert(img.mode), dict(graphic=str(path), x=round(gx, 1), y=round(gy, 1),
                                       size=[im.width, im.height])
