"""LEGO-style set box and gusseted paper bag artwork, print-ready nets, previews and tiling.

Front information is edge-anchored as on a real set box: logo and theme at the top left, age and set
number mid-left, title and piece count at the bottom left.  Panels are drawn as raster artwork with
vector text/badges, producing a CMYK print PDF, a vector dieline SVG/PDF, a 3-D box preview and
optional tiled A4 pages for home printers.
"""
from __future__ import annotations

from pathlib import Path

from . import backgrounds as _bg
from . import dielines as _dl
from . import overlays as _ov
from . import photo as _photo
from . import properties as _properties
from . import stickers as _stk
from .artkit import piece_count, read_image, resolve_asset, resolve_colour
from .packagingpreview import make_packaging_preview
from .sizing import box_size_mm, parse_size
from .layout2d import Scene, mm_to_px, px_to_mm, write_pdf

def _render_hero_alpha(session, model, size, lat, lon):
    """Transparent RGBA render of the model for compositing on box artwork."""
    from .render import View
    from .session import _renderer
    mname = session._model_name(model) if model else session.main
    insts, _ = session._instances_of(mname)
    try:
        mdl_ = session.models[mname]
        if getattr(mdl_, "strings", None) or getattr(mdl_, "belts", None):
            from . import motion, strings as _strings
            mech_, insts_m, owners_m, _, _ = motion.build(session, model)
            insts = list(insts) + _strings.segments(session, mech_, insts_m, owners_m, None, model)
            if getattr(mdl_, "belts", None):
                insts = list(insts) + motion.belt_rods(session, mech_, insts_m, None)
    except Exception:
        pass
    return _renderer(session).render(insts, session.doc().scope, None, size=size, view=View(lat, lon),
                                     alpha=True).convert("RGBA")


def _fit_into(img, box_w: int, box_h: int):
    from PIL import Image
    scale = min(box_w / max(img.width, 1), box_h / max(img.height, 1))
    w, h = max(1, round(img.width * scale)), max(1, round(img.height * scale))
    return img.resize((w, h), Image.LANCZOS)


def _paste_hero(base, hero_rgba, box, shadow=True):
    """Paste a transparent hero inside box (x,y,w,h), centred, with a soft drop shadow."""
    from PIL import Image, ImageDraw, ImageFilter
    x, y, w, h = [int(round(v)) for v in box]
    im = _fit_into(hero_rgba, w, h)
    px = x + (w - im.width) // 2
    py = y + (h - im.height) // 2
    if shadow:
        sh = Image.new("RGBA", base.size, (0, 0, 0, 0))
        alpha = im.getchannel("A").point(lambda v: int(v * 0.35))
        blk = Image.new("RGBA", im.size, (0, 0, 0, 255))
        blk.putalpha(alpha)
        sh.paste(blk, (px, py + max(2, im.height // 30)))
        sh = sh.filter(ImageFilter.GaussianBlur(max(2, im.height // 35)))
        base = Image.alpha_composite(base.convert("RGBA"), sh).convert(base.mode)
    out = base.convert("RGBA")
    out.alpha_composite(im, (px, py))
    return out.convert(base.mode), dict(x=px, y=py, size=[im.width, im.height])


def _panel_background(session, model, theme, photo_path, role, filter_raw, focus, size, palette_cache,
                      background_is_photo):
    if background_is_photo and photo_path is not None and role == "background":
        img, _flt = _photo.prepare_photo(photo_path, size, role, filter_raw, focus)
        if not palette_cache:
            palette = _photo.photo_palette(img)
        else:
            palette = palette_cache
        return img.convert("RGB"), palette, {"kind": "photo"}
    img, pal, info = _bg.render_background(theme, size, session, model)
    return img.convert("RGB"), (palette_cache or pal), info


def _panel_spec(key: str):
    """Text blocks for a panel: (text, box fractions, align, colour role, bold)."""
    if key == "front":
        return [
            ("title", [0.06, 0.80, 0.64, 0.075], "left", "title", True),
            ("age", [0.06, 0.43, 0.25, 0.075], "left", "title", True),
            ("setnum", [0.06, 0.515, 0.35, 0.06], "left", "title", True),
            ("pieces", [0.06, 0.89, 0.45, 0.052], "left", "title", True),
            ("theme", [0.26, 0.065, 0.50, 0.085], "left", "title", True),
        ]
    if key == "back":
        return [
            ("title", [0.06, 0.22, 0.70, 0.08], "left", "title", True),
            ("age", [0.06, 0.78, 0.25, 0.06], "left", "title", True),
            ("setnum", [0.06, 0.845, 0.35, 0.055], "left", "title", True),
            ("pieces", [0.06, 0.91, 0.45, 0.05], "left", "title", True),
        ]
    if key == "side":
        return [
            ("setnum", [0.10, 0.10, 0.80, 0.11], "left", "title", True),
            ("age", [0.10, 0.78, 0.50, 0.09], "left", "title", True),
            ("pieces", [0.10, 0.88, 0.80, 0.085], "left", "title", True),
        ]
    if key == "top":
        return [
            ("title", [0.20, 0.20, 0.70, 0.34], "center", "title", True),
            ("setnum", [0.20, 0.60, 0.70, 0.25], "center", "title", True),
        ]
    return []


def build_panel(session, model, key: str, w_mm: float, h_mm: float, dpi: int, props: dict,
                title_used: str, age_used: str, set_used: str, pieces_n, theme_used: str,
                logo_path: Path, logo_src: str, theme: str, photo_path, role, filter_raw, focus,
                lat: float, lon: float, custom_text, custom_graphic, out_path: Path,
                palette_cache=None, background_is_photo=False, pack_for=None):
    """One panel artwork (Scene); returns (scene, palette, readability, placed graphics)."""
    from PIL import Image, ImageDraw
    Wpx, Hpx = mm_to_px(w_mm, dpi), mm_to_px(h_mm, dpi)
    bg, palette, _info = _panel_background(session, model, theme, photo_path, role, filter_raw, focus,
                                           (Wpx, Hpx), palette_cache, background_is_photo)
    base = bg.convert("RGBA")

    # logo top-left (or centred on top panel)
    logo_im = read_image(logo_path, max(8, int(Wpx * 0.17)), max(8, int(Hpx * 0.13)), "logo")
    lx, ly = int(Wpx * 0.055), int(Hpx * 0.055)
    if key == "top":
        lx = int((Wpx - logo_im.width) / 2)
    if logo_src == "brand":
        mask = Image.new("L", logo_im.size, 0)
        ImageDraw.Draw(mask).rounded_rectangle([0, 0, logo_im.width - 1, logo_im.height - 1],
                                               radius=max(1, int(logo_im.height * 0.12)), fill=255)
        logo_im.putalpha(mask)
    base.alpha_composite(logo_im, (lx, ly))

    # hero render (transparent) or scene photo
    hero_info = None
    scene_img = None
    if role == "scene" and photo_path is not None:
        hb = _hero_box(key, Wpx, Hpx)
        try:
            scene_img, _f = _photo.prepare_photo(photo_path, (max(1, int(hb[2])), max(1, int(hb[3]))),
                                                 "scene", filter_raw, focus)
        except Exception:
            scene_img = None
    if scene_img is not None:
        base_rgb, hero_info = _paste_hero(base.convert("RGB"), scene_img.convert("RGBA"),
                                          _hero_box(key, Wpx, Hpx), shadow=True)
    else:
        hb = _hero_box(key, Wpx, Hpx)
        if hb is not None and hb[2] >= 4 and hb[3] >= 4:
            hero = _render_hero_alpha(session, model, (max(1, int(hb[2])), max(1, int(hb[3]))),
                                      float(lat), float(lon))
            base_rgb, hero_info = _paste_hero(base.convert("RGB"), hero, hb, shadow=True)
        else:
            base_rgb = base.convert("RGB")

    # custom graphics on this panel
    gfx_items = _ov.select(props, "box", "graphic", custom_graphic, panel=key)
    gfx_placed = []
    for it in gfx_items:
        base_rgb, info_g = _ov.paste_graphic_pillow(base_rgb, it, session, out_path, "graphic")
        gfx_placed.append(info_g)

    # information text blocks and readability veils
    texts = []
    if key == "front":
        if title_used:
            texts.append((title_used, "title"))
        if age_used:
            texts.append((age_used, "age"))
        if set_used:
            texts.append((set_used, "setnum"))
        if pieces_n is not None:
            texts.append((f"{pieces_n:,} pcs", "pieces"))
        if theme_used:
            texts.append((theme_used, "theme"))
    elif key == "back":
        if title_used:
            texts.append((title_used, "title"))
        if age_used:
            texts.append((age_used, "age"))
        if set_used:
            texts.append((set_used, "setnum"))
        if pieces_n is not None:
            texts.append((f"{pieces_n:,} pcs", "pieces"))
    elif key == "side":
        if set_used:
            texts.append((set_used, "setnum"))
        if age_used:
            texts.append((age_used, "age"))
        if pieces_n is not None:
            texts.append((f"{pieces_n:,} pcs", "pieces"))
    elif key == "top":
        if title_used:
            texts.append((title_used, "title"))
        if set_used:
            texts.append((set_used, "setnum"))

    spec = _panel_spec(key)
    boxes = {}
    for text, slot in texts:
        for s_text, box_f, align, role_c, bold in spec:
            if s_text == slot and slot not in boxes:
                boxes[slot] = (box_f, align, role_c, bold)
                break

    bands = []
    for slot, (box_f, align, role_c, bold) in boxes.items():
        bx, by, bw, bh = box_f
        bands.append({"name": f"{key}_{slot}", "box": (bx * Wpx, by * Hpx, (bx + bw) * Wpx, (by + bh) * Hpx),
                      "fg": resolve_colour(role_c, palette), "target": 4.5})
    if bands:
        base_rgb, readability = _photo.ensure_readability(base_rgb, bands, palette.dark)
    else:
        readability = {}

    scene = Scene(Wpx, Hpx, dpi=dpi, base=base_rgb)
    if logo_src == "brand":
        scene.rect(lx, ly, logo_im.width, logo_im.height, outline=palette.accent,
                   width=max(2, int(round(Wpx * 0.0012))), radius=max(1, int(logo_im.height * 0.12)))

    # vector text for each information block
    for text, slot in texts:
        if slot not in boxes:
            continue
        (bx, by, bw, bh), align, role_c, bold = boxes[slot]
        box_px = (bx * Wpx, by * Hpx, bw * Wpx, bh * Hpx)
        colour = resolve_colour(role_c, palette)
        letter = max(8.0, box_px[3] * 0.62)
        scene.text([text], box_px, kind="sans", bold=bold, align=align, colour=colour, size=letter, spacing=0.0)

    # custom text overlays on this panel
    txt_items = _ov.select(props, "box", "text", custom_text, panel=key)
    dy_ = {"front": 0.72, "back": 0.75, "side": 0.50, "top": 0.50}.get(key, 0.75)
    for it in txt_items:
        _ov.add_text_to_scene(scene, it, palette, base_colour=palette.title,
                              panel_w=Wpx, panel_h=Hpx, default_x=0.06, default_y=dy_)

    return scene, palette, readability, gfx_placed, hero_info, texts


def _hero_box(key: str, W: int, H: int):
    if key == "front":
        return (int(W * 0.22), int(H * 0.06), int(W * 0.76), int(H * 0.76))
    if key == "back":
        return (int(W * 0.30), int(H * 0.22), int(W * 0.66), int(H * 0.56))
    if key == "side":
        return None
    if key == "top":
        return None
    return None


def _place_scene_into(target: Scene, src: Scene, ox: float, oy: float):
    if src.base is not None:
        target.image(src.base, ox, oy, src.W, src.H)
    else:
        target.rect(ox, oy, src.W, src.H, fill=(255, 255, 255))
    for op in src.ops:
        if op[0] == "image":
            _, img, x, y, w, h, opacity = op
            target.ops.append(("image", img, x + ox, y + oy, w, h, opacity))
        elif op[0] == "rect":
            _, x, y, w, h, fill, outline, width, radius, opacity = op
            target.ops.append(("rect", x + ox, y + oy, w, h, fill, outline, width, radius, opacity))
        elif op[0] == "line":
            _, x0, y0, x1, y1, col, width, dash, opacity = op
            target.ops.append(("line", x0 + ox, y0 + oy, x1 + ox, y1 + oy, col, width, dash, opacity))
        elif op[0] == "text":
            _, layout, col, opacity = op
            from .layout2d import TextLayout
            lines = [(t, dx + ox, top + oy, base + oy, w) for t, dx, top, base, w in layout.lines]
            target.ops.append(("text", TextLayout(lines=lines, path=layout.path, index=layout.index,
                                                  px=layout.px, letter_px=layout.letter_px,
                                                  height=layout.height), col, opacity))


def _paper_mm(paper):
    if paper is None:
        return None
    if isinstance(paper, (tuple, list)) and len(paper) == 2:
        return float(paper[0]), float(paper[1])
    s = str(paper).strip().lower()
    known = {"a4": (210.0, 297.0), "a4-landscape": (297.0, 210.0), "a3": (297.0, 420.0),
             "letter": (215.9, 279.4), "legal": (215.9, 355.6)}
    if s in known:
        return known[s]
    raise ValueError(f"paper {paper!r}: use 'a4', 'a4-landscape', 'a3', 'letter', 'legal', or (w_mm, h_mm)")


def make_box(session, path=None, model=None, format: str = "box", size=None, dpi: int = 300,
             title=None, logo=None, intended_age=None, set_number=None, theme=None, pieces=None,
             background=None, photo=None, photo_role=None, photo_filter=None, focus=None,
             lat: float = 30.0, lon: float = 45.0, custom_text=None, custom_graphic=None,
             preview: bool = True, tile=None, tile_margin_mm: float = 10.0,
             tile_overlap_mm: float = _dl.GLUE_TAB_MM, labels: bool = True,
             pack_factor: float = 1.5, icc_profile=None) -> dict:
    """Draw a LEGO-style set box or gusseted paper bag: net PNG, CMYK art PDF, dieline PDF/SVG,
    3-D preview and optional tiled A4 print PDF.

    format: 'box' (straight tuck-end carton) or 'bag' (gusseted paper bag). size: (W,H,D) mm,
    'WxHxD', or None (piece-count tiers, clamped by the model's bounding box volume). The front
    carries logo/theme top-left, age and set number mid-left, title and piece count bottom-left.
    """
    import json
    fmt = str(format or "box").strip().lower()
    if fmt not in ("box", "bag"):
        raise ValueError(f"format {format!r}: use 'box' or 'bag'")
    out_path = Path(path) if path is not None else Path("box_net.png" if fmt == "box" else "bag_net.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stem = out_path.stem
    art_stem = stem[:-4] if stem.endswith("_net") else stem
    props = session.properties(model)
    title_src = "property"
    t_val = title if title is not None else props.get("title")
    if t_val is None or not str(t_val).strip():
        t_val = Path(str(session._model_name(model) if model else session.main)).stem.replace("_", " ") \
            or "LEGO model"
        title_src = "model"
    title_used = " ".join(str(t_val).split())
    logo_prop = logo if logo is not None else props.get("logo")
    if logo_prop is not None and str(logo_prop).strip():
        logo_path = resolve_asset(session, str(logo_prop), out_path, "logo")
        logo_src = "property"
    else:
        logo_path = Path(__file__).resolve().parent / "data" / "brand-wordmark.webp"
        if not logo_path.is_file():
            raise FileNotFoundError(f"the bundled brand wordmark is missing: {logo_path}")
        logo_src = "brand"
    a_raw = intended_age if intended_age is not None else props.get("intended_age")
    age_used = str(a_raw).strip() if a_raw is not None else ""
    n_raw = set_number if set_number is not None else props.get("set_number")
    set_used = str(n_raw).strip() if n_raw is not None else ""
    th_raw = theme if theme is not None else props.get("theme")
    theme_used = str(th_raw).strip() if th_raw is not None else ""
    pieces_n, pieces_src = piece_count(session, model, override=pieces, props=props)

    sizing = box_size_mm(session, model, pieces_n, size=size, box_size_prop=props.get("box_size"),
                         pack_factor=pack_factor, swap_wh=(fmt == "bag"))
    W_mm, H_mm, D_mm = sizing["size_mm"]

    photo_raw = None
    if photo is not None:
        if str(photo).strip():
            photo_raw = str(photo).strip()
    elif props.get("photo"):
        photo_raw = str(props["photo"]).strip()
    role_raw = photo_role if photo_role is not None else props.get("photo_role")
    role = str(role_raw).strip().lower() if role_raw else "background"
    filter_raw = photo_filter if photo_filter is not None else props.get("photo_filter")
    theme_raw = background if background is not None else props.get("background")
    bg_theme = str(theme_raw).strip().lower() if theme_raw is not None else "navy"
    if not bg_theme:
        bg_theme = "navy"
    photo_path = None
    used_filter = None
    background_is_photo = False
    if photo_raw:
        if role not in _photo.ROLES:
            raise ValueError(f"photo role {role!r}: use 'background' or 'scene'")
        photo_path = resolve_asset(session, photo_raw, out_path, "photo")
        if role == "background":
            background_is_photo = True

    # net and panel artwork
    net = _dl.box_net(W_mm, H_mm, D_mm) if fmt == "box" else _dl.bag_net(W_mm, H_mm, D_mm)
    palette = None
    scene_by_key = {}
    readability = {}
    gfx_placed = {}
    for key in ("front", "back", "side", "top"):
        if not any(f.art == key for f in net.faces):
            continue
        if key == "front":
            w_mm, h_mm = W_mm, H_mm
        elif key == "back":
            w_mm, h_mm = W_mm, H_mm
        elif key == "side":
            w_mm, h_mm = D_mm, H_mm
        else:
            w_mm, h_mm = W_mm, D_mm
        sc, pal, rd, gfx, hero_info, texts = build_panel(
            session, model, key, w_mm, h_mm, dpi, props, title_used, age_used, set_used, pieces_n,
            theme_used, logo_path, logo_src, bg_theme, photo_path, role, filter_raw, focus,
            lat, lon, custom_text, custom_graphic, out_path, palette_cache=None,
            background_is_photo=background_is_photo)
        if palette is None:
            palette = pal
        scene_by_key[key] = sc
        readability[key] = rd
        if gfx:
            gfx_placed[key] = gfx
    if palette is None:
        _, palette, _ = _bg.render_background(bg_theme, (64, 64), session, model)

    # full net: place panel artwork into the net page
    net_W = mm_to_px(net.width_mm, dpi)
    net_H = mm_to_px(net.height_mm, dpi)
    net_scene = Scene(net_W, net_H, dpi=dpi, base=None)
    net_scene.rect(0, 0, net_W, net_H, fill=(255, 255, 255))
    for f in net.faces:
        fx, fy = mm_to_px(f.x, dpi), mm_to_px(f.y, dpi)
        fw, fh = mm_to_px(f.w, dpi), mm_to_px(f.h, dpi)
        if f.art and f.art in scene_by_key:
            _place_scene_into(net_scene, scene_by_key[f.art], fx, fy)
        else:
            fill = palette.card if f.kind in ("panel", "flap", "hem") else palette.accent
            net_scene.rect(fx, fy, fw, fh, fill=fill, opacity=1.0)
            if labels and min(fw, fh) > 24:
                lh_ = max(10, min(int(fh * 0.35), 28))
                lw_ = max(8, fw - 8)
                net_scene.text([f.label], (fx + 4, fy + (fh - lh_) / 2, lw_, lh_),
                               kind="sans", bold=True, align="center",
                               colour=palette.badge_text if f.kind in ("flap", "hem") else palette.title,
                               size=max(7, lh_ * 0.62), spacing=0.0)

    net_png = out_path
    net_scene.render_pillow().save(net_png, "PNG", dpi=(int(dpi), int(dpi)))

    art_pdf = out_path.parent / f"{art_stem}_art_cmyk.pdf"
    write_pdf([net_scene], art_pdf, cmyk=True, icc_profile=icc_profile)

    dieline_pdf_path = out_path.parent / f"{art_stem}_dieline.pdf"
    dieline_svg_path = out_path.parent / f"{art_stem}_dieline.svg"
    _dl.dieline_pdf(net, dieline_pdf_path, labels=labels, icc_profile=icc_profile)
    _dl.dieline_svg(net, dieline_svg_path, labels=labels)

    preview_path = None
    preview_warnings = []
    if preview and "front" in scene_by_key:
        front_img = scene_by_key["front"].render_pillow()
        side_img = scene_by_key.get("side")
        side_img = side_img.render_pillow() if side_img else front_img
        top_img = None
        if fmt == "box":
            top_scene = scene_by_key.get("top")
            top_img = top_scene.render_pillow() if top_scene else None
        hem_mm = next((f.h for f in net.faces if f.id.endswith("_hem")), None)
        bottom_mm = next((f.h for f in net.faces if f.id.endswith("_bottom")), None)
        preview_path = out_path.parent / f"{art_stem}_preview.png"
        prev = make_packaging_preview(front_img, side_img, W_mm, H_mm, D_mm, preview_path,
                                      mode=fmt, top=top_img, hem_mm=hem_mm, bottom_mm=bottom_mm,
                                      palette=palette)
        preview_path = Path(prev["path"])
        preview_warnings = list(prev.get("warnings", []))

    tiles_path = None
    tile_info = None
    if tile:
        paper = _paper_mm(tile)
        plan = _dl.plan_tiles(net, paper_mm=paper, margin_mm=float(tile_margin_mm),
                              glue_mm=float(tile_overlap_mm))
        panel_images = {k: sc.render_pillow() for k, sc in scene_by_key.items()}
        tiles_path = out_path.parent / f"{art_stem}_tiles_{str(tile).lower().replace(' ', '') if isinstance(tile, str) else f'{int(paper[0])}x{int(paper[1])}'}.pdf"
        _dl.tiled_pdf(plan, panel_images, net, tiles_path, palette=palette, labels=labels,
                      title=title_used, dpi=dpi, icc_profile=icc_profile)
        tile_info = dict(paper_mm=paper, sheets=len(plan["pages"]),
                         faces=sum(len(pg) for pg in plan["pages"]),
                         split_faces=sum(1 for pg in plan["pages"] for p in pg if "[" in p["label"]))

    res = dict(path=str(net_png), format=fmt, size_mm=[W_mm, H_mm, D_mm], size_source=sizing["source"],
               clamped_by_model=sizing["clamped"], model_bbox_mm=sizing["model_bbox_mm"],
               warnings=list(sizing["warnings"]) + preview_warnings, fits_model=sizing["fits_model"], dpi=int(dpi),
               title=title_used, title_source=title_src, logo=str(logo_path), logo_source=logo_src,
               theme=theme_used or None, background=bg_theme if not background_is_photo else None,
               background_source="photo" if background_is_photo else "theme",
               photo=str(photo_path) if photo_path is not None else None,
               palette=palette.as_dict(), readability=readability,
               art_pdf=str(art_pdf), dieline_pdf=str(dieline_pdf_path), dieline_svg=str(dieline_svg_path),
               net_mm=[net.width_mm, net.height_mm], faces=len(net.faces))
    if preview_path is not None:
        res["preview"] = str(preview_path)
    if tiles_path is not None:
        res["tiles"] = str(tiles_path)
        res["tile_info"] = tile_info
    if age_used:
        res["intended_age"] = age_used
    if set_used:
        res["set_number"] = set_used
    if pieces_n is not None:
        res["pieces"] = pieces_n
    res["pieces_source"] = pieces_src
    if gfx_placed:
        res["custom_graphic"] = gfx_placed
    res["properties"] = props
    return res
