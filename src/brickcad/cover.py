"""LEGO-style box covers for a finished model: title, custom logo, intended age and set number.

The details come from the model's design-document properties (`0 !BRICKCAD
TITLE|LOGO|AGE|SETNUM|PHOTO|BACKGROUND|PHOTOROLE|PHOTOFILTER` lines, managed with Session.properties /
set_properties); anything omitted falls back to the model's name (title), the bundled brickcad wordmark
(logo) or the brand navy background. The page background is a generated theme (backgrounds.THEMES), a
bundled CC0 photo theme (`photo:<name>`), a gradient tinted from the model's part colours (`auto`), or a
photo (`PHOTO`) in one of two roles: `background` (the photo fills the page behind the layout, optionally
simplified by a filter) or `scene` (a photo of the finished build in its real setting replaces the rendered
model in the card). An A4 portrait page at 300 DPI is drawn in the theme's palette, with the model on a
cream card and the age and set-number badges below it. Logos and photos are PNG, JPEG or WebP (Pillow) or
SVG (rasterised with rsvg-convert).
"""
from __future__ import annotations

import io
import shutil
import subprocess
from pathlib import Path

from . import stickers as _stk

BASE_W, BASE_H = 2480, 3508                 # A4 at 300 DPI
PAGE_MM = {"a4": (210.0, 297.0), "a5": (148.0, 210.0), "letter": (215.9, 279.4)}
NAVY = (29, 58, 112)                        # brand/logo.py
NAVY2 = (22, 46, 92)
YELLOW = (255, 198, 41)
GOLD = (216, 146, 10)
LIGHT = (157, 180, 216)
CARD = (252, 248, 240)
CARD_F = tuple(v / 255.0 for v in CARD)


def _page_px(page, dpi) -> tuple[int, int]:
    try:
        dpi = int(dpi)
    except (TypeError, ValueError):
        raise ValueError(f"dpi must be a positive number, not {dpi!r}")
    if dpi < 24:
        raise ValueError(f"dpi {dpi} is too small for a cover (24 at least)")
    if isinstance(page, (tuple, list)) and len(page) == 2:
        w_mm, h_mm = float(page[0]), float(page[1])
    elif isinstance(page, str) and page.strip().lower() in PAGE_MM:
        w_mm, h_mm = PAGE_MM[page.strip().lower()]
    else:
        raise ValueError(f"page {page!r}: 'a4', 'a5', 'letter', or a (width_mm, height_mm) pair")
    if w_mm <= 0 or h_mm <= 0:
        raise ValueError(f"page size {page!r} must be positive")
    return max(1, round(w_mm / 25.4 * dpi)), max(1, round(h_mm / 25.4 * dpi))


def _title_lines(text: str, max_lines: int = 3) -> list[str]:
    """Break a title into balanced lines on word boundaries (one line where it is short enough)."""
    text = " ".join(str(text).split())
    words = text.split()
    if not words:
        return [""]
    if len(words) == 1 or len(text) <= 26:
        return [text]
    k = 2 if len(text) <= 52 else max_lines
    k = min(k, len(words))
    if k <= 1:
        return [text]

    def cost(ws):
        return len(" ".join(ws))

    best = {1: [(cost(words[i:]), [" ".join(words[i:])]) for i in range(len(words))]}
    for n in range(2, k + 1):
        row = {}
        for i in range(len(words) - n + 1):
            options = []
            for j in range(i + 1, len(words) - n + 2):
                prev_cost, prev_lines = best[n - 1][j] if n - 1 in best else (None, None)
                if prev_cost is None:
                    continue
                options.append((max(prev_cost, cost(words[i:j])), [(" ".join(words[i:j]))] + prev_lines))
            row[i] = min(options)
        best[n] = row
    return best[k][0][1]


def _asset_bases(session, out_path: Path) -> list[Path]:
    bases = []
    for p in (getattr(session, "source", None), getattr(session, "path", None)):
        if p:
            try:
                bases.append(Path(p).resolve().parent)
            except OSError:
                pass
    for d in getattr(session, "dirs", None) or []:
        try:
            bases.append(Path(d).resolve())
        except OSError:
            pass
    if out_path is not None:
        try:
            bases.append(out_path.resolve().parent)
        except OSError:
            pass
    bases.append(Path.cwd())
    seen, out = set(), []
    for b in bases:
        if str(b) not in seen:
            seen.add(str(b))
            out.append(b)
    return out


def _resolve_asset(session, value: str, out_path: Path, what: str = "logo") -> Path:
    p = Path(str(value)).expanduser()
    if p.is_absolute():
        if p.is_file():
            return p
        raise FileNotFoundError(f"no {what} file {p}")
    tried = []
    for base in _asset_bases(session, out_path):
        cand = (base / p)
        tried.append(str(cand))
        if cand.is_file():
            return cand.resolve()
    raise FileNotFoundError(f"no {what} file {value!r}; looked in: " + ", ".join(tried[:6]))


def _fit_contain(im, max_w: int, max_h: int):
    from PIL import Image
    if max_w < 1 or max_h < 1:
        raise ValueError("logo box is too small")
    scale = min(max_w / max(im.width, 1), max_h / max(im.height, 1))
    if abs(scale - 1.0) < 1e-6:
        return im
    w = max(1, round(im.width * scale))
    h = max(1, round(im.height * scale))
    return im.resize((w, h), Image.LANCZOS)


def _read_logo(path: Path, max_w: int, max_h: int):
    """Load a logo as RGBA at most max_w x max_h, preserving aspect: SVG via rsvg-convert, else Pillow."""
    from PIL import Image
    suffix = path.suffix.lower()
    if suffix in (".svg", ".svgz"):
        exe = shutil.which("rsvg-convert")
        if not exe:
            raise ValueError(f"an SVG logo ({path}) needs rsvg-convert (librsvg2-bin) on the PATH; "
                             f"save the logo as PNG, JPEG or WebP instead")
        try:
            r = subprocess.run([exe, "-f", "png", "-w", str(int(max_w)), "-h", str(int(max_h)), "-a", str(path)],
                               capture_output=True, timeout=60)
        except (OSError, subprocess.SubprocessError) as e:
            raise ValueError(f"could not run rsvg-convert for {path}: {e}") from e
        if r.returncode != 0 or not r.stdout:
            err = r.stderr.decode("utf-8", "replace").strip()[:300]
            raise ValueError(f"could not render SVG logo {path}: {err or 'rsvg-convert produced no image'}")
        try:
            im = Image.open(io.BytesIO(r.stdout)).convert("RGBA")
            im.load()
        except (OSError, ValueError) as e:
            raise ValueError(f"rsvg-convert did not produce a readable PNG for {path}: {e}") from e
        return _fit_contain(im, max_w, max_h)
    if not path.is_file():
        raise FileNotFoundError(f"no logo file {path}")
    try:
        src = Image.open(path)
        src.load()
        im = src.convert("RGBA")
    except (OSError, ValueError) as e:
        raise ValueError(f"logo {path}: not a picture Pillow can read ({e}); use PNG, JPEG, WebP or SVG") from e
    return _fit_contain(im, max_w, max_h)


def _render_hero(session, model, size, lat, lon):
    """The model on the cream card, as a PIL RGB image."""
    from .render import View
    from .session import _renderer
    mname = session._model_name(model) if model else session.main
    insts, _ = session._instances_of(mname)
    try:
        mdl_ = session.models[mname]
        if getattr(mdl_, "strings", None):
            from . import motion, strings as _strings
            mech_, insts_m, owners_m, _, _ = motion.build(session, model)
            insts = list(insts) + _strings.segments(session, mech_, insts_m, owners_m, None, model)
        if getattr(mdl_, "belts", None):
            from . import motion
            mech_, insts_m, owners_m, _, _ = motion.build(session, model)
            insts = list(insts) + motion.belt_rods(session, mech_, insts_m, None)
    except Exception:
        pass
    im = _renderer(session).render(insts, session.doc().scope, None, size=size, view=View(lat, lon),
                                   background=CARD_F)
    return im.convert("RGB")


def _pill_width(draw, text: str, s: float, max_w: int) -> int:
    px = max(10, int(round(170 * s)))
    font, _, _ = _stk.font_for(text, "sans", True, px)
    b = draw.textbbox((0, 0), text, font=font)
    pad = int(round(64 * s))
    w = (b[2] - b[0]) + 2 * pad
    return int(max(int(round(360 * s)), min(max_w, w)))


def make_cover(session, path=None, model=None, title=None, logo=None, intended_age=None, set_number=None,
               dpi: int = 300, page="a4", lat: float = 30.0, lon: float = 45.0,
               background=None, photo=None, photo_role=None, photo_filter=None, focus=None) -> dict:
    """Draw the cover for a model: A4 portrait at 300 DPI by default (page/dpi configurable).

    title/logo/intended_age/set_number override the model's design-document properties (`0 !BRICKCAD
    TITLE|LOGO|AGE|SETNUM`); omitted (None) uses the property. An empty string hides the field (title
    falls back to the model name, logo to the bundled brickcad wordmark). `background` overrides the
    `BACKGROUND` property: a theme name (backgrounds.THEMES), `photo:<name>` (bundled CC0 photo) or
    `auto` (gradient tinted from the model's part colours). `photo` overrides `PHOTO` and is used by
    `photo_role` (`background`: the page backdrop, or `scene`: the finished build in the model card),
    filtered by `photo_filter` (background default `auto`, scene default `none`). `focus` picks the
    crop anchor: None (centre), `'auto'` or an (x, y) pair in 0..1. `path` is the PNG written.
    """
    from PIL import Image, ImageDraw, ImageFilter
    from . import backgrounds as _bg, photo as _photo
    out_path = Path(path) if path is not None else Path("cover.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    W, H = _page_px(page, dpi)
    s = W / BASE_W
    mname = session._model_name(model) if model else session.main
    props = session.properties(model)
    p = out_path

    title_src = "property"
    t_val = title if title is not None else props.get("title")
    if t_val is None or not str(t_val).strip():
        t_val = Path(str(mname)).stem.replace("_", " ") or "LEGO model"
        title_src = "model"
    title_used = " ".join(str(t_val).split())

    logo_prop = logo if logo is not None else props.get("logo")
    if logo_prop is not None and str(logo_prop).strip():
        logo_path = _resolve_asset(session, str(logo_prop), p, "logo")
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

    # layout geometry (also the boxes the readability veils are measured in)
    x0 = int(round(160 * s))
    x1 = W - x0
    logo_box_w = int(round(1960 * s))
    logo_box_h = int(round(650 * s))
    logo_top = int(round(160 * s))
    t_top = int(round(850 * s))
    t_h = int(round(270 * s))
    cap_top = int(round(1145 * s))
    cap_h = int(round(46 * s))
    c_top = int(round(1240 * s))
    c_bot = H - int(round(720 * s))
    c_rad = max(1, int(round(58 * s)))
    pad = max(2, int(34 * s))
    rw, rh = max(2, x1 - x0 - 2 * pad), max(2, c_bot - c_top - 2 * pad)
    badge_top = H - int(round(620 * s))
    badge_h = int(round(190 * s))
    cap_y = badge_top - int(round(66 * s))
    footer_y = H - int(round(230 * s))
    footer_h = int(round(64 * s))

    # background source: a photo (PHOTO / photo=) or a generated/bundled theme (BACKGROUND / background=)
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
    theme = str(theme_raw).strip().lower() if theme_raw is not None else "navy"
    if not theme:
        theme = "navy"

    scene_img = None
    photo_path = None
    used_filter = None
    auto_info = None
    readability = {}
    if photo_raw:
        if role not in _photo.ROLES:
            raise ValueError(f"photo role {role!r}: use 'background' or 'scene'")
        photo_path = _resolve_asset(session, photo_raw, p, "photo")
        if role == "background":
            base, used_filter = _photo.prepare_photo(photo_path, (W, H), role, filter_raw, focus)
            palette = _photo.photo_palette(base)
            source = "photo"
        else:
            scene_img, used_filter = _photo.prepare_photo(photo_path, (rw, rh), role, filter_raw, focus)
            base, palette, info = _bg.render_background(theme, (W, H), session, model)
            if info.get("kind") == "auto":
                auto_info = info
            source = "theme"
    else:
        base, palette, info = _bg.render_background(theme, (W, H), session, model)
        if info.get("kind") == "auto":
            auto_info = info
        source = "theme"

    # readability: veil any text band whose background cannot carry its colour
    bands = [
        {"name": "title", "box": (x0, t_top, x1, t_top + t_h), "fg": palette.title, "target": 4.5},
        {"name": "caption", "box": (x0, cap_top, x1, cap_top + cap_h), "fg": palette.caption, "target": 4.5},
        {"name": "trademark", "box": (x0, footer_y, x1, footer_y + footer_h), "fg": palette.trademark, "target": 4.5},
    ]
    if age_used:
        bands.append({"name": "ages_label", "fg": palette.caption, "target": 4.5,
                      "box": (x0, cap_y, x0 + int(round(700 * s)), cap_y + cap_h)})
    if set_used:
        bands.append({"name": "set_number_label", "fg": palette.caption, "target": 4.5,
                      "box": (x1 - int(round(900 * s)), cap_y, x1, cap_y + cap_h)})
    base, readability = _photo.ensure_readability(base, bands, palette.dark)

    col = lambda rgb: tuple(rgb) + (255,)
    base = base.convert("RGBA")
    draw = ImageDraw.Draw(base)

    # logo: bundled wordmark framed like a plate; a custom logo composited as it is
    logo = _read_logo(logo_path, logo_box_w, logo_box_h)
    lx = int(round((W - logo.width) / 2))
    ly = logo_top + (logo_box_h - logo.height) // 2
    if logo_src == "brand":
        mask = Image.new("L", logo.size, 0)
        ImageDraw.Draw(mask).rounded_rectangle([0, 0, logo.width - 1, logo.height - 1],
                                               radius=max(1, int(round(36 * s))), fill=255)
        logo.putalpha(mask)
    base.alpha_composite(logo, (lx, ly))
    if logo_src == "brand":
        draw.rounded_rectangle([lx, ly, lx + logo.width - 1, ly + logo.height - 1],
                               radius=max(1, int(round(36 * s))),
                               outline=col(palette.accent), width=max(2, int(round(8 * s))))

    # title and the small caption under it
    lines = _title_lines(title_used)
    _stk._fit_text(draw, lines, (x0, t_top, x1 - x0, t_h), "sans", True, "center", col(palette.title),
                   False, 1.0, spacing=0.04)
    _stk._fit_text(draw, ["BUILDING INSTRUCTIONS"], (x0, cap_top, x1 - x0, cap_h),
                   "sans", True, "center", col(palette.caption), False, 1.0, spacing=0.0)

    # the model (or the scene photo) on a cream card with a frame
    sh = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle([x0, c_top + int(round(18 * s)), x1, c_bot + int(round(18 * s))],
                                         radius=c_rad, fill=(0, 0, 0, 95))
    base = Image.alpha_composite(base, sh.filter(ImageFilter.GaussianBlur(max(1, int(round(16 * s))))))
    draw = ImageDraw.Draw(base)
    draw.rounded_rectangle([x0, c_top, x1, c_bot], radius=c_rad, fill=col(palette.card))
    if scene_img is not None:
        base.paste(scene_img, (x0 + pad, c_top + pad))
    else:
        hero = _render_hero(session, model, (rw, rh), float(lat), float(lon))
        base.paste(hero, (x0 + pad, c_top + pad))
    draw = ImageDraw.Draw(base)
    draw.rounded_rectangle([x0, c_top, x1, c_bot], radius=c_rad, outline=col(palette.accent),
                           width=max(2, int(round(10 * s))))

    # badges: intended age on the left, set number on the right, only where set
    gap = int(round(70 * s))
    avail = x1 - x0
    each_max = max(int(round(200 * s)), (avail - gap) // 2)
    if age_used:
        aw = _pill_width(draw, age_used, s, each_max)
        _stk._fit_text(draw, ["AGES"], (x0, cap_y, int(round(700 * s)), cap_h),
                       "sans", True, "left", col(palette.caption), False, 1.0, spacing=0.0)
        draw.rounded_rectangle([x0, badge_top, x0 + aw, badge_top + badge_h],
                               radius=badge_h // 2, fill=col(palette.accent))
        _stk._fit_text(draw, [age_used], (x0 + int(round(28 * s)), badge_top, aw - int(round(56 * s)), badge_h),
                       "sans", True, "center", col(palette.badge_text), False, 1.0, spacing=0.0)
    if set_used:
        nw = _pill_width(draw, set_used, s, each_max)
        nx = x1 - nw
        _stk._fit_text(draw, ["SET NUMBER"], (x1 - int(round(900 * s)), cap_y, int(round(900 * s)), cap_h),
                       "sans", True, "right", col(palette.caption), False, 1.0, spacing=0.0)
        draw.rounded_rectangle([nx, badge_top, x1, badge_top + badge_h],
                               radius=badge_h // 2, fill=col(palette.card))
        _stk._fit_text(draw, [set_used], (nx + int(round(28 * s)), badge_top, nw - int(round(56 * s)), badge_h),
                       "sans", True, "center", col(palette.badge_text), False, 1.0, spacing=0.0)

    # small trademark line at the foot
    _stk._fit_text(draw,
                   ["LEGO\u00ae is a trademark of the LEGO Group, which does not sponsor, authorise or endorse this design."],
                   (x0, footer_y, x1 - x0, footer_h),
                   "sans", False, "center", col(palette.trademark), False, 1.0, spacing=0.0)

    base.convert("RGB").save(out_path, "PNG", dpi=(int(dpi), int(dpi)))
    res = dict(path=str(out_path), size=[W, H], dpi=int(dpi), title=title_used, title_source=title_src,
               logo=str(logo_path), logo_source=logo_src, properties=props,
               background_source=source, background=theme if source == "theme" else None,
               photo=str(photo_path) if photo_path is not None else None,
               photo_role=role if photo_path is not None else None,
               photo_filter=used_filter if photo_path is not None else None,
               palette=palette.as_dict(), readability=readability)
    if auto_info is not None:
        res["auto_background"] = auto_info
    if age_used:
        res["intended_age"] = age_used
    if set_used:
        res["set_number"] = set_used
    return res


# (an alias that reads as the noun)
cover = make_cover
