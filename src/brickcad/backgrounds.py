"""Cover background graphics: procedural themes, bundled CC0 photo themes and a model-colour 'auto' theme.

Every generator returns an RGB image of the page size and a Palette (the colours the cover draws its title,
captions, frame, badges and trademark line in), so any background stays legible. Generators are deterministic:
the same theme and page size give the same pixels. Bundled photos (data/backgrounds/*.webp, CC0 - see
data/backgrounds/CREDITS.md) are exposed as `photo:<name>`; `auto` tints a gradient from the model's own
part colours.
"""
from __future__ import annotations

import colorsys
import math
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

NAVY = (29, 58, 112)
NAVY2 = (22, 46, 92)
YELLOW = (255, 198, 41)
GOLD = (216, 146, 10)
LIGHT = (157, 180, 216)
CARD = (252, 248, 240)


@dataclass(frozen=True)
class Palette:
    title: tuple[int, int, int]
    caption: tuple[int, int, int]
    accent: tuple[int, int, int]
    card: tuple[int, int, int]
    badge_text: tuple[int, int, int]
    trademark: tuple[int, int, int]
    dark: bool

    def as_dict(self) -> dict:
        out = {k: list(getattr(self, k)) for k in ("title", "caption", "accent", "card", "badge_text", "trademark")}
        out["dark"] = self.dark
        return out


DARK = Palette(YELLOW, LIGHT, YELLOW, CARD, NAVY, (170, 190, 225), True)
LIGHT_PAL = Palette(NAVY, (60, 84, 128), YELLOW, CARD, NAVY, (74, 96, 140), False)

DATA_DIR = Path(__file__).resolve().parent / "data" / "backgrounds"


def luma_rgb(rgb) -> np.ndarray:
    """Relative luminance (WCAG) of sRGB values in 0..1 (last axis holds R, G, B)."""
    a = np.asarray(rgb, float)
    lin = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
    return 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]


def contrast(l1: float, l2: float) -> float:
    a, b = max(float(l1), float(l2)), min(float(l1), float(l2))
    return (a + 0.05) / (b + 0.05)


def mean_luma(img) -> float:
    small = img.convert("RGB").resize((64, 64), Image.BILINEAR)
    a = np.asarray(small, float) / 255.0
    return float(luma_rgb(a).mean())


def palette_for(img) -> Palette:
    """Dark palette on dark backgrounds, the light palette on light ones."""
    return DARK if mean_luma(img) < 0.45 else LIGHT_PAL


def _to_img(arr) -> Image.Image:
    return Image.fromarray(np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8), "RGB")


def _to_arr(img) -> np.ndarray:
    return np.asarray(img.convert("RGB"), float) / 255.0


def _gradient(size, stops, angle: float = 90.0) -> np.ndarray:
    w, h = size
    ys, xs = np.mgrid[0:h, 0:w].astype(float)
    a = math.radians(angle)
    p = xs * math.cos(a) + ys * math.sin(a)
    p = (p - p.min()) / max(1e-9, float(p.max() - p.min()))
    pos = np.array([s[0] for s in stops], float)
    cols = np.array([s[1] for s in stops], float) / 255.0
    out = np.empty((h, w, 3))
    for ch in range(3):
        out[..., ch] = np.interp(p, pos, cols[:, ch])
    return out


def _seed(name: str) -> int:
    return zlib.crc32(name.encode("utf-8")) & 0xFFFFFFFF


def _noise(shape, rng, sigma) -> np.ndarray:
    from scipy.ndimage import gaussian_filter
    n = rng.normal(0.0, 1.0, shape)
    n = gaussian_filter(n, sigma)
    lo, hi = float(n.min()), float(n.max())
    return (n - lo) / max(1e-9, hi - lo)


def _studs_overlay(img: Image.Image) -> Image.Image:
    """The brand's stud field (the cover's navy background since the first version)."""
    W, H = img.size
    s = W / 2480
    spacing = max(8, int(round(120 * s)))
    rad = max(2, int(round(spacing * 0.31)))
    studs = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sd = ImageDraw.Draw(studs)
    for j, cy in enumerate(range(spacing // 2, H + spacing, spacing)):
        for cx in range(spacing // 2 + (spacing // 2 if j % 2 else 0), W + spacing, spacing):
            sd.ellipse([cx - rad, cy - rad + max(1, rad // 4), cx + rad, cy + rad + max(1, rad // 4)],
                       fill=(0, 0, 0, 16))
            sd.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=(255, 255, 255, 11))
    return Image.alpha_composite(img.convert("RGBA"), studs).convert("RGB")


def _legacy_navy(size) -> Image.Image:
    W, H = size
    base = Image.new("RGB", (1, 2))
    base.putpixel((0, 0), NAVY2)
    base.putpixel((0, 1), NAVY)
    base = base.resize((W, H), Image.BILINEAR)
    return _studs_overlay(base)


# --- procedural themes --------------------------------------------------------------------------

def _theme_navy(size, rng):
    return _legacy_navy(size), DARK


def _theme_studs(size, rng):
    base = _to_img(_gradient(size, [(0.0, (24, 52, 104)), (1.0, (36, 72, 136))]))
    return _studs_overlay(base), DARK


def _theme_sunset(size, rng):
    arr = _gradient(size, [(0.0, (56, 30, 84)), (0.55, (174, 72, 92)), (1.0, (250, 160, 70))])
    h, w = size[1], size[0]
    ys, xs = np.mgrid[0:h, 0:w].astype(float)
    r = np.hypot((xs - w * 0.72) / w, (ys - h * 0.78) / h)
    glow = np.exp(-(r / 0.28) ** 2)[..., None] * 0.35
    arr = arr + (np.array([255, 220, 140]) / 255.0 - arr) * glow
    return _to_img(arr), DARK


def _theme_ocean(size, rng):
    return _to_img(_gradient(size, [(0.0, (8, 36, 66)), (1.0, (26, 120, 140))])), DARK


def _theme_meadow(size, rng):
    return _to_img(_gradient(size, [(0.0, (206, 232, 176)), (1.0, (96, 158, 92))])), LIGHT_PAL


def _theme_dawn(size, rng):
    return _to_img(_gradient(size, [(0.0, (255, 224, 186)), (0.6, (224, 160, 150)), (1.0, (96, 100, 154))])), LIGHT_PAL


def _theme_mesh(size, rng):
    w, h = size
    ys, xs = np.mgrid[0:h, 0:w].astype(float)
    arr = _gradient(size, [(0.0, (18, 28, 58)), (1.0, (42, 24, 70))])
    blobs = [((0.12, 0.15), (120, 60, 160)), ((0.88, 0.22), (190, 70, 110)),
             ((0.18, 0.85), (30, 130, 140)), ((0.85, 0.88), (220, 170, 60))]
    for (fx, fy), col in blobs:
        r = np.hypot((xs / w - fx), (ys / h - fy)) / 0.55
        wgt = (np.exp(-(r ** 2)) * 0.65)[..., None]
        arr = arr + (np.array(col, float) / 255.0 - arr) * wgt
    return _to_img(arr), DARK


def _theme_brand_duotone(size, rng):
    return _to_img(_gradient(size, [(0.0, NAVY2), (0.65, NAVY), (1.0, (230, 170, 40))], angle=70.0)), DARK


def _theme_brickwork(size, rng):
    base = _to_img(_gradient(size, [(0.0, (124, 46, 36)), (1.0, (86, 30, 26))]))
    W, H = size
    ov = Image.new("RGBA", size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    s = W / 2480
    bh = max(6, int(round(76 * s)))
    bw = max(12, int(round(170 * s)))
    gap = max(2, int(round(6 * s)))
    for j, y in enumerate(range(0, H + bh, bh)):
        off = (bw // 2) if j % 2 else 0
        d.line([(0, y), (W, y)], fill=(0, 0, 0, 28), width=gap)
        for x in range(-off, W + bw, bw):
            d.line([(x, y), (x, y + bh)], fill=(0, 0, 0, 28), width=gap)
    return Image.alpha_composite(base.convert("RGBA"), ov).convert("RGB"), DARK


def _theme_confetti(size, rng):
    base = _legacy_navy(size)
    W, H = size
    ov = Image.new("RGBA", size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    s = W / 2480
    cols = [YELLOW, (220, 70, 60), (60, 140, 220), (90, 190, 120), CARD]
    for _ in range(70):
        x = int(rng.integers(0, W))
        y = int(rng.integers(0, H))
        r = int(rng.integers(max(4, int(10 * s)), max(8, int(38 * s))))
        col = cols[int(rng.integers(0, len(cols)))] + (int(rng.integers(28, 62)),)
        if rng.random() < 0.5:
            d.ellipse([x - r, y - r, x + r, y + r], fill=col)
        else:
            d.rounded_rectangle([x - r, y - r, x + r, y + r], radius=max(1, r // 4), fill=col)
    return Image.alpha_composite(base.convert("RGBA"), ov).convert("RGB"), DARK


def _theme_halftone(size, rng):
    w, h = size
    arr = _gradient(size, [(0.0, (250, 246, 238)), (1.0, (216, 228, 244))])
    ys, xs = np.mgrid[0:h, 0:w].astype(float)
    spacing = max(6, int(round(46 * w / 2480)))
    grid = ((xs % spacing) - spacing / 2) ** 2 + ((ys % spacing) - spacing / 2) ** 2
    t = ys / h
    rad2 = (spacing * 0.42 * (0.35 + 0.65 * t)) ** 2
    dots = grid < rad2
    arr[dots] = arr[dots] * 0.82 + (np.array([60, 80, 130]) / 255.0) * 0.18
    return _to_img(arr), LIGHT_PAL


def _theme_stripes(size, rng):
    base = _gradient(size, [(0.0, (20, 40, 82)), (1.0, (40, 74, 132))])
    h, w = size[1], size[0]
    ys, xs = np.mgrid[0:h, 0:w].astype(float)
    band = max(8, int(round(120 * w / 2480)))
    stripe = ((xs + ys) // band).astype(int) % 2 == 0
    base[stripe] = base[stripe] * 0.86 + 0.14 * (np.array(YELLOW, float) / 255.0)
    return _to_img(base), DARK


def _theme_colour_blocks(size, rng):
    w, h = size
    blocks = [(0.0, (22, 46, 92)), (0.34, (168, 52, 46)), (0.67, (29, 58, 112)), (1.0, (18, 38, 78))]
    stops = [(p, c) for p, c in blocks]
    arr = _gradient(size, stops)
    seam = max(2, int(round(6 * w / 2480)))
    for p, _ in blocks[1:-1]:
        y = int(round(p * h))
        arr[max(0, y - seam):y + seam, :, :] *= 0.55
    return _to_img(arr), DARK


def _theme_studio(size, rng):
    w, h = size
    ys, xs = np.mgrid[0:h, 0:w].astype(float)
    r = np.hypot((xs / w - 0.5) / 0.75, (ys / h - 0.42) / 0.75)
    t = np.clip(r, 0, 1.3)[..., None]
    centre = np.array([246, 247, 250], float) / 255.0
    edge = np.array([198, 204, 218], float) / 255.0
    arr = centre + (edge - centre) * np.clip(t / 1.2, 0, 1)
    return _to_img(arr), LIGHT_PAL


def _theme_sky(size, rng):
    arr = _gradient(size, [(0.0, (96, 162, 226)), (1.0, (208, 232, 248))])
    h, w = size[1], size[0]
    cloud = _noise((h, w), rng, (max(4, h // 28), max(6, w // 22)))
    mask = np.clip((cloud - 0.52) * 3.2, 0, 1)[..., None] * 0.85
    arr = arr + (np.ones(3) - arr) * mask
    return _to_img(arr), LIGHT_PAL


def _theme_night(size, rng):
    arr = _gradient(size, [(0.0, (4, 10, 30)), (1.0, (18, 34, 74))])
    h, w = size[1], size[0]
    for _ in range(220):
        x = int(rng.integers(0, w))
        y = int(rng.integers(0, int(h * 0.85)))
        r = int(rng.integers(1, max(2, w // 700 + 2)))
        b = float(rng.uniform(0.5, 1.0))
        arr[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1, :] = (
            arr[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1, :] * (1 - 0.75 * b) + 0.75 * b)
    return _to_img(arr), DARK


def _theme_bokeh(size, rng):
    base = _to_img(_gradient(size, [(0.0, (14, 22, 48)), (1.0, (42, 28, 66))]))
    W, H = size
    s = W / 2480
    ov = Image.new("RGBA", size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    cols = [YELLOW, (240, 150, 90), (120, 170, 240), (230, 230, 250)]
    for _ in range(26):
        x = int(rng.integers(0, W))
        y = int(rng.integers(0, H))
        r = int(rng.integers(max(8, int(30 * s)), max(16, int(130 * s))))
        col = cols[int(rng.integers(0, len(cols)))] + (int(rng.integers(18, 42)),)
        d.ellipse([x - r, y - r, x + r, y + r], fill=col)
    ov = ov.filter(ImageFilter.GaussianBlur(max(1, int(round(6 * s)))))
    return Image.alpha_composite(base.convert("RGBA"), ov).convert("RGB"), DARK


def _theme_workbench(size, rng):
    base = _gradient(size, [(0.0, (166, 120, 78)), (1.0, (110, 72, 42))])
    h, w = size[1], size[0]
    grain = _noise((h, w), rng, (0.7, max(6.0, w / 34.0)))
    arr = base * (0.86 + 0.28 * grain[..., None])
    ys = np.mgrid[0:h, 0:w][0] / h
    vig = 1.0 - 0.25 * ((ys - 0.5) * 2) ** 2
    arr = arr * vig[..., None]
    return _to_img(arr), DARK


def _theme_sand(size, rng):
    base = _gradient(size, [(0.0, (242, 228, 198)), (1.0, (208, 178, 134))])
    h, w = size[1], size[0]
    grain = _noise((h, w), rng, 0.8) - 0.5
    dune = _noise((h, w), rng, max(6.0, h / 18.0)) - 0.5
    arr = base + (grain * 0.05 + dune * 0.10)[..., None]
    return _to_img(np.clip(arr, 0, 1)), LIGHT_PAL


THEMES = {
    "navy": _theme_navy,
    "studs": _theme_studs,
    "sunset": _theme_sunset,
    "ocean": _theme_ocean,
    "meadow": _theme_meadow,
    "dawn": _theme_dawn,
    "mesh": _theme_mesh,
    "brand-duotone": _theme_brand_duotone,
    "brickwork": _theme_brickwork,
    "confetti": _theme_confetti,
    "halftone": _theme_halftone,
    "stripes": _theme_stripes,
    "colour-blocks": _theme_colour_blocks,
    "studio": _theme_studio,
    "sky": _theme_sky,
    "night": _theme_night,
    "bokeh": _theme_bokeh,
    "workbench": _theme_workbench,
    "sand": _theme_sand,
}


def bundled_names() -> list[str]:
    if not DATA_DIR.is_dir():
        return []
    return sorted(p.stem for p in DATA_DIR.glob("*.webp"))


def _crop_to_fill(img: Image.Image, size) -> Image.Image:
    w, h = size
    scale = max(w / img.width, h / img.height)
    nw, nh = max(w, round(img.width * scale)), max(h, round(img.height * scale))
    im = img.resize((nw, nh), Image.LANCZOS)
    left = (nw - w) // 2
    top = (nh - h) // 2
    return im.crop((left, top, left + w, top + h))


def _bundled_photo(name: str, size):
    path = DATA_DIR / f"{name}.webp"
    available = bundled_names()
    if not path.is_file():
        if available:
            raise ValueError(f"no bundled background photo {name!r}; available: "
                             + ", ".join(f"photo:{n}" for n in available))
        raise ValueError(f"no bundled background photo {name!r} (none are installed)")
    try:
        src = Image.open(path)
        src.load()
        im = src.convert("RGB")
    except (OSError, ValueError) as e:
        raise ValueError(f"bundled background photo {path}: not readable ({e})") from e
    im = _crop_to_fill(im, size)
    return im, palette_for(im), {"kind": "bundled_photo", "name": name}


def _auto_theme(session, model, size):
    """A gradient tinted from the model's own part colours (grey parts ignored unless the model has no colour)."""
    counts: dict[tuple[int, int, int], int] = {}
    mname = session._model_name(model) if model else session.main
    insts, _ = session._instances_of(mname)
    for ins in insts:
        c = session.lib.colours.get(ins.color)
        if c is None or getattr(c, "alpha", 255) < 255:
            continue
        rgb = tuple(int(v) for v in list(c.rgb)[:3])
        counts[rgb] = counts.get(rgb, 0) + 1
    # (near-greys and near-blacks, such as LDraw's bluish black #05131D, do not tint the gradient)
    chromatic = {rgb: n for rgb, n in counts.items()
                 if max(rgb) - min(rgb) >= 36 and max(rgb) >= 60}
    if not chromatic:
        info = {"kind": "auto", "colours": len(counts), "note": "no chromatic parts; navy gradient"}
        return _legacy_navy(size), DARK, info
    vx = vy = total = 0.0
    for rgb, n in chromatic.items():
        h, _, _ = colorsys.rgb_to_hsv(rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0)
        ang = 2.0 * math.pi * h
        vx += n * math.cos(ang)
        vy += n * math.sin(ang)
        total += n
    hue = (math.atan2(vy, vx) / (2.0 * math.pi)) % 1.0
    strength = math.hypot(vx, vy) / total
    comp = (hue + 0.5) % 1.0
    top_f = colorsys.hsv_to_rgb(hue, 0.60, 0.25)
    bot_a = colorsys.hsv_to_rgb(hue, 0.55, 0.38)
    bot_b = colorsys.hsv_to_rgb(comp, 0.42, 0.42)
    bot_f = tuple(0.45 * a + 0.55 * b for a, b in zip(bot_a, bot_b))
    top = tuple(int(round(v * 255)) for v in top_f)
    bot = tuple(int(round(v * 255)) for v in bot_f)
    base = _to_img(_gradient(size, [(0.0, top), (1.0, bot)]))
    base = _studs_overlay(base)
    info = {"kind": "auto", "colours": len(counts), "chromatic_colours": len(chromatic),
            "dominant_hue_deg": round(math.degrees(hue), 1), "hue_strength": round(strength, 3),
            "top": list(top), "bottom": list(bot)}
    return base, DARK, info


def render_background(spec, size, session=None, model=None):
    """Draw the background for `spec`: a theme name, 'auto' (from model colours) or 'photo:<name>'.

    Returns (PIL RGB image of `size`, Palette, info dict)."""
    spec = str(spec).strip().lower()
    if spec == "auto":
        if session is None:
            raise ValueError("background 'auto' needs a model to take colours from")
        return _auto_theme(session, model, size)
    if spec.startswith("photo:"):
        name = spec.split(":", 1)[1].strip()
        if not name:
            raise ValueError("background 'photo:' needs a bundled photo name, e.g. photo:sky")
        return _bundled_photo(name, size)
    if spec in THEMES:
        seed = _seed(spec)
        img, pal = THEMES[spec](size, np.random.default_rng(seed))
        return img, pal, {"kind": "theme", "name": spec}
    choices = list(THEMES) + [f"photo:{n}" for n in bundled_names()] + ["auto"]
    raise ValueError(f"unknown background {spec!r}; choose one of: " + ", ".join(choices))
