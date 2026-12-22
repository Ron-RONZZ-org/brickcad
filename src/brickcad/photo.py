"""Cover photos: load and cover-crop, simplify filters, and readability veils for text over a photo.

Two roles: `background` (the photo fills the page behind the cover's layout) and `scene` (the photo of the
finished build fills the model card). Filters are applied on a reduced working copy so they stay fast at
300 DPI. `auto` measures how busy the photo is (local entropy) and softens only when needed, then
`ensure_readability` adds a feathered band veil wherever the cover's text would not reach its contrast target.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from .backgrounds import DARK, LIGHT_PAL, Palette, contrast, luma_rgb, mean_luma, palette_for

ROLES = ("background", "scene")
BACKGROUND_FILTERS = ("auto", "soft", "blur", "dim", "duotone", "none")
SCENE_FILTERS = ("none", "vignette", "mild", "duotone")
WORK_SIDE = 700          # working copy for the expensive filters (long side, px)
DUOTONE_DARK = (22, 46, 92)
DUOTONE_LIGHT = (255, 198, 41)


def _to_arr(img) -> np.ndarray:
    return np.asarray(img.convert("RGB"), float) / 255.0


def _to_img(a: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(np.rint(a * 255.0), 0, 255).astype(np.uint8), "RGB")


def load_photo(path, size=(2480, 3508), focus=None) -> Image.Image:
    """Load a photo (Pillow-readable, EXIF-rotated), cover-cropped to `size` around `focus`.

    focus: None (centre), "auto" (the busiest region, via local entropy) or an (x, y) pair normalised 0..1."""
    p = str(path)
    try:
        src = Image.open(p)
        src.load()
        im = ImageOps.exif_transpose(src).convert("RGB")
    except FileNotFoundError:
        raise FileNotFoundError(f"no photo file {p}")
    except (OSError, ValueError) as e:
        raise ValueError(f"photo {p}: not a picture Pillow can read ({e}); use PNG, JPEG or WebP") from e
    fx, fy = _focus_point(im, focus)
    return _cover_crop(im, size, fx, fy)


def _focus_point(im, focus):
    if focus is None:
        return 0.5, 0.5
    if isinstance(focus, str):
        if focus.strip().lower() == "auto":
            return _auto_focus(im)
        raise ValueError(f"focus {focus!r}: use 'auto' or an (x, y) pair in 0..1")
    try:
        fx, fy = float(focus[0]), float(focus[1])
    except (TypeError, ValueError, IndexError):
        raise ValueError(f"focus {focus!r}: use 'auto' or an (x, y) pair in 0..1")
    if not (0.0 <= fx <= 1.0 and 0.0 <= fy <= 1.0):
        raise ValueError(f"focus {focus!r}: both values must be between 0 and 1")
    return fx, fy


def _auto_focus(im):
    from scipy.ndimage import uniform_filter
    from skimage.filters.rank import entropy
    from skimage.color import rgb2gray
    scale = 128 / max(im.width, im.height)
    small = im.resize((max(8, round(im.width * scale)), max(8, round(im.height * scale))), Image.BILINEAR)
    gray = rgb2gray(np.asarray(small, float) / 255.0)
    q = (gray * 255).astype(np.uint8)
    ent = entropy(q, footprint=np.ones((7, 7)))
    ent = uniform_filter(ent.astype(float), size=9)
    if float(ent.max() - ent.min()) < 0.05:
        return 0.5, 0.5
    iy, ix = np.unravel_index(int(np.argmax(ent)), ent.shape)
    h, w = ent.shape
    return float(np.clip((ix + 0.5) / w, 0.15, 0.85)), float(np.clip((iy + 0.5) / h, 0.15, 0.85))


def _cover_crop(im, size, fx=0.5, fy=0.5) -> Image.Image:
    w, h = int(size[0]), int(size[1])
    if w < 1 or h < 1:
        raise ValueError("photo target size must be positive")
    scale = max(w / im.width, h / im.height)
    nw, nh = max(w, round(im.width * scale)), max(h, round(im.height * scale))
    im = im.resize((nw, nh), Image.LANCZOS)
    left = int(round(fx * (nw - w)))
    top = int(round(fy * (nh - h)))
    return im.crop((left, top, left + w, top + h))


def busyness(im: Image.Image) -> float:
    """Mean local entropy (bits / 8) of the photo: 0 flat, towards 1 very detailed clutter."""
    from skimage.color import rgb2gray
    from skimage.filters.rank import entropy
    scale = min(1.0, 256 / max(im.size))
    small = im.resize((max(8, round(im.width * scale)), max(8, round(im.height * scale))), Image.BILINEAR)
    gray = rgb2gray(np.asarray(small, float) / 255.0)
    ent = entropy((gray * 255).astype(np.uint8), footprint=np.ones((7, 7)))
    return float(ent.mean() / 8.0)


def _soft(work: Image.Image) -> Image.Image:
    from skimage.restoration import denoise_tv_chambolle
    a = denoise_tv_chambolle(_to_arr(work), weight=0.10, channel_axis=-1)
    im = _to_img(a)
    im = ImageEnhance.Color(im).enhance(0.85)
    return ImageEnhance.Brightness(im).enhance(0.95)


def _blur(work: Image.Image) -> Image.Image:
    return work.filter(ImageFilter.GaussianBlur(max(2.0, 0.012 * max(work.size))))


def _dim(work: Image.Image) -> Image.Image:
    return ImageEnhance.Brightness(ImageEnhance.Color(work).enhance(0.8)).enhance(0.6)


def _duotone(im: Image.Image) -> Image.Image:
    a = _to_arr(im)
    l = luma_rgb(a)[..., None]
    dark = np.array(DUOTONE_DARK, float) / 255.0
    light = np.array(DUOTONE_LIGHT, float) / 255.0
    return _to_img(dark + (light - dark) * l)


def _vignette(im: Image.Image) -> Image.Image:
    a = _to_arr(im)
    h, w = a.shape[:2]
    ys, xs = np.mgrid[0:h, 0:w].astype(float)
    r = np.hypot((xs / w - 0.5) * 2.0, (ys / h - 0.5) * 2.0) / 1.4142
    t = np.clip((r - 0.45) / 0.55, 0.0, 1.0)
    fall = (1.0 - 0.55 * (t * t * (3.0 - 2.0 * t)))[..., None]
    return _to_img(a * fall)


def _mild(im: Image.Image) -> Image.Image:
    im = ImageOps.autocontrast(im, cutoff=0.5)
    return ImageEnhance.Contrast(im).enhance(1.04)


def prepare_photo(path, size, role="background", flt=None, focus=None):
    """Load and filter a photo for a cover role. Returns (image at `size`, filter actually used)."""
    role = str(role).strip().lower()
    if role not in ROLES:
        raise ValueError(f"photo role {role!r}: use 'background' or 'scene'")
    if flt is None or not str(flt).strip():
        flt = "auto" if role == "background" else "none"
    flt = str(flt).strip().lower()
    allowed = BACKGROUND_FILTERS if role == "background" else SCENE_FILTERS
    if flt not in allowed:
        raise ValueError(f"photo filter {flt!r} for role {role!r}: choose one of " + ", ".join(allowed))
    w, h = int(size[0]), int(size[1])
    if role == "scene":
        img = load_photo(path, (w, h), focus)
        if flt == "vignette":
            img = _vignette(img)
        elif flt == "mild":
            img = _mild(img)
        elif flt == "duotone":
            img = _duotone(img)
        return img, flt
    if flt == "none":
        return load_photo(path, (w, h), focus), flt
    # filters run on a reduced working copy (load and crop straight to it), then upscale to the page
    scale = min(1.0, WORK_SIDE / max(w, h))
    ww, wh = max(1, round(w * scale)), max(1, round(h * scale))
    work = load_photo(path, (ww, wh), focus)
    if flt == "auto":
        flt = "soft" if busyness(work) > 0.42 else "none"
        if flt == "none":
            return load_photo(path, (w, h), focus), flt
    if flt == "soft":
        work = _soft(work)
    elif flt == "blur":
        work = _blur(work)
    elif flt == "dim":
        work = _dim(work)
    elif flt == "duotone":
        work = _duotone(work)
    return work.resize((w, h), Image.LANCZOS), flt


def photo_palette(img: Image.Image) -> Palette:
    return palette_for(img)


def ensure_readability(img: Image.Image, bands, dark: bool):
    """Veil (darken or lighten) any band whose background does not reach its text contrast target.

    bands: iterable of dicts with `name`, `box` (x0, y0, x1, y1), `fg` ((r, g, b) 0..255) and `target`
    (WCAG contrast ratio). A band that already passes is left untouched. Veils span the full page width with
    feathered top and bottom edges. Returns (PIL RGB image, metrics dict)."""
    arr = _to_arr(img)
    h, w = arr.shape[:2]
    metrics = {}
    toward = 0.0 if dark else 1.0
    bands = list(bands)
    for b in bands:
        x0, y0, x1, y1 = [int(round(v)) for v in b["box"]]
        x0, x1 = max(0, min(w, x0)), max(0, min(w, x1))
        y0, y1 = max(0, min(h, y0)), max(0, min(h, y1))
        if x1 <= x0 or y1 <= y0:
            continue
        fg = np.asarray(b["fg"], float) / 255.0
        fg_l = float(luma_rgb(fg))
        target = float(b["target"])
        region = arr[y0:y1, x0:x1]
        cur_l = float(luma_rgb(region).mean())
        cur_c = contrast(fg_l, cur_l)
        veil = 0.0
        if cur_c < target:
            feather = int(round(0.35 * (y1 - y0))) if b.get("feather") is None else int(b["feather"])
            feather = max(0, min(feather, y0, h - y1))
            top, bot = y0 - feather, y1 + feather
            orig = arr[top:bot].copy()
            mean_rgb = region.reshape(-1, 3).mean(axis=0)
            chosen = 0.92
            for alpha in np.linspace(0.0, 0.92, 47):
                blended = mean_rgb * (1.0 - float(alpha)) + toward * float(alpha)
                if contrast(fg_l, float(luma_rgb(blended))) >= target:
                    chosen = float(alpha)
                    break
            veil = chosen
            for _ in range(20):
                prof = _band_profile(bot - top, y0 - top, y1 - top, veil, feather)
                arr[top:bot] = orig * (1.0 - prof[:, None, None]) + toward * prof[:, None, None]
                cur_l = float(luma_rgb(arr[y0:y1, x0:x1]).mean())
                cur_c = contrast(fg_l, cur_l)
                if cur_c >= target or veil >= 0.96:
                    break
                veil = min(0.96, veil + 0.03)
        metrics[b["name"]] = {"contrast": round(cur_c, 2), "target": round(target, 2),
                              "veil_alpha": round(veil, 3)}
    return _to_img(arr), metrics


def _band_profile(height, y0, y1, alpha, feather):
    """Vertical veil profile over `height` rows (y0..y1 at `alpha`, `feather` rows of ramp either side)."""
    a = np.zeros(height)
    a[y0:y1] = alpha
    if feather:
        ramp = np.linspace(0.0, alpha, feather + 2)[1:-1]
        a[y0 - feather:y0] = ramp
        a[y1:y1 + feather] = ramp[::-1]
    return a
