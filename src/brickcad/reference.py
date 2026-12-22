"""Reference photos for rebuilding a physical LEGO model: prepare, calibrate, grid, crop, colours, inventory,
and compare a render against the photo. State lives in `<root>/<name>/reference.json` (root: the project's
`references/` folder, or BRICKCAD_REFERENCES)."""
from __future__ import annotations

import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

THRESH = 26.0            # RGB max-channel distance from the background that counts as the model
MIN_COMP = 0.002         # keep components at least this share of the largest (dust/specks dropped)
SMALL_HOLE = 0.002       # fill holes (specular gaps) up to this share of the image; larger openings stay open
SHADOW_RESID = 24.0      # a pixel this close to the background's own grey ray is paper, not a part
SHADOW_DARK = 0.985      # ... when it is darker than the paper along that ray
BG_NEUTRAL = 30          # border colour channel spread (max-min) at most this: a white/grey backdrop
BG_BRIGHT = 170          # border mean at least this: a bright backdrop
ALPHA_MIN = 8
WORK_SIDE = 2000         # longest side of the prepared working image
PANEL = 420              # side of a compare panel

try:
    from scipy import ndimage as _ndimage
except ImportError:      # scipy is a declared dependency; without it masks keep their specks and shadows
    _ndimage = None
    print("warning (brickcad): scipy is missing - reference masks are not cleaned (holes, specks, shadows)",
          file=sys.stderr)


def slug(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name or "reference")).strip("._")
    return s or "reference"


def ref_dir(root: Path, name: str) -> Path:
    d = Path(root) / slug(name)
    d.mkdir(parents=True, exist_ok=True)
    return d


def _state_path(root: Path, name: str) -> Path:
    return ref_dir(root, name) / "reference.json"


def load_state(root: Path, name: str) -> dict:
    p = _state_path(root, name)
    if p.is_file():
        try:
            st = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(st, dict):
                return st
        except (OSError, ValueError):
            pass
    return {"name": slug(name), "views": {}, "inventory": [], "stages": [], "waivers": [], "created": time.time()}


def save_state(root: Path, name: str, st: dict) -> None:
    p = _state_path(root, name)
    p.write_text(json.dumps(st, indent=1), encoding="utf-8")


def _abs(root: Path, name: str, rel: str) -> str:
    return str((ref_dir(root, name) / rel).resolve())


def _open_rgb(path) -> tuple[Image.Image, np.ndarray | None]:
    im = ImageOps.exif_transpose(Image.open(path))
    im.load()
    alpha = None
    if "A" in im.getbands():
        a = np.asarray(im.getchannel("A"))
        if int(a.min()) < 250:
            alpha = a
            bg = Image.new("RGB", im.size, (255, 255, 255))
            bg.paste(im.convert("RGB"), mask=im.getchannel("A"))
            return bg, alpha
    return im.convert("RGB"), alpha


def _border_bg(rgb: np.ndarray) -> np.ndarray:
    """Median colour of the image's outer border: the background (paper, table) the model lies on."""
    b = max(1, min(rgb.shape[:2]) // 50)
    border = np.concatenate([rgb[:b].reshape(-1, 3), rgb[-b:].reshape(-1, 3),
                             rgb[:, :b].reshape(-1, 3), rgb[:, -b:].reshape(-1, 3)])
    return np.median(border, axis=0)


def _bg_usable(bg: np.ndarray) -> bool:
    """A bright, near-neutral border: a white paper backdrop (worth white-balancing and shadow-removing)."""
    return float(bg.max() - bg.min()) <= BG_NEUTRAL and float(bg.mean()) >= BG_BRIGHT


def _shadow_pixels(rgb: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """Pixels darker than the paper along its own colour ray and close to that ray: the model's cast shadow."""
    f = rgb.astype(np.float32)
    bgv = np.asarray(bg, np.float32)
    denom = float(bgv @ bgv) or 1.0
    t = (f @ bgv) / denom
    resid = np.sqrt(((f - t[..., None] * bgv) ** 2).sum(2))
    return (t < SHADOW_DARK) & (t > 0.3) & (resid < SHADOW_RESID)


def _segment(im: Image.Image, alpha=None) -> tuple[np.ndarray, dict]:
    """Foreground mask of the model and what the background says about the photo: the border colour, whether
    it is a white paper backdrop, the white-balance gain that would make it paper-white, how much shadow was
    removed. The mask keeps enclosed openings (an arch window, a see-through gap) open, fills only small holes
    (specular gaps) and drops floor shadows connected to the border on a bright neutral backdrop."""
    rgb = np.asarray(im.convert("RGB"), dtype=np.int16)
    info = {"bg": None, "neutral_bg": False, "illuminant_gain": None, "shadow_fraction": 0.0}
    if alpha is not None:
        m = alpha > ALPHA_MIN
    else:
        bg = _border_bg(rgb)
        info["bg"] = [int(v) for v in bg]
        neutral = _bg_usable(bg)
        info["neutral_bg"] = bool(neutral)
        if neutral:
            gain = [round(float(255.0 / max(1.0, v)), 3) for v in bg]
            if all(0.85 <= g <= 1.25 for g in gain):
                info["illuminant_gain"] = gain
        m = np.max(np.abs(rgb - bg), axis=2) > THRESH
        if neutral and _ndimage is not None:
            bg_like = (~m) | _shadow_pixels(rgb, bg)
            lab, n = _ndimage.label(bg_like)
            if n:
                edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
                edge = edge[edge > 0]
                if len(edge):
                    conn = np.isin(lab, edge)
                    removed = m & conn
                    if removed.any():
                        info["shadow_fraction"] = round(float(removed.mean()), 3)
                        m = m & ~conn
    if _ndimage is not None:
        filled = _ndimage.binary_fill_holes(m)
        holes = filled & ~m
        if holes.any():
            hlab, nh = _ndimage.label(holes)
            hsizes = _ndimage.sum(holes, hlab, range(1, nh + 1))
            limit = max(64.0, SMALL_HOLE * float(m.size))
            small = np.nonzero(hsizes <= limit)[0] + 1
            if len(small):
                m = m | np.isin(hlab, small)
        lab, n = _ndimage.label(m)
        if n > 1:
            sizes = _ndimage.sum(m, lab, range(1, n + 1))
            keep = np.nonzero(sizes >= max(20.0, MIN_COMP * float(sizes.max())))[0] + 1
            m = np.isin(lab, keep)
    return m, info


def _foreground(im: Image.Image, alpha=None) -> np.ndarray:
    """Boolean mask of the model against its background (see _segment)."""
    return _segment(im, alpha)[0]


def _balance(arr: np.ndarray, gain) -> np.ndarray:
    """Apply a per-channel white-balance gain (a white paper backdrop mapped to paper white)."""
    if not gain:
        return arr
    g = np.asarray(gain, dtype=np.float32)
    return np.clip(arr.astype(np.float32) * g, 0.0, 255.0)


def _bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        raise ValueError("no model pixels found: the photo is blank or the background is the model's colour")
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _persp_coeffs(dst, src):
    a, b = [], []
    for (X, Y), (x, y) in zip(dst, src):
        a.append([X, Y, 1.0, 0.0, 0.0, 0.0, -X * x, -Y * x])
        b.append(x)
        a.append([0.0, 0.0, 0.0, X, Y, 1.0, -X * y, -Y * y])
        b.append(y)
    return np.linalg.solve(np.array(a, float), np.array(b, float)).tolist()


def _rectify(rgb: Image.Image, mask: np.ndarray, pts) -> tuple[Image.Image, np.ndarray]:
    """Perspective-correct the active image to the quad `pts` (4 points normalised 0..1, TL, TR, BR, BL)."""
    if not isinstance(pts, (list, tuple)) or len(pts) != 4 or any(len(p) != 2 for p in pts):
        raise ValueError("rectify: four corner points [x, y] normalised 0..1 of the clean image, "
                         "in order top-left, top-right, bottom-right, bottom-left")
    w, h = rgb.size
    src = [(float(x) * w, float(y) * h) for x, y in pts]
    top = math.hypot(src[1][0] - src[0][0], src[1][1] - src[0][1])
    bot = math.hypot(src[2][0] - src[3][0], src[2][1] - src[3][1])
    left = math.hypot(src[3][0] - src[0][0], src[3][1] - src[0][1])
    right = math.hypot(src[2][0] - src[1][0], src[2][1] - src[1][1])
    W, H = max(8, int(round(max(top, bot)))), max(8, int(round(max(left, right))))
    dst = [(0.0, 0.0), (float(W), 0.0), (float(W), float(H)), (0.0, float(H))]
    cf = _persp_coeffs(dst, src)
    out = rgb.transform((W, H), Image.Transform.PERSPECTIVE, cf, resample=Image.Resampling.BICUBIC)
    mimg = Image.fromarray((mask.astype(np.uint8) * 255), "L").transform(
        (W, H), Image.Transform.PERSPECTIVE, cf, resample=Image.Resampling.BILINEAR)
    mout = np.asarray(mimg) > 127
    return out, mout


def prepare(path: Path, out_dir: Path, view: str = "front", rectify=None, max_side: int = WORK_SIDE) -> dict:
    """Load a photo, remove its background, crop to the model, optionally rectify it; write
    `<view>_clean.png`, `<view>_mask.png` (+ `<view>_ortho.png`). Returns the view metadata."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"no image at {path}")
    rgb, alpha = _open_rgb(path)
    if max(rgb.size) > int(max_side):
        k = float(max_side) / max(rgb.size)
        size = (max(1, int(round(rgb.width * k))), max(1, int(round(rgb.height * k))))
        rgb = rgb.resize(size, Image.Resampling.LANCZOS)
        if alpha is not None:
            alpha = np.asarray(Image.fromarray(alpha, "L").resize(size, Image.Resampling.BILINEAR))
    mask, info = _segment(rgb, alpha)
    x0, y0, x1, y1 = _bbox(mask)
    pad = max(2, min(rgb.size) // 100)
    cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
    cx1, cy1 = min(rgb.width, x1 + pad), min(rgb.height, y1 + pad)
    rgb = rgb.crop((cx0, cy0, cx1, cy1))
    mask = mask[cy0:cy1, cx0:cx1]
    clean_path = out_dir / f"{slug(view)}_clean.png"
    mask_path = out_dir / f"{slug(view)}_mask.png"
    rgb.save(clean_path)
    Image.fromarray((mask.astype(np.uint8) * 255), "L").save(mask_path)
    meta = {
        "view": view, "source": str(path.resolve()), "width": rgb.width, "height": rgb.height,
        "clean": clean_path.name, "mask": mask_path.name, "active": "clean", "rectified": False,
        "bbox_original": [cx0, cy0, cx1, cy1],
        "foreground_fraction": round(float(mask.mean()), 3),
        "background_rgb": info["bg"],
        "shadow_fraction": info["shadow_fraction"],
        "illuminant_gain": info["illuminant_gain"],
    }
    if info["illuminant_gain"]:
        meta["white_balance"] = (f"background is near-neutral ({info['bg']}): colours and the comparison use "
                                 f"the gain {info['illuminant_gain']} that makes it paper-white")
    if rectify:
        or_im, or_m = _rectify(rgb, mask, rectify)
        op, mp = out_dir / f"{slug(view)}_ortho.png", out_dir / f"{slug(view)}_mask_ortho.png"
        or_im.save(op)
        Image.fromarray((or_m.astype(np.uint8) * 255), "L").save(mp)
        meta.update(ortho=op.name, mask_ortho=mp.name, active="ortho", rectified=True,
                    width=or_im.width, height=or_im.height, rectify=[list(map(float, p)) for p in rectify])
    return meta


def _view(st: dict, view: str) -> dict:
    views = st.get("views") or {}
    if view not in views:
        raise KeyError(f"no reference view {view!r} (views: {', '.join(views) or 'none - call reference_add'})")
    return views[view]


def add(root: Path, name: str, path, view: str = "front", rectify=None, keep_calibration: bool = True) -> dict:
    st = load_state(root, name)
    d = ref_dir(root, name)
    old = (st.get("views") or {}).get(view)
    meta = prepare(Path(path), d, view, rectify)
    kept = False
    if keep_calibration and old and old.get("calibration") and \
            int(old.get("width", -1)) == int(meta["width"]) and int(old.get("height", -1)) == int(meta["height"]):
        meta["calibration"] = old["calibration"]
        if old.get("grid"):
            meta["grid"] = old["grid"]
        kept = True
    st.setdefault("views", {})[view] = meta
    save_state(root, name, st)
    out = dict(meta)
    for k in ("clean", "mask", "ortho", "mask_ortho"):
        if meta.get(k):
            out[k] = _abs(root, name, meta[k])
    out["reference"] = str(d)
    if old is not None:
        out["calibration_kept"] = kept
        if not kept and old.get("calibration"):
            out["calibration_dropped"] = "the re-prepared image changed size: calibrate this view again"
    return out


def active_files(root: Path, name: str, view: str) -> tuple[Path, Path, dict]:
    st = load_state(root, name)
    meta = _view(st, view)
    d = ref_dir(root, name)
    img_key = meta.get("active") or "clean"
    mask_key = "mask_ortho" if img_key == "ortho" else "mask"
    return d / meta[img_key], d / meta[mask_key], meta


def _scale_from(points, stud_distance, unit, w, h) -> float:
    """Pixels per stud from two normalised points `stud_distance` `unit`s apart (unit stud, plate or brick;
    the span is converted to studs: 1 stud = 20 LDU, 1 plate = 8, 1 brick = 24)."""
    if not points or len(points) != 2 or stud_distance is None:
        raise ValueError("calibrate needs px_per_stud= or points=[[x1, y1], [x2, y2]] (normalised 0..1) "
                         "with stud_distance= (the distance between them in `unit`: stud, plate or brick)")
    (ax, ay), (bx, by) = points
    dist = math.hypot((float(bx) - float(ax)) * w, (float(by) - float(ay)) * h)
    per = {"stud": 20.0, "plate": 8.0, "brick": 24.0}.get(str(unit).lower())
    if per is None:
        raise ValueError("unit is stud, plate or brick")
    ldu = float(stud_distance) * per
    if ldu <= 0 or dist <= 0:
        raise ValueError("points and stud_distance must be positive and apart")
    return dist / (ldu / 20.0)


def calibrate(root: Path, name: str, view: str = "front", points=None, stud_distance=None,
              unit: str = "stud", px_per_stud=None,
              points_vertical=None, stud_distance_vertical=None, unit_vertical: str = "stud",
              px_per_stud_y=None) -> dict:
    """Calibrate the photo scale. `points`/`stud_distance` (or `px_per_stud`) give pixels per stud across the
    photo; `points_vertical`/`stud_distance_vertical` (or `px_per_stud_y`) give it up the photo - a phone shot
    of a flat wall is often 3-8% off square, and the stud grid and levels then drift from one end to the other.
    Without a vertical pair the horizontal scale is used for both (isotropic)."""
    st = load_state(root, name)
    meta = _view(st, view)
    w, h = int(meta["width"]), int(meta["height"])
    if px_per_stud is not None:
        pps = float(px_per_stud)
    else:
        pps = _scale_from(points, stud_distance, unit, w, h)
    if pps <= 0:
        raise ValueError("px_per_stud must be positive")
    if px_per_stud_y is not None:
        pps_y = float(px_per_stud_y)
    elif points_vertical is not None or stud_distance_vertical is not None:
        pps_y = _scale_from(points_vertical, stud_distance_vertical, unit_vertical, w, h)
    else:
        pps_y = pps
    if pps_y <= 0:
        raise ValueError("px_per_stud_y must be positive")
    px_per_ldu = pps / 20.0
    px_per_plate = pps_y * 8.0 / 20.0
    _, mask_path, _ = active_files(root, name, view)
    mask = np.asarray(Image.open(mask_path).convert("L")) > 127
    x0, y0, x1, y1 = _bbox(mask)
    cal = {
        "px_per_stud": round(pps, 4), "px_per_stud_y": round(pps_y, 4),
        "px_per_ldu": round(px_per_ldu, 4),
        "px_per_plate": round(px_per_plate, 4),
        "anisotropy": round(pps_y / pps, 3),
        "content_bbox": [x0, y0, x1, y1],
        "width_studs": round((x1 - x0) / pps, 2),
        "height_plates": round((y1 - y0) / px_per_plate, 2),
        "height_studs": round((y1 - y0) / pps_y, 2),
    }
    if abs(pps_y / pps - 1.0) > 0.03:
        cal["note"] = (f"the vertical and horizontal scales differ by {abs(pps_y / pps - 1.0) * 100:.1f}% "
                       f"(anisotropy {cal['anisotropy']}): the grid uses both, but cells near the far end of the "
                       f"photo may drift - consider reference_add(rectify=...) or a second calibration pair")
    meta["calibration"] = cal
    save_state(root, name, st)
    return dict(view=view, **cal)


def grid(root: Path, name: str, view: str = "front", spacing: float = 1.0) -> dict:
    st = load_state(root, name)
    meta = _view(st, view)
    cal = meta.get("calibration")
    if not cal:
        raise ValueError("no calibration for this view: run reference_calibrate first")
    img_path, mask_path, _ = active_files(root, name, view)
    im = Image.open(img_path).convert("RGBA")
    mask = np.asarray(Image.open(mask_path).convert("L")) > 127
    x0, y0, x1, y1 = _bbox(mask)
    pps, ppp = float(cal["px_per_stud"]), float(cal["px_per_plate"])
    sp = max(1.0, float(spacing) * pps)
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    try:
        font = ImageFont.load_default(size=max(10, min(28, int(pps * 0.28))))
    except Exception:
        font = None
    # vertical stud lines from the content's left edge; horizontal plate lines from its bottom edge
    n_v, x = 0, float(x0)
    while x <= x1 + 0.5 and n_v < 400:
        dr.line([(x, y0), (x, y1)], fill=(0, 120, 255, 120), width=1)
        if font is not None and n_v % max(1, int(round(1))) == 0:
            dr.text((x + 2, max(0, y0 - 14)), str(int(round(n_v * spacing))), fill=(0, 80, 200, 220), font=font)
        x += sp
        n_v += 1
    n_h, y = 0, float(y1)
    while y >= y0 - 0.5 and n_h < 400:
        strong = (n_h % 3 == 0)
        dr.line([(x0, y), (x1, y)], fill=(255, 90, 0, 170) if strong else (255, 150, 60, 70),
                width=2 if strong else 1)
        if font is not None and strong:
            dr.text((max(0, x0 - 30), y - 12), str(int(round(n_h * spacing))), fill=(160, 60, 0, 220), font=font)
        y -= ppp * max(1.0, float(spacing))
        n_h += 1
    out = Image.alpha_composite(im, ov).convert("RGB")
    gp = ref_dir(root, name) / f"{slug(view)}_grid.png"
    out.save(gp)
    meta["grid"] = gp.name
    save_state(root, name, st)
    return dict(image=str(gp.resolve()), width=out.width, height=out.height,
                stud_spacing_px=round(sp, 2), level_spacing_px=round(ppp, 2),
                legend="blue vertical lines: studs (index from the content's left edge); orange horizontal "
                       "lines: plates (index from its bottom edge), strong every brick (3 plates)")


def crop(root: Path, name: str, view: str = "front", box=None, zoom: float = 2.0) -> dict:
    st = load_state(root, name)
    meta = _view(st, view)
    img_path, mask_path, _ = active_files(root, name, view)
    im = Image.open(img_path).convert("RGB")
    w, h = im.size
    if not box or len(box) != 4:
        raise ValueError("box=[x0, y0, x1, y1] normalised 0..1 of the active image")
    x0, y0, x1, y1 = [float(v) for v in box]
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        raise ValueError("box must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1")
    px = [int(round(x0 * w)), int(round(y0 * h)), int(round(x1 * w)), int(round(y1 * h))]
    c = im.crop(px)
    z = max(0.25, min(8.0, float(zoom)))
    cw, ch = max(1, int(round(c.width * z))), max(1, int(round(c.height * z)))
    if max(cw, ch) > 2000:
        k = 2000.0 / max(cw, ch)
        cw, ch = max(1, int(round(cw * k))), max(1, int(round(ch * k)))
    c = c.resize((cw, ch), Image.Resampling.LANCZOS)
    d = ref_dir(root, name)
    n = 1
    while (d / f"{slug(view)}_crop_{n:03d}.png").exists():
        n += 1
    cp = d / f"{slug(view)}_crop_{n:03d}.png"
    c.save(cp)
    out = dict(image=str(cp.resolve()), box=list(box), px_box=px, size=[cw, ch], zoom=z)
    cal = meta.get("calibration")
    if cal:
        pps = float(cal["px_per_stud"])
        out["stud_box"] = [round((px[0] - cal["content_bbox"][0]) / pps, 1),
                           round((cal["content_bbox"][3] - px[3]) / (float(cal["px_per_plate"])), 1),
                           round((px[2] - cal["content_bbox"][0]) / pps, 1),
                           round((cal["content_bbox"][3] - px[1]) / (float(cal["px_per_plate"])), 1)]
    return out


def colours(root: Path, name: str, view: str = "front", k: int = 8, lib_colours=None) -> dict:
    st = load_state(root, name)
    meta = _view(st, view)
    img_path, mask_path, _ = active_files(root, name, view)
    rgb = _balance(np.asarray(Image.open(img_path).convert("RGB"), dtype=np.float32),
                   meta.get("illuminant_gain"))
    mask = np.asarray(Image.open(mask_path).convert("L")) > 127
    pts = rgb[mask]
    if not len(pts):
        raise ValueError("no foreground pixels to sample colours from")
    rng = np.random.default_rng(0)
    if len(pts) > 20000:
        pts = pts[rng.choice(len(pts), 20000, replace=False)]
    k = max(1, min(int(k), 16, len(pts)))
    if k == 1:
        cent = pts.mean(0)[None]
    else:
        cent = [pts[0]]
        for _ in range(1, k):
            d = np.min(((pts[:, None, :] - np.array(cent)[None]) ** 2).sum(2), axis=1)
            cent.append(pts[int(np.argmax(d))])
        cent = np.array(cent, dtype=np.float32)
    for _ in range(16):
        d = ((pts[:, None, :] - cent[None]) ** 2).sum(2)
        lab = d.argmin(1)
        new = np.array([pts[lab == i].mean(0) if np.any(lab == i) else cent[i] for i in range(len(cent))])
        if np.allclose(new, cent, atol=0.5):
            cent = new
            break
        cent = new
    d = ((pts[:, None, :] - cent[None]) ** 2).sum(2)
    lab = d.argmin(1)
    out = []
    palette = []
    if lib_colours is not None:
        for c in getattr(lib_colours, "by_code", {}).values():
            if getattr(c, "alpha", 255) < 255 or str(c.name).lower().startswith("unknown"):
                continue
            palette.append((c.name, c.rgb))
    for i, c in enumerate(cent):
        share = float(np.mean(lab == i))
        if share < 0.002:
            continue
        r, g, b = [int(round(max(0, min(255, v)))) for v in c]
        ranked = sorted(((math.sqrt((r - prgb[0]) ** 2 + (g - prgb[1]) ** 2 + (b - prgb[2]) ** 2), nm, prgb)
                         for nm, prgb in palette), key=lambda t: t[0])
        row = {"rgb": [r, g, b], "hex": f"#{r:02X}{g:02X}{b:02X}", "share": round(share, 3)}
        if ranked:
            dist, nm, prgb = ranked[0]
            near = [dict(colour=nm_, distance=round(d_, 1)) for d_, nm_, _ in ranked
                    if d_ <= dist + 35.0][:3]
            row.update(ldraw_colour=nm, ldraw_hex="#%02X%02X%02X" % prgb,
                       distance=round(dist, 1), candidates=near,
                       ambiguous=bool(len(near) > 1 and near[1]["distance"] - near[0]["distance"] <= 5.0))
        out.append(row)
    out.sort(key=lambda x: -x["share"])
    return dict(view=view, clusters=out[:k],
                white_balance_applied=bool(meta.get("illuminant_gain")),
                note="verify a colour with colours(part=...) and parts_search(..., colour=...); a cluster whose "
                     "two nearest LDraw colours are within 5 units is marked ambiguous - pick with the part's "
                     "known colours")


def inventory_update(root: Path, name: str, add=None, remove=None, clear: bool = False) -> list[dict]:
    st = load_state(root, name)
    inv = list(st.get("inventory") or [])
    if clear:
        inv = []
    if remove:
        keys = set()
        for r in remove:
            if isinstance(r, dict):
                keys.add((str(r.get("part", "")).lower(), r.get("color", r.get("colour"))))
            else:
                p, _, c = str(r).partition(":")
                keys.add((p.lower().strip(), c.strip() or None))
        def gone(e):
            for p, c in keys:
                if p == str(e.get("part", "")).lower() and (c is None or c == e.get("color_code") or
                                                             str(c).lower() == str(e.get("color", "")).lower()):
                    return True
            return False
        inv = [e for e in inv if not gone(e)]
    for a in (add or []):
        if not isinstance(a, dict):
            raise ValueError("inventory add entries are {part, color, count, evidence?} dicts")
        part = str(a.get("part", "")).strip()
        if not part:
            raise ValueError("inventory entry without a part")
        count = int(a.get("count", 1))
        if count < 1:
            raise ValueError(f"inventory {part}: count must be at least 1")
        entry = {k: a[k] for k in ("part", "title", "color", "color_code", "evidence") if a.get(k) is not None}
        entry["count"] = count
        found = None
        for e in inv:
            if str(e.get("part", "")).lower() == part.lower() and e.get("color_code") == entry.get("color_code"):
                found = e
                break
        if found is not None:
            found.update(entry)
        else:
            inv.append(entry)
    st["inventory"] = inv
    save_state(root, name, st)
    return inv


def inventory_diff(inv: list[dict], bom_rows: list[dict]) -> dict:
    """Target inventory vs the model's parts list (Session.bom()): rows with placed/missing, plus extras."""
    placed: dict = {}
    for r in bom_rows or []:
        k = (str(r.get("part", "")).lower(), int(r.get("color", 0)))
        placed[k] = placed.get(k, 0) + int(r.get("count", 0))
    rows, used = [], set()
    target_total = 0
    for e in inv or []:
        k = (str(e.get("part", "")).lower(), int(e.get("color_code", -1)))
        n = int(e.get("count", 0))
        target_total += n
        got = placed.get(k, 0) if k in placed else 0
        if k in placed:
            used.add(k)
        rows.append(dict(part=e.get("part"), title=e.get("title", ""), color=e.get("color"),
                         color_code=e.get("color_code"), target=n, placed=got, missing=max(0, n - got),
                         over=max(0, got - n), evidence=e.get("evidence", "")))
    extras = []
    for (p, c), n in placed.items():
        if (p, c) in used:
            continue
        extras.append(dict(part=p, color_code=c, placed=n))
    placed_total = sum(r["placed"] for r in rows)
    return dict(rows=rows, extras=extras, target_total=target_total, placed_total=placed_total,
                missing_total=sum(r["missing"] for r in rows),
                matched_total=sum(min(r["placed"], r["target"]) for r in rows))


def _crop_mask_box(rgb: Image.Image, mask: np.ndarray):
    x0, y0, x1, y1 = _bbox(mask)
    return rgb.crop((x0, y0, x1, y1)), mask[y0:y1, x0:x1]


def compare(ref_img: Path, ref_mask: Path, model_png: Path, out_png: Path,
            min_iou: float = 0.55, balance=None) -> dict:
    """Compare a model render with the reference: silhouette IoU after each is cropped to its own content
    box and the render is fitted to the reference box, colour difference on the overlap, aspect ratios; writes
    a side-by-side + overlay PNG with the scores on it. `balance` is the white-balance gain (from the photo's
    paper backdrop) applied to the reference before the colour difference is measured."""
    ref = Image.open(ref_img).convert("RGB")
    if balance:
        ref = Image.fromarray(_balance(np.asarray(ref, dtype=np.float32), balance).astype(np.uint8), "RGB")
    rmask = np.asarray(Image.open(ref_mask).convert("L")) > 127
    ren = Image.open(model_png).convert("RGB")
    mmask = _foreground(ren)
    rc, rm = _crop_mask_box(ref, rmask)
    mc, mm = _crop_mask_box(ren, mmask)
    W, H = rc.size
    mr = mc.resize((W, H), Image.Resampling.LANCZOS)
    mmr = np.asarray(Image.fromarray((mm.astype(np.uint8) * 255), "L").resize((W, H), Image.Resampling.NEAREST)) > 127
    inter = int(np.logical_and(rm, mmr).sum())
    union = int(np.logical_or(rm, mmr).sum())
    iou = inter / union if union else 0.0
    both = np.logical_and(rm, mmr)
    ref_a = np.asarray(rc, dtype=np.float32)
    ren_a = np.asarray(mr, dtype=np.float32)
    mae = float(np.abs(ref_a - ren_a)[both].mean()) if both.any() else 255.0
    ref_aspect = rc.width / max(1, rc.height)
    ren_aspect = mc.width / max(1, mc.height)
    aspect_diff = abs(ref_aspect - ren_aspect)
    # panels: reference, render, overlay (red reference-only, blue render-only, green both)
    def fit(im: Image.Image) -> Image.Image:
        c = Image.new("RGB", (PANEL, PANEL), (255, 255, 255))
        k = min((PANEL - 8) / im.width, (PANEL - 8) / im.height)
        w2, h2 = max(1, int(round(im.width * k))), max(1, int(round(im.height * k)))
        c.paste(im.resize((w2, h2), Image.Resampling.LANCZOS), ((PANEL - w2) // 2, (PANEL - h2) // 2))
        return c
    over = np.full((H, W, 3), 255, np.uint8)
    over[rm & ~mmr] = (232, 88, 88)
    over[mmr & ~rm] = (88, 120, 232)
    over[both] = (96, 180, 110)
    canvas = Image.new("RGB", (PANEL * 3 + 16, PANEL + 46), (245, 245, 245))
    canvas.paste(fit(rc), (4, 20))
    canvas.paste(fit(mc), (PANEL + 8, 20))
    canvas.paste(fit(Image.fromarray(over, "RGB")), (PANEL * 2 + 12, 20))
    scores = (f"IoU {iou:.3f} (min {float(min_iou):.2f})   colour MAE {mae:.1f}   aspect diff {aspect_diff:.3f}"
              + ("   colour-balanced from the paper backdrop" if balance else ""))
    try:
        dr = ImageDraw.Draw(canvas)
        font = ImageFont.load_default(size=14)
        dr.text((6, 3), "reference", fill=(20, 20, 20), font=font)
        dr.text((PANEL + 10, 3), "model render", fill=(20, 20, 20), font=font)
        dr.text((PANEL * 2 + 14, 3), "overlay (red ref only, blue model only, green both)", fill=(20, 20, 20), font=font)
        dr.text((6, PANEL + 24), scores, fill=(20, 20, 20), font=font)
    except Exception as e:      # (the picture stands without its labels: a font may be missing)
        print(f"warning (brickcad): compare image labels not drawn: {type(e).__name__}: {e}", file=sys.stderr)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    return dict(silhouette_iou=round(iou, 3),
                colour_mae=round(mae, 1),
                colour_balanced=bool(balance),
                ref_aspect=round(ref_aspect, 3), render_aspect=round(ren_aspect, 3),
                aspect_diff=round(aspect_diff, 3),
                ref_px=list(rc.size), render_px=list(mc.size),
                ref_mean_rgb=[int(round(v)) for v in ref_a[rm].mean(0)] if rm.any() else None,
                render_mean_rgb=[int(round(v)) for v in np.asarray(mc, dtype=np.float32)[mm].mean(0)] if mm.any() else None,
                image=str(out_png.resolve()), min_iou=float(min_iou),
                **{"passed": bool(iou >= float(min_iou))})
