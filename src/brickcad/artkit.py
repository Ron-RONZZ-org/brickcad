"""Shared helpers for cover/box/bag artwork: asset resolution, image loading, piece counts, colours."""
from __future__ import annotations

import io
import shutil
import subprocess
from pathlib import Path

from . import properties as _properties

LDU_MM = 0.4                    # 1 LDU = 0.4 mm (LDraw real-world scale)


def asset_bases(session, out_path: Path) -> list[Path]:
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
            bases.append(Path(out_path).resolve().parent)
        except OSError:
            pass
    bases.append(Path.cwd())
    seen, out = set(), []
    for b in bases:
        if str(b) not in seen:
            seen.add(str(b))
            out.append(b)
    return out


def resolve_asset(session, value: str, out_path: Path, what: str = "logo") -> Path:
    p = Path(str(value)).expanduser()
    if p.is_absolute():
        if p.is_file():
            return p
        raise FileNotFoundError(f"no {what} file {p}")
    tried = []
    for base in asset_bases(session, out_path):
        cand = base / p
        tried.append(str(cand))
        if cand.is_file():
            return cand.resolve()
    raise FileNotFoundError(f"no {what} file {value!r}; looked in: " + ", ".join(tried[:6]))


def fit_contain(im, max_w: int, max_h: int):
    from PIL import Image
    if max_w < 1 or max_h < 1:
        raise ValueError("logo box is too small")
    scale = min(max_w / max(im.width, 1), max_h / max(im.height, 1))
    if abs(scale - 1.0) < 1e-6:
        return im
    w = max(1, round(im.width * scale))
    h = max(1, round(im.height * scale))
    return im.resize((w, h), Image.LANCZOS)


def read_image(path: Path, max_w: int, max_h: int, what: str = "logo"):
    """Load an image (PNG/JPEG/WebP or SVG via rsvg-convert) as RGBA fitted to max_w x max_h."""
    from PIL import Image
    suffix = path.suffix.lower()
    if suffix in (".svg", ".svgz"):
        exe = shutil.which("rsvg-convert")
        if not exe:
            raise ValueError(f"an SVG {what} ({path}) needs rsvg-convert (librsvg2-bin) on the PATH; "
                             f"save the {what} as PNG, JPEG or WebP instead")
        try:
            r = subprocess.run([exe, "-f", "png", "-w", str(int(max_w)), "-h", str(int(max_h)), "-a", str(path)],
                               capture_output=True, timeout=60)
        except (OSError, subprocess.SubprocessError) as e:
            raise ValueError(f"could not run rsvg-convert for {path}: {e}") from e
        if r.returncode != 0 or not r.stdout:
            err = r.stderr.decode("utf-8", "replace").strip()[:300]
            raise ValueError(f"could not render SVG {what} {path}: {err or 'rsvg-convert produced no image'}")
        try:
            im = Image.open(io.BytesIO(r.stdout)).convert("RGBA")
            im.load()
        except (OSError, ValueError) as e:
            raise ValueError(f"rsvg-convert did not produce a readable PNG for {path}: {e}") from e
        return fit_contain(im, max_w, max_h)
    if not path.is_file():
        raise FileNotFoundError(f"no {what} file {path}")
    try:
        src = Image.open(path)
        src.load()
        im = src.convert("RGBA")
    except (OSError, ValueError) as e:
        raise ValueError(f"{what} {path}: not a picture Pillow can read ({e}); use PNG, JPEG, WebP or SVG") from e
    return fit_contain(im, max_w, max_h)


def piece_count(session, model=None, override=None, props=None) -> tuple[int | None, str]:
    """Physical piece count: sum of BOM counts, without print-yourself stickers; override wins."""
    if override is not None:
        if override == "" or override is False:
            return None, "hidden"
        val = _properties.clean(override, "pieces")
        if val is None:
            return None, "hidden"
        return int(val), "argument"
    props = props if props is not None else session.properties(model)
    if props.get("pieces"):
        try:
            return int(props["pieces"]), "property"
        except (TypeError, ValueError):
            raise ValueError(f"pieces property {props['pieces']!r}: a whole number of pieces")
    try:
        rows = session.bom(model)
    except Exception:
        raise
    total = sum(int(r.get("count", 0)) for r in rows if not r.get("print_yourself"))
    return int(total), "computed"


def resolve_colour(spec, palette, default=None):
    """A colour spec (palette role, #RRGGBB/#RGB, or RGB tuple) as an (r, g, b) tuple."""
    if spec is None:
        if default is None:
            raise ValueError("no colour given and no default")
        return tuple(default)
    if isinstance(spec, (tuple, list)) and len(spec) >= 3:
        return tuple(int(v) for v in spec[:3])
    s = str(spec).strip()
    if s.lower() in _properties.COLOUR_NAMES:
        return tuple(getattr(palette, s.lower()))
    if s.startswith("#"):
        h = s[1:]
        if len(h) == 3:
            h = "".join(c * 2 for c in h)
        if len(h) == 6:
            return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
    raise ValueError(f"unknown colour {spec!r}: use a palette name ({', '.join(_properties.COLOUR_NAMES)}) or #RRGGBB")


def inherit_colour(colour, background):
    """Readable text colour for a solid plate: dark text on light plate and vice versa."""
    from .backgrounds import luma_rgb, contrast
    fg = tuple(colour)
    bg = tuple(background)
    if contrast(float(luma_rgb(tuple(v / 255.0 for v in fg))),
                float(luma_rgb(tuple(v / 255.0 for v in bg)))) >= 4.5:
        return fg
    l = float(luma_rgb(tuple(v / 255.0 for v in bg)))
    return (20, 20, 20) if l > 0.45 else (255, 255, 255)


def model_bbox_mm(session, model=None) -> tuple[float, float, float]:
    """The model's bounding box in millimetres (width, height, depth), 0 for an empty model."""
    import numpy as np
    mname = session._model_name(model) if model else session.main
    try:
        insts, _ = session._instances_of(mname)
    except Exception:
        return (0.0, 0.0, 0.0)
    scope = session.doc().scope
    lo_all = np.array([np.inf, np.inf, np.inf])
    hi_all = -lo_all
    any_pts = False
    for ins in insts:
        if getattr(ins, "role", "") == "decor":
            continue
        f = scope.flat(ins.part)
        if f is None or not len(getattr(f, "tris", ())):
            continue
        try:
            lo, hi = f.bbox()
        except Exception:
            continue
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        pts = corners @ ins.m[:3, :3].T + ins.m[:3, 3]
        lo_all = np.minimum(lo_all, pts.min(0))
        hi_all = np.maximum(hi_all, pts.max(0))
        any_pts = True
    if not any_pts:
        return (0.0, 0.0, 0.0)
    d = np.maximum(0.0, hi_all - lo_all) * LDU_MM
    return (float(d[0]), float(d[1]), float(d[2]))
