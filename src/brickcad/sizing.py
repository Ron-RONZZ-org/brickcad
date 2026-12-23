"""Box and bag dimensions: piece-count tiers with a model bounding-box sanity floor."""
from __future__ import annotations

from . import artkit

SIZE_TIERS = (
    (150, (140.0, 120.0, 40.0)),
    (350, (190.0, 140.0, 45.0)),
    (700, (260.0, 190.0, 60.0)),
    (1200, (380.0, 260.0, 70.0)),
    (2500, (480.0, 370.0, 90.0)),
    (5000, (580.0, 480.0, 120.0)),
)


def _roundup5(v: float) -> float:
    return float(int((v + 4.999999) // 5) * 5)


def parse_size(size, default=None):
    if size is None:
        return tuple(default) if default else None
    if isinstance(size, (tuple, list)):
        if len(size) != 3:
            raise ValueError(f"size needs (width_mm, height_mm, depth_mm), not {size!r}")
        vals = tuple(float(v) for v in size)
        if any(v <= 0 for v in vals):
            raise ValueError(f"size {size!r}: dimensions must be positive")
        return vals
    s = str(size).strip().lower()
    if s in ("small", "medium", "large", "xl"):
        idx = {"small": 0, "medium": 2, "large": 3, "xl": 5}[s]
        return SIZE_TIERS[idx][1]
    cleaned = s.replace("\u00d7", "x").replace("*", "x").replace(",", "x").replace(" ", "x")
    parts = [p for p in cleaned.split("x") if p]
    if len(parts) != 3:
        raise ValueError(f"size {size!r}: use WxHxD in mm, e.g. 380x260x70")
    vals = tuple(float(p) for p in parts)
    if any(v <= 0 for v in vals):
        raise ValueError(f"size {size!r}: dimensions must be positive")
    return vals


def _tier_size(pieces_n: int):
    p = int(pieces_n or 0)
    for limit, dims in SIZE_TIERS:
        if p <= limit:
            return dims, "pieces"
    vol = 1.6e6 + 5.5e3 * p
    w, h, d = SIZE_TIERS[-1][1]
    base_vol = w * h * d
    f = (vol / base_vol) ** (1.0 / 3.0)
    return (round(w * f / 10) * 10.0, round(h * f / 10) * 10.0, round(d * f / 10) * 10.0), "pieces"


def box_size_mm(session, model=None, pieces_n: int | None = None, size=None, box_size_prop=None,
                pack_factor: float = 1.5, swap_wh: bool = False) -> dict:
    """Box/bag dimensions in mm with a model-bounding-box sanity floor."""
    warnings = []
    if size is not None:
        w, h, d = parse_size(size)
        source = "explicit"
        clamped = False
    elif box_size_prop:
        w, h, d = parse_size(box_size_prop)
        source = "property"
        clamped = False
    else:
        (w, h, d), source = _tier_size(pieces_n or 0)
        if swap_wh:
            w, h = h, w
        clamped = False
    bbox = artkit.model_bbox_mm(session, model)
    bb_vol = bbox[0] * bbox[1] * bbox[2]
    req_vol = max(w * h * d, float(pack_factor) * bb_vol)
    fits = True
    if bbox[0] > 0 and bbox[1] > 0 and bbox[2] > 0:
        sbb = sorted(bbox)
        sb = sorted((w, h, d))
        dim_ratio = max((sbb[i] * 1.05) / max(sb[i], 1e-9) for i in range(3))
        vol_ratio = (req_vol / max(w * h * d, 1e-9)) ** (1.0 / 3.0)
        factor = max(1.0, dim_ratio, vol_ratio)
        fits = factor <= 1.0 + 1e-9
        if source == "explicit":
            if not fits:
                warnings.append(f"the model bounding box {bbox[0]:.0f}x{bbox[1]:.0f}x{bbox[2]:.0f} mm "
                                f"does not fit the requested box {w:.0f}x{h:.0f}x{d:.0f} mm")
        else:
            if factor > 1.0:
                for _ in range(4):
                    w, h, d = (_roundup5(v * factor) for v in (w, h, d))
                    sbb = sorted(bbox)
                    sb = sorted((w, h, d))
                    dim_ratio = max((sbb[i] * 1.05) / max(sb[i], 1e-9) for i in range(3))
                    vol_ratio = (max(w * h * d, float(pack_factor) * bb_vol) / max(w * h * d, 1e-9)) ** (1.0 / 3.0)
                    factor = max(1.0, dim_ratio, vol_ratio)
                    if factor <= 1.0 + 1e-9:
                        break
                clamped = True
                source = f"{source}_clamped_by_model"
                fits = True
    return dict(size_mm=(w, h, d), source=source, clamped=clamped, model_bbox_mm=bbox,
                bbox_volume_mm3=bb_vol, pack_factor=float(pack_factor), fits_model=fits,
                warnings=warnings)
