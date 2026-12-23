"""3-D mock-ups of printed packaging: a closed set box or an open gusseted paper bag."""
from __future__ import annotations

import warnings

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter

PREVIEW_MODES = ("box", "bag")
BAG_TOP_WARNING = "bag mode has no top: top artwork is ignored"


def _homography_coeffs(dst, src):
    A, B = [], []
    for (x, y), (u, v) in zip(dst, src):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        B.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        B.append(v)
    sol = np.linalg.solve(np.asarray(A, float), np.asarray(B, float))
    return tuple(float(v) for v in sol)


def _warp_to_quad(src_img, dst_quad, out_size, shade=1.0, flip_v=False):
    im = src_img.convert("RGB")
    if flip_v:
        im = im.transpose(Image.FLIP_TOP_BOTTOM)
    if shade != 1.0:
        im = ImageEnhance.Brightness(im).enhance(shade)
    scale = max(1.0, max(im.width, im.height) / 1600.0)
    if scale > 1.0:
        im = im.resize((max(1, int(im.width / scale)), max(1, int(im.height / scale))), Image.LANCZOS)
    src_q = [(0, 0), (im.width, 0), (im.width, im.height), (0, im.height)]
    # Pillow PERSPECTIVE maps output -> input: solve inverse from dst -> src
    coeffs = _homography_coeffs(dst_quad, src_q)
    warped = im.transform(out_size, Image.PERSPECTIVE, coeffs, Image.BICUBIC)
    mask = Image.new("L", out_size, 0)
    ImageDraw.Draw(mask).polygon(dst_quad, fill=255)
    out = Image.new("RGBA", out_size, (0, 0, 0, 0))
    out.paste(warped, (0, 0), mask)
    return out


def _contact_shadow(bg, ellipse, blur=26):
    sh = Image.new("RGBA", bg.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).ellipse(ellipse, fill=(0, 0, 0, 105))
    return Image.alpha_composite(bg.convert("RGBA"), sh.filter(ImageFilter.GaussianBlur(blur))).convert("RGB")


def _overlay_polygon(img, points, fill):
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(layer).polygon(points, fill=fill)
    return Image.alpha_composite(img.convert("RGBA"), layer)


def _draw_outline(img, points, colour, width=2, closed=True):
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    pts = list(points) + ([points[0]] if closed else [])
    d.line(pts, fill=colour, width=width, joint="curve")
    return Image.alpha_composite(img.convert("RGBA"), layer)


def _bezier(p0, p1, p2, p3, steps=48):
    pts = []
    for i in range(steps + 1):
        t = i / steps
        u = 1.0 - t
        x = u ** 3 * p0[0] + 3 * u ** 2 * t * p1[0] + 3 * u * t ** 2 * p2[0] + t ** 3 * p3[0]
        y = u ** 3 * p0[1] + 3 * u ** 2 * t * p1[1] + 3 * u * t ** 2 * p2[1] + t ** 3 * p3[1]
        pts.append((x, y))
    return pts


def _draw_cord(img, points, colour, outline, width):
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.line(points, fill=outline, width=width + 3, joint="curve")
    d.line(points, fill=colour, width=width, joint="curve")
    hi = tuple(min(255, c + 45) for c in colour)
    d.line(points, fill=hi + (170,), width=max(1, width // 3), joint="curve")
    return Image.alpha_composite(img.convert("RGBA"), layer)


def _render_box(front, side, top, W_mm, H_mm, D_mm, out_path):
    out_w, out_h = 1500, 1100
    bg = Image.new("RGB", (out_w, out_h), (238, 240, 243))
    fw = 820
    fh = max(120, int(fw * H_mm / max(W_mm, 1e-6)))
    if fh > 760:
        fh = 760
        fw = max(120, int(fh * W_mm / max(H_mm, 1e-6)))
    dx = max(80, int(420 * D_mm / max(W_mm, 1e-6)))
    dy = max(40, int(dx * 0.32))
    x0 = (out_w - fw - dx) // 2
    y0 = (out_h - fh) // 2 + dy // 2
    f_quad = [(x0, y0), (x0 + fw, y0), (x0 + fw, y0 + fh), (x0, y0 + fh)]
    s_quad = [(x0 + fw, y0), (x0 + fw + dx, y0 - dy), (x0 + fw + dx, y0 + fh - dy), (x0 + fw, y0 + fh)]
    t_quad = [(x0, y0), (x0 + fw, y0), (x0 + fw + dx, y0 - dy), (x0 + dx, y0 - dy)]
    bg = _contact_shadow(bg, [x0, y0 + fh - 40, x0 + fw + dx + 40, y0 + fh + 60], blur=28)
    layers = [
        _warp_to_quad(top, t_quad, bg.size, shade=0.93, flip_v=True),
        _warp_to_quad(side, s_quad, bg.size, shade=0.80),
        _warp_to_quad(front, f_quad, bg.size, shade=1.0),
    ]
    out = bg.convert("RGBA")
    for layer in layers:
        out = Image.alpha_composite(out, layer)
    out.convert("RGB").save(out_path, "PNG")
    return str(out_path)


def _render_bag(front, side, W_mm, H_mm, D_mm, out_path, hem_mm=30.0, bottom_mm=None, palette=None):
    """An open gusseted paper bag: printed front + pleated gusset, paper hem rim, dark mouth, bottom fold."""
    out_w, out_h = 1200, 1100
    bg = Image.new("RGB", (out_w, out_h), (238, 240, 243))
    fw = 600
    fh = max(120, int(fw * H_mm / max(W_mm, 1e-6)))
    if fh > 700:
        fh = 700
        fw = max(160, int(fh * W_mm / max(H_mm, 1e-6)))
    dx = max(70, int(fw * D_mm / max(W_mm, 1e-6) * 0.62))
    dy = max(18, int(dx * 0.24))
    handle_h = max(80, int(fh * 0.25))
    x0 = (out_w - fw - dx) // 2
    y0 = (out_h - fh - dy - handle_h) // 2 + handle_h + dy // 2 + 10

    taper = max(6, int(fw * 0.03))
    A = (x0 + taper, y0)
    B = (x0 + fw - taper, y0)
    C = (x0 + fw - taper + dx, y0 - dy)
    D = (x0 + taper + dx, y0 - dy)
    Ab = (x0, y0 + fh)
    Bb = (x0 + fw, y0 + fh)
    Cb = (x0 + fw + dx, y0 + fh - dy)
    fold_in = max(10, int(fw * 0.05))
    notch_mid = ((B[0] + C[0]) / 2 - fold_in, (B[1] + C[1]) / 2 + max(22, int(dy * 1.6)))
    mid_bot = ((Bb[0] + Cb[0]) / 2 - fold_in, (Bb[1] + Cb[1]) / 2)

    bg = _contact_shadow(bg, [x0 - 15, y0 + fh - 28, x0 + fw + dx + 45, y0 + fh + 58], blur=26)
    out = bg.convert("RGBA")

    paper = tuple(palette.card) if palette is not None else (236, 231, 221)
    paper_edge = tuple(max(0, c - 34) for c in paper)
    deep_inside = (31, 28, 36)

    # open mouth: dark cavity, with the inner back wall (vertical paper wall + folded hem) visible through it
    outer = [A, B, C, D]
    mouth_mask = Image.new("L", bg.size, 0)
    ImageDraw.Draw(mouth_mask).polygon(outer, fill=255)
    cavity_layer = Image.new("RGBA", bg.size, (0, 0, 0, 0))
    cavity_layer.paste(Image.new("RGB", bg.size, deep_inside), (0, 0), mouth_mask)
    out = Image.alpha_composite(out, cavity_layer)

    y_top, y_bot = y0 - dy, y0
    wall_mask = Image.new("L", bg.size, 0)
    ImageDraw.Draw(wall_mask).polygon([D, C, (C[0], y_bot), (D[0], y_bot)], fill=255)
    wall_mask = ImageChops.multiply(wall_mask, mouth_mask)
    hem_vis = max(3, min(dy // 2, int(fh * hem_mm / max(H_mm, 1e-6) * 0.16)))
    hem_band = y_top + hem_vis
    wall_mid = tuple(int(round(paper[i] * 0.40 + deep_inside[i] * 0.60)) for i in range(3))
    wall_deep = tuple(int(round(paper[i] * 0.16 + deep_inside[i] * 0.84)) for i in range(3))
    hem_shade = tuple(int(round(paper[i] * 0.82)) for i in range(3))
    grad = Image.new("RGB", bg.size, wall_deep)
    gd = ImageDraw.Draw(grad)
    for y in range(max(0, y_top), min(out_h, y_bot + 1)):
        if y <= hem_band:
            t = (y - y_top) / max(1, hem_band - y_top)
            col = tuple(int(round(hem_shade[i] * (1 - t) + wall_mid[i] * t)) for i in range(3))
        else:
            t = (y - hem_band) / max(1, y_bot - hem_band)
            col = tuple(int(round(wall_mid[i] * (1 - t) + wall_deep[i] * t)) for i in range(3))
        gd.line([(0, y), (out_w, y)], fill=col)
    wall_layer = Image.new("RGBA", bg.size, (0, 0, 0, 0))
    wall_layer.paste(grad, (0, 0), wall_mask)
    out = Image.alpha_composite(out, wall_layer)

    # twisted-paper handles: the back pair attached inside the back rim, the front pair inside the front rim
    cord = tuple(max(0, min(255, int(c * 0.80 + 20))) for c in paper)
    cord_dark = tuple(max(0, int(c * 0.48)) for c in paper)
    cord_w = max(5, fw // 90)
    hb_l = (D[0] + (C[0] - D[0]) * 0.24, D[1] + 6)
    hb_r = (D[0] + (C[0] - D[0]) * 0.76, D[1] + 6)
    back_pts = _bezier(hb_l, (hb_l[0] - 18, hb_l[1] - handle_h * 1.35),
                       (hb_r[0] + 18, hb_r[1] - handle_h * 1.35), hb_r)
    out = _draw_cord(out, back_pts, tuple(int(c * 0.82) for c in cord), cord_dark, cord_w)
    hf_l = (A[0] + (B[0] - A[0]) * 0.24, y0 + 6)
    hf_r = (A[0] + (B[0] - A[0]) * 0.76, y0 + 6)
    front_pts = _bezier(hf_l, (hf_l[0] - 18, hf_l[1] - handle_h * 1.35),
                        (hf_r[0] + 18, hf_r[1] - handle_h * 1.35), hf_r)
    out = _draw_cord(out, front_pts, cord, cord_dark, cord_w)

    # printed faces
    out = Image.alpha_composite(out, _warp_to_quad(side, [B, C, Cb, Bb], bg.size, shade=0.86))
    out = Image.alpha_composite(out, _warp_to_quad(front, [A, B, Bb, Ab], bg.size, shade=1.0))

    # gusset pleat: the back half sits in shade, the fold dips into a V at the mouth
    out = _overlay_polygon(out, [notch_mid, C, Cb, mid_bot], (0, 0, 0, 55))
    out = _overlay_polygon(out, [B, notch_mid, mid_bot, Bb], (255, 255, 255, 14))
    out = _overlay_polygon(out, [B, C, notch_mid], deep_inside + (255,))

    # bottom fold band (a narrow crease above the base)
    band = max(8, min(int(fh * 0.05), int(fh * bottom_mm / max(H_mm, 1e-6) * 0.25)))
    bottom_y = y0 + fh - band
    out = _overlay_polygon(out, [(x0, bottom_y), (x0 + fw, bottom_y),
                                 (x0 + fw + dx, bottom_y - dy), (x0 + dx, bottom_y - dy)],
                           (0, 0, 0, 24))

    # edges, creases and top rim
    out = _draw_outline(out, [D, C], paper_edge + (255,), width=3)
    out = _draw_outline(out, [D, A], paper_edge + (200,), width=2, closed=False)
    out = _draw_outline(out, [C, B], paper_edge + (200,), width=2, closed=False)
    out = _draw_outline(out, [D, (D[0], y0)], (40, 36, 44, 60), width=2, closed=False)
    out = _draw_outline(out, [A, B, Bb, Ab], (30, 30, 36, 65), width=2)
    out = _draw_outline(out, [B, C, Cb, Bb], (30, 30, 36, 85), width=2)
    out = _draw_outline(out, [notch_mid, mid_bot], (25, 22, 30, 120), width=max(2, fw // 200))
    out = _draw_outline(out, [Bb, mid_bot, Cb], (25, 22, 30, 80), width=2, closed=False)
    out = _draw_outline(out, [A, B], (235, 230, 225, 120), width=2, closed=False)
    out = _draw_outline(out, [(B[0], bottom_y), (Bb[0], bottom_y)], (0, 0, 0, 50), width=2)
    out = _draw_outline(out, [(B[0] + dx * 0.5, bottom_y), (mid_bot[0], bottom_y - dy * 0.5)],
                        (0, 0, 0, 35), width=2)

    out.convert("RGB").save(out_path, "PNG")
    return str(out_path)


def make_packaging_preview(front, side, W_mm, H_mm, D_mm, out_path, *,
                           mode="box", top=None, hem_mm=None, bottom_mm=None,
                           palette=None) -> dict:
    """Draw the 3-D packaging mock-up and return ``{"path", "mode", "warnings"}``.

    mode="box" draws the closed carton (front, side and top); top artwork is required.
    mode="bag" draws an open gusseted paper bag (front, pleated gusset, hem rim and open mouth);
    a bag has no top, so passing `top` warns that the top artwork is ignored.
    """
    mode = str(mode or "box").strip().lower()
    if mode not in PREVIEW_MODES:
        raise ValueError(f"unknown packaging preview mode {mode!r}: use one of " + ", ".join(PREVIEW_MODES))
    warnings_out = []
    if mode == "bag":
        if top is not None:
            warnings_out.append(BAG_TOP_WARNING)
            warnings.warn(BAG_TOP_WARNING, UserWarning, stacklevel=2)
        hem = 30.0 if hem_mm is None else float(hem_mm)
        bottom = max(25.0, float(D_mm) * 0.55) if bottom_mm is None else float(bottom_mm)
        _render_bag(front, side, W_mm, H_mm, D_mm, out_path, hem_mm=hem, bottom_mm=bottom,
                    palette=palette)
    else:
        if top is None:
            raise ValueError("box mode needs top artwork; pass top=...")
        _render_box(front, side, top, W_mm, H_mm, D_mm, out_path)
    return {"path": str(out_path), "mode": mode, "warnings": warnings_out}
