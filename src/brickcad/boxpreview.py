"""A 3-D perspective mock-up of a box from its front, side and top panel artwork."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter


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


def make_preview(front, side, top, W_mm, H_mm, D_mm, out_path):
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
    sh = Image.new("RGBA", bg.size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(sh)
    sd.ellipse([x0, y0 + fh - 40, x0 + fw + dx + 40, y0 + fh + 60], fill=(0, 0, 0, 110))
    bg = Image.alpha_composite(bg.convert("RGBA"), sh.filter(ImageFilter.GaussianBlur(28))).convert("RGB")
    layers = [
        _warp_to_quad(top, t_quad, bg.size, shade=0.93, flip_v=True),
        _warp_to_quad(side, s_quad, bg.size, shade=0.80),
        _warp_to_quad(front, f_quad, bg.size, shade=1.0),
    ]
    out = bg.convert("RGBA")
    for l in layers:
        out = Image.alpha_composite(out, l)
    out.convert("RGB").save(out_path, "PNG")
    return str(out_path)


def make_bag_preview(front, side, W_mm, H_mm, D_mm, out_path):
    """A 3-D paper-bag mock-up from the front and gusset panel artwork (front + receding gusset)."""
    out_w, out_h = 1200, 1100
    bg = Image.new("RGB", (out_w, out_h), (238, 240, 243))
    fw = 700
    fh = max(120, min(int(fw * H_mm / max(W_mm, 1e-6)), 860))
    if fh == 860:
        fw = max(120, int(fh * W_mm / max(H_mm, 1e-6)))
    dx = max(60, int(300 * D_mm / max(W_mm, 1e-6)))
    dy = max(20, int(dx * 0.10))
    x0 = (out_w - fw - dx) // 2
    y0 = (out_h - fh) // 2 + dy // 2
    f_quad = [(x0, y0), (x0 + fw, y0), (x0 + fw, y0 + fh), (x0, y0 + fh)]
    s_quad = [(x0 + fw, y0), (x0 + fw + dx, y0 - dy), (x0 + fw + dx, y0 + fh - dy), (x0 + fw, y0 + fh)]
    # soft contact shadow
    sh = Image.new("RGBA", bg.size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(sh)
    sd.ellipse([x0 - 10, y0 + fh - 30, x0 + fw + dx + 30, y0 + fh + 50], fill=(0, 0, 0, 100))
    bg = Image.alpha_composite(bg.convert("RGBA"), sh.filter(ImageFilter.GaussianBlur(24))).convert("RGB")
    out = bg.convert("RGBA")
    out = Image.alpha_composite(out, _warp_to_quad(side, s_quad, bg.size, shade=0.80))
    out = Image.alpha_composite(out, _warp_to_quad(front, f_quad, bg.size, shade=1.0))
    out.convert("RGB").save(out_path, "PNG")
    return str(out_path)
