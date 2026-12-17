"""Generators: a picture as a plate mosaic."""
from __future__ import annotations

import numpy as np

# solid colours LEGO makes plates in (LDraw codes)
MOSAIC_COLOURS = [0, 1, 2, 4, 5, 6, 14, 15, 19, 25, 26, 27, 28, 70, 71, 72, 73, 84, 85, 191, 212, 226, 272, 288,
                  308, 320, 321, 322, 326, 378]
PLATES_1XN = {1: "3024.dat", 2: "3023.dat", 3: "3623.dat", 4: "3710.dat", 6: "3666.dat", 8: "3460.dat"}
TILES_1XN = {1: "3070b.dat", 2: "3069b.dat", 3: "63864.dat", 4: "2431.dat", 6: "6636.dat", 8: "4162.dat"}


def _lab(rgb):
    """sRGB (0..255) -> CIE Lab, for perceptual colour matching."""
    c = np.asarray(rgb, float) / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ M.T / np.array([0.9505, 1.0, 1.089])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def mosaic(image_path, colours, width=32, height=None, tiles=False, palette=None):
    """Plates (name, colour, 4x4) for a picture `width` studs wide, lying flat (top surface at y=0),
    and the grid of colour codes. Runs of one colour along a row are merged into longer plates."""
    from PIL import Image
    img = Image.open(image_path).convert("RGB")
    if height is None:
        height = max(1, round(img.height * width / img.width))
    small = np.asarray(img.resize((width, height), Image.LANCZOS), float)
    codes = list(palette or MOSAIC_COLOURS)
    pal = np.array([colours.get(c).rgb for c in codes], float)
    lab_pal = _lab(pal)
    lab = _lab(small.reshape(-1, 3))
    d = ((lab[:, None, :] - lab_pal[None, :, :]) ** 2).sum(-1)
    grid = np.array(codes)[d.argmin(1)].reshape(height, width)
    parts = []
    sizes = sorted(PLATES_1XN, reverse=True)
    names = TILES_1XN if tiles else PLATES_1XN
    for r in range(height):
        c = 0
        while c < width:
            col = grid[r, c]
            run = 1
            while c + run < width and grid[r, c + run] == col:
                run += 1
            # cover the run with the longest plates that fit
            done = 0
            while done < run:
                n = next(k for k in sizes if k <= run - done)
                x0 = c + done
                m = np.eye(4)
                m[:3, 3] = [(x0 + n / 2) * 20, 0.0, (height - r - 0.5) * 20]   # top row at the back
                parts.append((names[n], int(col), m))
                done += n
            c += run
    return parts, grid


# ---------------------------------------------------------------- 3D mesh -> plates

PLATES = {(1, 1): "3024.dat", (1, 2): "3023.dat", (1, 3): "3623.dat", (1, 4): "3710.dat", (1, 6): "3666.dat",
          (1, 8): "3460.dat", (2, 2): "3022.dat", (2, 3): "3021.dat", (2, 4): "3020.dat", (2, 6): "3795.dat",
          (2, 8): "3034.dat", (4, 4): "3031.dat", (4, 6): "3032.dat", (4, 8): "3035.dat"}


def load_mesh(path) -> np.ndarray:
    """Triangles (N,3,3) from an OBJ or STL (ascii or binary) file."""
    import struct
    from pathlib import Path
    p = Path(path)
    data = p.read_bytes()
    if p.suffix.lower() == ".stl":
        if data[:5] == b"solid" and b"facet" in data[:1000]:
            v = [list(map(float, l.split()[1:4])) for l in data.decode(errors="replace").splitlines()
                 if l.strip().startswith("vertex")]
            return np.array(v).reshape(-1, 3, 3)
        n = struct.unpack("<I", data[80:84])[0]
        rec = np.frombuffer(data[84:84 + n * 50], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
        return rec["v"].astype(float)
    verts, tris = [], []
    for line in data.decode(errors="replace").splitlines():
        w = line.split()
        if not w:
            continue
        if w[0] == "v":
            verts.append([float(x) for x in w[1:4]])
        elif w[0] == "f":
            idx = [int(x.split("/")[0]) for x in w[1:]]
            idx = [i - 1 if i > 0 else len(verts) + i for i in idx]
            for k in range(1, len(idx) - 1):
                tris.append([idx[0], idx[k], idx[k + 1]])
    V = np.array(verts)
    return V[np.array(tris)]


def voxelize(tris, width_studs=16, up="y"):
    """Occupancy grid [layer, x, z] in plates (8 LDU) x studs (20 LDU): `width_studs` across the larger
    horizontal size. up: which axis of the mesh points up ("y" or "z")."""
    t = np.asarray(tris, float)
    if up == "z":
        t = t[..., [0, 2, 1]]
    lo, hi = t.reshape(-1, 3).min(0), t.reshape(-1, 3).max(0)
    span = max(hi[0] - lo[0], hi[2] - lo[2])
    s = width_studs * 20.0 / span                        # mesh units -> LDU
    t = (t - lo) * s
    nx = int(np.ceil((hi[0] - lo[0]) * s / 20)) or 1
    nz = int(np.ceil((hi[2] - lo[2]) * s / 20)) or 1
    ny = int(np.ceil((hi[1] - lo[1]) * s / 8)) or 1
    occ = np.zeros((ny, nx, nz), bool)
    # vertical rays through each stud centre; parity of crossings along the ray gives inside/outside
    a, b, c = t[:, 0], t[:, 1], t[:, 2]
    for ix in range(nx):
        px = (ix + 0.5) * 20
        for iz in range(nz):
            pz = (iz + 0.5) * 20
            # 2D barycentric test in the XZ plane, height by interpolation
            v0x, v0z = b[:, 0] - a[:, 0], b[:, 2] - a[:, 2]
            v1x, v1z = c[:, 0] - a[:, 0], c[:, 2] - a[:, 2]
            wx, wz = px - a[:, 0], pz - a[:, 2]
            den = v0x * v1z - v1x * v0z
            ok = np.abs(den) > 1e-12
            u = np.where(ok, (wx * v1z - v1x * wz) / np.where(ok, den, 1), -1)
            v = np.where(ok, (v0x * wz - wx * v0z) / np.where(ok, den, 1), -1)
            hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1)
            if not hit.any():
                continue
            h = a[hit, 1] + u[hit] * (b[hit, 1] - a[hit, 1]) + v[hit] * (c[hit, 1] - a[hit, 1])
            h = np.unique(np.round(np.sort(h), 3))
            for k in range(0, len(h) - 1, 2):
                y0, y1 = h[k], h[k + 1]
                for iy in range(int(y0 // 8), int(np.ceil(y1 / 8))):
                    if 0 <= iy < ny and y0 <= (iy + 0.5) * 8 <= y1:
                        occ[iy, ix, iz] = True
    return occ


def shell(occ, thickness=1):
    """Keep only voxels within `thickness` of the outside (hollow sculptures use far fewer parts)."""
    from scipy.ndimage import binary_erosion
    inner = binary_erosion(occ, iterations=thickness, border_value=0)
    return occ & ~inner


def plates_for(occ, color=71):
    """Fill each layer with the largest plates that fit, alternating orientation between layers so plates
    overlap the joints below. Returns (part, colour, 4x4); layer 0 is at the bottom."""
    ny, nx, nz = occ.shape
    out = []
    sizes = sorted(PLATES, key=lambda d: -d[0] * d[1])
    for iy in range(ny):
        free = occ[iy].copy()
        rot = iy % 2 == 1
        y = -(iy + 1) * 8.0                              # plate origin is its top face; the ground is y = 0
        # odd layers fill from the opposite corner so their seams fall away from the layer below
        xs = range(nx) if not rot else range(nx - 1, -1, -1)
        zs = list(range(nz)) if not rot else list(range(nz - 1, -1, -1))
        for ix0 in xs:
            for iz0 in zs:
                if not free[ix0, iz0]:
                    continue
                for (w, l) in sizes:
                    for (dx, dz) in (((w, l), (l, w)) if not rot else ((l, w), (w, l))):
                        ix = ix0 if not rot else ix0 - dx + 1
                        iz = iz0 if not rot else iz0 - dz + 1
                        if ix >= 0 and iz >= 0 and ix + dx <= nx and iz + dz <= nz and free[ix:ix + dx, iz:iz + dz].all():
                            free[ix:ix + dx, iz:iz + dz] = False
                            m = np.eye(4)
                            if dx < dz:                   # LDraw 1xN plates run along X: turn for Z runs
                                m[:3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
                            m[:3, 3] = [(ix + dx / 2) * 20, y, (iz + dz / 2) * 20]
                            out.append((PLATES[(w, l)], color, m))
                            break
                    else:
                        continue
                    break
    return out
