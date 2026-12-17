"""Display meshes for the studio: a part's triangles as a renderer wants them, not as the kernel analyses them.

- The high-resolution primitives (p/48) in place of the standard ones where a circle is large enough for its
  16 sides to show (radius HIRES_MIN_RADIUS LDU and up: a wheel's rim, a gear's hub, a turntable) - not on
  studs, pin holes and the tubes under a brick, which smooth shading covers (everywhere, a 2 x 4 brick came
  to 34,644 triangles).
- Studs with the raised logo (stud-logo4) on parts of at most LOGO_MAX_STUDS studs - the logo is 26 times the
  triangles of a plain stud, and a 32 x 32 baseplate would carry 1.2 million of them.
- Vertices welded and normals smoothed where the surface is curved: across an edge between two faces that
  meet at less than CREASE_DEG, unless LDraw draws a line there (a type-2 line marks a hard edge).
- Triangles grouped by colour (16: the colour the part is placed in).

The kernel's own flattening (ldraw.Library.flat) is left as it is: connectors, collisions and every
measurement keep working on the standard geometry."""
from __future__ import annotations

import hashlib
import json
import os
import struct
import threading
from pathlib import Path

import numpy as np

from ..ldraw import MAIN, norm_name

MESH_VERSION = 5
CREASE_DEG = 40.0
LOGO_MAX_STUDS = 64
HIRES_MIN_RADIUS = 10.0
QUALITIES = ("photo", "smooth", "plain")      # photo: hi-res + logos; smooth: hi-res; plain: as the file is
_LOGO = {"stud.dat": "stud-logo4.dat", "stud2.dat": "stud2-logo4.dat"}
_GRID = 512.0                                 # vertices closer than 1/512 LDU are one vertex

_EMPTY_T = np.zeros((0, 3, 3))
_EMPTY_L = np.zeros((0, 2, 3))
_lock = threading.Lock()
_memo: dict = {}                              # (file digest, hires, logos) -> _DFlat, in the file's own frame


class _DFlat:
    __slots__ = ("tris", "colors", "ok", "lines", "line_colors", "studs")

    def __init__(self, tris, colors, ok, lines, line_colors, studs):
        self.tris, self.colors, self.ok = tris, colors, ok
        self.lines, self.line_colors, self.studs = lines, line_colors, studs


def _flatten(scope, name: str, hires: bool, logos: bool, stack=()) -> _DFlat | None:
    f = scope.file(name)
    if f is None or name in stack:
        return None
    key = (f.digest, hires, logos)
    hit = _memo.get(key)
    if hit is not None:
        return hit
    T, C, OK, L, LC = [f.tris], [f.tri_color], [f.tri_ok], [f.lines], [f.line_color]
    studs = 0
    for r in f.refs:
        nm = norm_name(r.name)
        if nm in _LOGO:
            studs += 1
        use = nm
        if logos and nm in _LOGO:
            use = _LOGO[nm]
        elif hires and "/" not in nm and nm not in scope.files and \
                float(np.linalg.norm(r.m[:3, :3], axis=0).max()) >= HIRES_MIN_RADIUS and scope.lib.has("48/" + nm):
            use = "48/" + nm
        sub = _flatten(scope, use, hires, logos, stack + (name,))
        if sub is None and use != nm:
            sub = _flatten(scope, nm, hires, logos, stack + (name,))
        if sub is None:
            continue
        studs += sub.studs
        m = r.m
        if len(sub.tris):
            t = (sub.tris.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]).reshape(-1, 3, 3)
            if (np.linalg.det(m[:3, :3]) < 0) ^ r.invert:
                t = t[:, [0, 2, 1]]
            c = sub.colors.copy()
            if r.color != MAIN:
                c[c == MAIN] = r.color
            T.append(t); C.append(c); OK.append(sub.ok & f.certified)
        if len(sub.lines):
            L.append((sub.lines.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]).reshape(-1, 2, 3))
            lc = sub.line_colors.copy()
            if r.color != MAIN:
                lc[lc == MAIN] = r.color
            LC.append(lc)
    out = _DFlat(np.concatenate(T) if len(T) > 1 else f.tris, np.concatenate(C), np.concatenate(OK),
                 np.concatenate(L) if len(L) > 1 else f.lines, np.concatenate(LC), studs)
    _memo[key] = out
    return out


def display_flat(scope, part: str, quality: str = "photo") -> _DFlat | None:
    """The part's triangles and lines as drawn in the studio (see the module's notes)."""
    hires = quality in ("photo", "smooth")
    logos = quality == "photo"
    with _lock:
        out = _flatten(scope, norm_name(part), hires, logos)
        if out is not None and logos and out.studs > LOGO_MAX_STUDS:
            out = _flatten(scope, norm_name(part), hires, False)
    return out


def build(flat: _DFlat, crease_deg: float = CREASE_DEG) -> dict:
    """Welded, smooth-shaded triangles grouped by colour: dict(pos (V,3) f32, nrm (V,3) f32, idx (3N,) u32,
    groups [(colour, first index, index count)], lines (M,2,3) f32, line_colors (M,) i32, bbox, double)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    tris = np.asarray(flat.tris, float)
    cols = np.asarray(flat.colors, np.int64)
    ok = np.asarray(flat.ok, bool)
    lines = np.asarray(flat.lines, float).reshape(-1, 2, 3)
    if len(tris):
        fn = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        ar = np.linalg.norm(fn, axis=1)
        good = ar > 1e-9
        tris, cols, ok, fn, ar = tris[good], cols[good], ok[good], fn[good], ar[good]
    n = len(tris)
    if n == 0:
        lo = lines.reshape(-1, 3).min(0) if len(lines) else np.zeros(3)
        hi = lines.reshape(-1, 3).max(0) if len(lines) else np.zeros(3)
        return dict(pos=np.zeros((0, 3), np.float32), nrm=np.zeros((0, 3), np.float32), idx=np.zeros(0, np.uint32),
                    groups=[], lines=lines.astype(np.float32), line_colors=np.asarray(flat.line_colors, np.int32),
                    bbox=[lo.tolist(), hi.tolist()], double=False)
    P = tris.reshape(-1, 3)
    # one vertex for every point the triangles and the lines share
    q = np.round(np.vstack([P, lines.reshape(-1, 3)]) * _GRID).astype(np.int64)
    _, inv = np.unique(q, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    vid = inv[:3 * n].reshape(n, 3)
    lid = inv[3 * n:].reshape(-1, 2)
    nv = int(inv.max()) + 1
    # every triangle edge, as the slot face*3+k running from corner k to corner k+1
    a = vid.reshape(-1)
    b = vid[:, [1, 2, 0]].reshape(-1)
    key = np.minimum(a, b) * nv + np.maximum(a, b)
    hard = np.unique(np.minimum(lid[:, 0], lid[:, 1]) * nv + np.maximum(lid[:, 0], lid[:, 1])) if len(lid) else \
        np.zeros(0, np.int64)
    order = np.argsort(key, kind="stable")
    ks = key[order]
    starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
    runs = np.diff(np.r_[starts, len(ks)])
    two = starts[runs == 2]
    sf, sg = order[two], order[two + 1]
    f_, g_ = sf // 3, sg // 3
    fnu = fn / ar[:, None]
    # smooth across an edge two faces share when they are wound alike (the edge runs a->b in one, b->a in
    # the other), meet at less than the crease angle, and no line is drawn along it
    same_way = a[sf] == b[sg]
    cos_ = np.einsum("ij,ij->i", fnu[f_], fnu[g_])
    smooth = same_way & (cos_ > np.cos(np.radians(crease_deg))) & ~np.isin(ks[two], hard) & (f_ != g_)
    sf, sg = sf[smooth], sg[smooth]
    nxt = lambda s: 3 * (s // 3) + (s % 3 + 1) % 3
    rows = np.r_[sf, nxt(sf)]
    colsj = np.r_[nxt(sg), sg]
    G = coo_matrix((np.ones(len(rows), np.int8), (rows, colsj)), shape=(3 * n, 3 * n))
    ncomp, label = connected_components(G, directed=False)
    # a corner's normal: the area-weighted normals of the faces it is smoothed with
    cn = np.repeat(fn, 3, axis=0)
    acc = np.stack([np.bincount(label, weights=cn[:, k], minlength=ncomp) for k in range(3)], axis=1)
    acc /= np.maximum(np.linalg.norm(acc, axis=1), 1e-12)[:, None]
    pos = np.zeros((ncomp, 3))
    pos[label] = P
    idx = label.reshape(n, 3)
    # the triangles in runs of one colour, the part's own colour (16) first
    ucol = sorted(set(cols.tolist()), key=lambda c: (c != MAIN, c))
    groups, chunks, at = [], [], 0
    for c in ucol:
        sel = idx[cols == c].reshape(-1)
        groups.append((int(c), at, int(len(sel))))
        chunks.append(sel)
        at += len(sel)
    lo, hi = P.min(0), P.max(0)
    if len(lines):
        lo, hi = np.minimum(lo, lines.reshape(-1, 3).min(0)), np.maximum(hi, lines.reshape(-1, 3).max(0))
    return dict(pos=pos.astype(np.float32), nrm=acc.astype(np.float32),
                idx=np.concatenate(chunks).astype(np.uint32), groups=groups,
                lines=lines.astype(np.float32), line_colors=np.asarray(flat.line_colors, np.int32),
                bbox=[lo.round(3).tolist(), hi.round(3).tolist()], double=bool(not ok.all()))


def pack(header: dict, arrays: list) -> bytes:
    """A small binary container: b"BCM1", the header's length (u32), the header (JSON, with each array's
    dtype, shape and offset), then the arrays, each padded to 4 bytes."""
    rows, blobs, off = [], [], 0
    for name, a in arrays:
        a = np.ascontiguousarray(a)
        raw = a.tobytes()
        pad = (-len(raw)) % 4
        rows.append(dict(name=name, dtype=str(a.dtype), shape=list(a.shape), offset=off, nbytes=len(raw)))
        blobs.append(raw + b"\0" * pad)
        off += len(raw) + pad
    head = dict(header, arrays=rows)
    hj = json.dumps(head, separators=(",", ":")).encode()
    hj += b" " * ((-len(hj)) % 4)
    return b"BCM1" + struct.pack("<I", len(hj)) + hj + b"".join(blobs)


def mesh_key(scope, part: str) -> str:
    """What the page asks for a part's mesh by: the name of a library part, name#digest of an embedded one."""
    k = scope.key(norm_name(part))
    return k if isinstance(k, str) else f"{k[1]}#{k[2][:12]}"


def part_of_key(key: str) -> str:
    return key.split("#", 1)[0]


def _textured(scope, part: str):
    """The kernel's flattening of a part that has a texture layer (TEXMAP: a sticker, a printed part drawn with
    a picture), else None. Such a part is drawn from it - its plain triangles but those the pictures stand in
    for, and the pictures' triangles - without the studio's own primitives (hi-res circles, logos on studs)."""
    try:
        kf = scope.flat(part)
    except Exception:
        return None
    if kf is None or getattr(kf, "tex_tris", None) is None or not len(kf.tex_tris):
        return None
    return kf


def _tex_layer(scope, kf) -> tuple[list, list]:
    """The texture layer as the page draws it: unwelded triangles in runs of one picture and colour - header rows
    [{name, color, start, count, digest}] (start and count in vertices) and the arrays tpos (f32), tnrm (i8),
    tuv (f32: u, v from the picture's top left)."""
    T = np.asarray(kf.tex_tris, float)
    UV = np.asarray(kf.tex_uv, float)
    C = np.asarray(kf.tex_color, np.int64)
    N = np.asarray(kf.tex_name, dtype=object)
    fn = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    ar = np.linalg.norm(fn, axis=1)
    good = ar > 1e-9
    T, UV, C, N, fn, ar = T[good], UV[good], C[good], N[good], fn[good], ar[good]
    fnu = fn / ar[:, None]
    rows, P, NR, U, at = [], [], [], [], 0
    for key in sorted({(str(n), int(c)) for n, c in zip(N, C)}):
        sel = (N == key[0]) & (C == key[1])
        k = int(sel.sum())
        data = scope.texture(key[0])
        if data is None:
            continue                    # (no picture: drawn with the part's own triangles, in its colour)
        rows.append(dict(name=key[0], color=key[1], start=at, count=3 * k,
                         digest=hashlib.sha1(data).hexdigest()[:12]))
        P.append(T[sel].reshape(-1, 3)); NR.append(np.repeat(fnu[sel], 3, axis=0)); U.append(UV[sel].reshape(-1, 2))
        at += 3 * k
    if not rows:
        return [], []
    nrm8 = np.clip(np.round(np.concatenate(NR) * 127.0), -127, 127).astype(np.int8)
    return rows, [("tpos", np.concatenate(P).astype(np.float32)), ("tnrm", nrm8),
                  ("tuv", np.concatenate(U).astype(np.float32))]


def texture_png(scope, lib, name: str, color: int, most: int = 2048) -> bytes | None:
    """A part's picture as the page lays it on: over the colour the part is in where that colour is solid (a
    sticker's film; LDraw draws a picture over the face it maps) - kept see-through where it is clear."""
    import io
    from PIL import Image
    data = scope.texture(name)
    if data is None:
        return None
    im = Image.open(io.BytesIO(data)).convert("RGBA")
    if max(im.size) > most:
        k = most / max(im.size)
        im = im.resize((max(1, int(im.width * k)), max(1, int(im.height * k))), Image.LANCZOS)
    c = lib.colours.get(int(color))
    if c.alpha >= 255:
        bg = Image.new("RGBA", im.size, (*c.rgb, 255))
        bg.alpha_composite(im)
        im = bg
    b = io.BytesIO()
    im.save(b, "PNG")
    return b.getvalue()


def mesh_bytes(scope, key: str, quality: str = "photo", cache_dir: Path | None = None, lines: bool = False) -> bytes:
    """The packed mesh of a part, from the disk cache when it is there: positions (f32), normals (i8, to be
    read normalised), indices (u16 when they fit), and with lines=True the LDraw edge lines (f32) and their
    colours - for the instruction look only. A part with pictures (TEXMAP) has its texture layer too: `tex` in
    the header, tpos/tnrm/tuv in the arrays (_tex_layer)."""
    if quality not in QUALITIES:
        quality = "photo"
    part = part_of_key(key)
    f = scope.file(part)
    if f is None:
        return pack(dict(part=part, key=key, missing=True), [])
    path = None
    if cache_dir is not None:
        h = hashlib.sha1(f"{MESH_VERSION}|{quality}|{lines}|{scope.lib.version()}|{part}|{f.digest}".encode()).hexdigest()[:24]
        path = Path(cache_dir) / f"{h}.bcm"
        if path.exists():
            return path.read_bytes()
    kf = _textured(scope, part)
    if kf is not None:
        hd = kf.hide if kf.hide is not None else np.zeros(len(kf.tris), bool)
        lh = kf.line_hide if kf.line_hide is not None else np.zeros(len(kf.lines), bool)
        tris_, cols_, ok_ = kf.tris[~hd], kf.tri_color[~hd], kf.tri_ok[~hd]
        # a picture the file does not carry (nor the library): its triangles drawn in their colour - not left to
        # the page, which drew a picture it could not load black
        names_ = np.asarray(kf.tex_name, dtype=object).astype(str)
        gone_ = [n for n in set(names_) if scope.texture(n) is None]
        if gone_:
            sel_ = np.isin(names_, gone_)
            tris_ = np.concatenate([tris_, np.asarray(kf.tex_tris, float)[sel_]])
            cols_ = np.concatenate([cols_, np.asarray(kf.tex_color, np.int64)[sel_]])
            ok_ = np.concatenate([ok_, np.zeros(int(sel_.sum()), bool)])
        flat = _DFlat(tris_, cols_, ok_, kf.lines[~lh], kf.line_color[~lh], 0)
    else:
        flat = display_flat(scope, part, quality)
    if flat is None:
        return pack(dict(part=part, key=key, missing=True), [])
    m = build(flat)
    nrm8 = np.clip(np.round(m["nrm"] * 127.0), -127, 127).astype(np.int8)
    idx = m["idx"].astype(np.uint16) if len(m["pos"]) < 65536 else m["idx"]
    head = dict(part=part, key=key, title=(f.title or "").lstrip("~=_ "), bbox=m["bbox"], double=m["double"],
                groups=[dict(color=c, start=s, count=k) for c, s, k in m["groups"]], quality=quality,
                verts=int(len(m["pos"])), tris=int(len(m["idx"]) // 3))
    arrays = [("pos", m["pos"]), ("nrm", nrm8), ("idx", idx)]
    if lines:
        arrays += [("lines", m["lines"]), ("line_colors", m["line_colors"])]
    if kf is not None:
        rows_, arr_ = _tex_layer(scope, kf)
        if rows_:
            head["tex"] = rows_
            arrays += arr_
            tp = arr_[0][1]
            lo_, hi_ = np.asarray(head["bbox"][0], float), np.asarray(head["bbox"][1], float)
            head["bbox"] = [np.minimum(lo_, tp.min(0)).round(3).tolist(), np.maximum(hi_, tp.max(0)).round(3).tolist()]
    out = pack(head, arrays)
    if path is not None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            # (a name of its own for each writer: the cache is shared by every brickcad on the computer - several
            # agents' studios - and by the threads of each)
            tmp = path.with_name(f"{path.stem}.{os.getpid()}.{threading.get_ident()}.tmp")
            tmp.write_bytes(out)
            tmp.replace(path)
        except OSError:
            pass
    return out


def unpack(data: bytes) -> tuple[dict, dict]:
    """The inverse of pack (for tests and tools)."""
    assert data[:4] == b"BCM1"
    hl = struct.unpack("<I", data[4:8])[0]
    head = json.loads(data[8:8 + hl])
    base = 8 + hl
    arrs = {}
    for r in head.get("arrays", []):
        a = np.frombuffer(data, dtype=np.dtype(r["dtype"]), count=int(np.prod(r["shape"])) if r["shape"] else 0,
                          offset=base + r["offset"])
        arrs[r["name"]] = a.reshape(r["shape"])
    return head, arrs
