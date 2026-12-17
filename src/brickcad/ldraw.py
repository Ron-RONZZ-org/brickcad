"""LDraw files: parsing, name resolution, colours and flattened part geometry.

Coordinates stay in LDraw units (LDU) and the LDraw frame (-Y is up). A flattened part is a set of
triangles wound counter-clockwise when seen from outside (where the BFC data allows us to know),
plus edge lines.
"""
from __future__ import annotations

import copy
import hashlib
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import paths

MAIN = 16
EDGE = 24


_NORMED: dict = {}


def norm_name(name: str) -> str:
    # (kept per name as asked: a scene of 375,000 parts asked it 7 million times in one check - round 36)
    n = _NORMED.get(name)
    if n is None:
        n = name.strip().replace("\\", "/").lower()
        if len(_NORMED) < 500000:
            _NORMED[name] = n
    return n


@dataclass
class Ref:
    color: int
    m: np.ndarray            # 4x4
    name: str                # normalised
    invert: bool = False     # BFC INVERTNEXT
    line: int = 0            # 1-based line number in the source
    step: int = 0            # build step (models)
    flex: bool = False       # inside an LSynth "SYNTHESIZED" block
    tex: int = -1            # the file's TEXMAP its geometry takes (index into LFile.textures), -1: none
    fb: bool = False         # in a TEXMAP FALLBACK section: drawn only where textures are not


@dataclass
class LFile:
    name: str
    title: str = ""
    kind: str = ""                    # Part, Subpart, Primitive, Shortcut, Model, Unofficial_Part ...
    refs: list[Ref] = field(default_factory=list)
    tris: np.ndarray = None           # (N,3,3) CCW-normalised where certified
    tri_color: np.ndarray = None      # (N,)
    tri_ok: np.ndarray = None         # (N,) winding is reliable
    lines: np.ndarray = None          # (M,2,3)
    line_color: np.ndarray = None
    certified: bool = False
    snaps: list[tuple[int, str]] = field(default_factory=list)   # (line, raw "!LDCAD ..." text)
    category: str = ""
    keywords: list[str] = field(default_factory=list)
    alias_of: str = ""                # "~Moved to xxx"
    steps: int = 0
    source: str = ""                  # path or "<embedded>"
    header: list[str] = field(default_factory=list)
    flex: bool = False                # generated flexible element (LDCad path/spring, LSynth)
    caps: set = field(default_factory=set)    # LDCad spring: the parts at its two ends (real parts, not the spring)
    path_caps: set = field(default_factory=set)   # LDCad path: what is at its two ends (a motor, a plug, a hose's end)
    org: str = ""                     # text after !LDRAW_ORG
    digest: str = ""                  # content hash (cache key for embedded files)
    # TEXMAP (pictures printed on a part, a sticker's face): the file's texture mappings, and for each triangle
    # and line the mapping it takes (-1: none) and whether it is FALLBACK geometry - drawn only by what draws no
    # textures. The geometry written `0 !: ...` is for what draws textures alone: it is no part of the shape
    # every measurement works on (vis_*). None where the file has no TEXMAP.
    textures: list = field(default_factory=list)
    tri_tex: np.ndarray = None
    tri_fb: np.ndarray = None
    line_fb: np.ndarray = None
    vis_tris: np.ndarray = None
    vis_color: np.ndarray = None
    vis_tex: np.ndarray = None
    vis_refs: list = field(default_factory=list)


@dataclass
class TexSpec:
    """One `0 !TEXMAP START|NEXT <method> ...` line: how a picture is laid on the geometry it covers."""
    method: str                       # PLANAR | CYLINDRICAL | SPHERICAL
    params: np.ndarray                # the method's numbers, in the frame of the file the line is in
    png: str                          # the picture's file name, normalised (textures/ is searched first)
    gloss: str = ""                   # GLOSSMAP picture, if any


def tex_uv(spec: "TexSpec", P: np.ndarray) -> np.ndarray:
    """Texture coordinates (u, v) of points P (..., 3) given in the frame the TEXMAP line was written in.
    (0, 0) is the picture's top left corner and v runs down it (2454aps5's face is the right way up so, as 13710's
    and the official models' stickers are). PLANAR: u from point 1 toward point 2, v from point 1 toward point 3,
    each over that distance. CYLINDRICAL: u by the angle about the axis (point 1 at the bottom, point 2 at the
    top) from the line to point 3, over the angle a (the picture's middle at point 3, unmirrored from outside),
    v down from the top. SPHERICAL: u and v by the angles from the line to point 2 (the picture's middle) over a
    and b, the plane of points 1, 2 and 3 its middle row."""
    P = np.asarray(P, float)
    q = spec.params
    p1, p2, p3 = q[0:3], q[3:6], q[6:9]
    if spec.method == "PLANAR":
        a, b = p2 - p1, p3 - p1
        d = P - p1
        u = d @ a / max(a @ a, 1e-12)
        v = d @ b / max(b @ b, 1e-12)
        return np.stack([u, v], -1)
    if spec.method == "CYLINDRICAL":
        ax = p2 - p1
        h = max(np.linalg.norm(ax), 1e-12)
        ax = ax / h
        r0 = (p3 - p1) - ((p3 - p1) @ ax) * ax
        r0 = r0 / max(np.linalg.norm(r0), 1e-12)
        t0 = np.cross(ax, r0)
        d = P - p1
        hgt = d @ ax
        ang = np.degrees(np.arctan2(d @ t0, d @ r0))
        a = q[9] if len(q) > 9 and abs(q[9]) > 1e-9 else 360.0
        return np.stack([ang / a + 0.5, 1.0 - hgt / h], -1)
    if spec.method == "SPHERICAL":
        r0 = p2 - p1
        r0 = r0 / max(np.linalg.norm(r0), 1e-12)
        n = np.cross(p2 - p1, p3 - p1)
        n = n / max(np.linalg.norm(n), 1e-12)
        t0 = np.cross(n, r0)
        d = P - p1
        lon = np.degrees(np.arctan2(d @ t0, d @ r0))
        lat = np.degrees(np.arctan2(d @ n, np.hypot(d @ r0, d @ t0)))
        a = q[9] if len(q) > 9 and abs(q[9]) > 1e-9 else 360.0
        b = q[10] if len(q) > 10 and abs(q[10]) > 1e-9 else 180.0
        return np.stack([lon / a + 0.5, 0.5 - lat / b], -1)
    return np.zeros(P.shape[:-1] + (2,))


_TEX_N = {"PLANAR": 9, "CYLINDRICAL": 10, "SPHERICAL": 11}


def _texmap_words(body: str) -> list[str]:
    """The words of a !TEXMAP line, a quoted file name (spaces in it, \\" for a quote) as one."""
    out, cur, q, i = [], [], False, 0
    while i < len(body):
        ch = body[i]
        if q and ch == "\\" and i + 1 < len(body) and body[i + 1] == '"':
            cur.append('"'); i += 2; continue
        if ch == '"':
            q = not q
        elif ch.isspace() and not q:
            if cur:
                out.append("".join(cur)); cur = []
        else:
            cur.append(ch)
        i += 1
    if cur:
        out.append("".join(cur))
    return out


def _texspec(body: str) -> tuple[str, "TexSpec | None"]:
    """('START' | 'NEXT' | 'FALLBACK' | 'END' | '', the mapping a START or NEXT line gives)."""
    w = _texmap_words(body)
    cmd = w[1].upper() if len(w) > 1 else ""
    if cmd not in ("START", "NEXT"):
        return cmd, None
    meth = w[2].upper() if len(w) > 2 else ""
    n = _TEX_N.get(meth)
    if n is None or len(w) < 4 + n:
        return cmd, None
    try:
        params = np.array([float(x) for x in w[3:3 + n]])
    except ValueError:
        return cmd, None
    gloss = w[5 + n] if len(w) > 5 + n and w[4 + n].upper() == "GLOSSMAP" else ""
    return cmd, TexSpec(meth, params, norm_name(w[3 + n]), norm_name(gloss) if gloss else "")


_EMPTY3 = np.zeros((0, 3, 3))
_EMPTY2 = np.zeros((0, 2, 3))


_PARSED: dict = {}          # (name, source, its lines) -> (the first line, the LFile parse_text made of them there)


def parse_kept(name: str, lines: list[str], source: str = "", start_line: int = 1) -> LFile:
    """parse_text, kept by all it reads: a document read again after an edit (Session.doc) holds the blocks of
    the last but the one changed - each parsed once (a 5,000-part street built step by step: 31 of its 225 seconds
    went on parsing the same blocks again, round 31). An LFile is not changed once made, so one serves each
    document that has the block. The last 160 blocks. A block that stands further up or down the document than
    when it was read - a submodel after the one a part was added to - is the same but for the line numbers its
    parts and snaps carry: those moved, the rest shared (a 2,300-part bank's script, three storeys, read 3,889 of
    the 6,749 blocks of its documents again, 3,355 of them only further down: now 930; round 34)."""
    k = (name, source, "\n".join(lines))
    got = _PARSED.pop(k, None)
    if got is None:
        got = (start_line, parse_text(name, lines, source, start_line))
        if len(_PARSED) >= 160:
            del _PARSED[next(iter(_PARSED))]
    elif got[0] != start_line:
        got = (start_line, _lines_moved(got[1], start_line - got[0]))
    _PARSED[k] = got
    return got[1]


def _lines_moved(f: "LFile", d: int) -> "LFile":
    """f as parse_text makes it of the same lines d lines further down: its refs and snaps at their new lines."""
    def moved(r):
        r2 = object.__new__(Ref)
        r2.__dict__.update(r.__dict__)
        r2.line = r.line + d
        return r2
    g = copy.copy(f)
    g.refs = [moved(r) for r in f.refs]
    g.vis_refs = [moved(r) for r in f.vis_refs]
    g.snaps = [(ln + d, body) for ln, body in f.snaps]
    return g


def parse_text(name: str, lines: list[str], source: str = "", start_line: int = 1) -> LFile:
    f = LFile(name=norm_name(name), source=source)
    f.digest = hashlib.blake2b("\n".join(l.strip() for l in lines).encode("utf-8", "replace"),
                               digest_size=10).hexdigest()
    tris, tcol, tok, segs, scol = [], [], [], [], []
    ttex, tfb, lfb = [], [], []                 # each triangle's and line's TEXMAP, FALLBACK (with textures only)
    vtris, vcol, vtex = [], [], []              # `0 !:` geometry: drawn where textures are, measured nowhere
    certified = None
    ccw = True
    clip = True
    invert_next = False
    step = 0
    seen_geometry = False
    in_synth = False
    specs = f.textures
    tstack: list = []                           # open START blocks: [mapping index, in its FALLBACK section]
    nxt = -1                                    # a NEXT mapping waiting for its line
    ln = start_line

    def geom(s: str, vis: bool, tex: int, fb: bool):
        nonlocal invert_next, seen_geometry
        t = s[0]
        w = s.split()
        try:
            if t == "1" and len(w) >= 15:
                c = _color(w[1])
                v = [float(x) for x in w[2:14]]
                m = np.array([[v[3], v[4], v[5], v[0]],
                              [v[6], v[7], v[8], v[1]],
                              [v[9], v[10], v[11], v[2]],
                              [0, 0, 0, 1.0]])
                sub = _NAME_RX.match(s).group(1) if len(w) > 15 else w[14]
                r = Ref(c, m, norm_name(sub), invert_next, ln, step, in_synth, tex, fb)
                (f.vis_refs if vis else f.refs).append(r)
                invert_next = False
                seen_geometry = True
            elif t == "3" and len(w) >= 11:
                c = _color(w[1])
                p = np.array([float(x) for x in w[2:11]]).reshape(3, 3)
                if not ccw:
                    p = p[[0, 2, 1]]
                if vis:
                    vtris.append(p); vcol.append(c); vtex.append(tex)
                else:
                    tris.append(p); tcol.append(c); tok.append(clip); ttex.append(tex); tfb.append(fb)
                seen_geometry = True
            elif t == "4" and len(w) >= 14:
                c = _color(w[1])
                p = np.array([float(x) for x in w[2:14]]).reshape(4, 3)
                if not ccw:
                    p = p[[0, 3, 2, 1]]
                if vis:
                    vtris.append(p[[0, 1, 2]]); vtris.append(p[[0, 2, 3]])
                    vcol.extend((c, c)); vtex.extend((tex, tex))
                else:
                    tris.append(p[[0, 1, 2]]); tris.append(p[[0, 2, 3]])
                    tcol.extend((c, c)); tok.extend((clip, clip)); ttex.extend((tex, tex)); tfb.extend((fb, fb))
                seen_geometry = True
            elif t == "2" and len(w) >= 8 and not vis:
                segs.append(np.array([float(x) for x in w[2:8]]).reshape(2, 3))
                scol.append(_color(w[1]))
                lfb.append(fb)
                seen_geometry = True
            elif t == "5":
                seen_geometry = True
        except ValueError:
            pass

    for i, raw in enumerate(lines):
        ln = start_line + i
        s = raw.strip()
        if not s:
            continue
        t = s[0]
        if t == "0":
            body = s[1:].strip()
            if body.startswith("!TEXMAP"):
                cmd, spec = _texspec(body)
                if spec is not None:
                    specs.append(spec)
                    if cmd == "START":
                        tstack.append([len(specs) - 1, False])
                        nxt = -1
                    else:
                        nxt = len(specs) - 1
                elif cmd == "FALLBACK" and tstack:
                    tstack[-1][1] = True
                elif cmd == "END" and tstack:
                    tstack.pop()
                continue
            nxt = -1                            # (NEXT's own line must not be a 0 line: it is dropped)
            if body.startswith("!:"):
                # geometry for what draws textures alone, in a START block before its FALLBACK
                if tstack and not any(x[1] for x in tstack) and len(body) > 3:
                    geom(body[2:].strip(), True, tstack[-1][0], False)
                continue
            if not seen_geometry and i < 40 and not f.header or (i < 40 and len(f.header) < 40 and not seen_geometry):
                f.header.append(body)
            if i == 0 or (not f.title and not body.startswith(("!", "Name", "Author", "BFC", "FILE"))):
                if not f.title and not body.startswith(("FILE", "Name:", "Author:")):
                    f.title = body
                    if body.startswith("~Moved to"):
                        f.alias_of = norm_name(body.split("to", 1)[1].strip())
                        if not f.alias_of.endswith(".dat"):
                            f.alias_of += ".dat"
            if body.startswith("BFC"):
                w = body.split()
                if "CERTIFY" in w:
                    if certified is None:
                        certified = True
                elif "NOCERTIFY" in w:
                    certified = False
                if "CW" in w:
                    ccw = False
                if "CCW" in w:
                    ccw = True
                if "INVERTNEXT" in w:
                    invert_next = True
                if "NOCLIP" in w:
                    clip = False
                elif "CLIP" in w:
                    clip = True
            elif body.startswith("!LDCAD"):
                f.snaps.append((ln, body))
                if body.startswith(("!LDCAD GENERATED", "!LDCAD CONTENT [type=path", "!LDCAD CONTENT [type=spring")):
                    f.flex = True
                elif body.startswith(("!LDCAD SPRING_CAP", "!LDCAD PATH_CAP")):
                    # the two ends of a sprung shock absorber - its cylinder and its piston rod - are parts
                    # like any other; only the coil between them is drawn stuff. The ends of a path are
                    # noted apart: which of them is a part is for the document to say (a motor at the head of
                    # its own cable is; the end of a hose is the hose)
                    m_ = re.search(r"\[part=([^\]]+)\]", body)
                    if m_:
                        (f.caps if body.startswith("!LDCAD SPRING_CAP") else f.path_caps).add(
                            m_.group(1).strip().lower().replace("\\", "/"))
            elif body.startswith("SYNTH SYNTHESIZED BEGIN"):
                in_synth = True
            elif body.startswith("SYNTH SYNTHESIZED END"):
                in_synth = False
            elif body.startswith("!LDRAW_ORG"):
                w = body.split()
                if len(w) > 1:
                    f.kind = w[1]
                    f.org = " ".join(w[1:])
                    if "Flexible_Section" in w:
                        f.flex = True
            elif body.startswith("!CATEGORY"):
                f.category = body[9:].strip()
            elif body.startswith("!KEYWORDS"):
                f.keywords += [k.strip() for k in body[9:].split(",") if k.strip()]
            elif body == "STEP" or body.startswith("STEP ") or body.startswith("ROTSTEP"):
                step += 1
                tstack.clear()                  # (a STEP ends what START began)
            continue
        if tstack or nxt >= 0:
            fb = any(x[1] for x in tstack)
            tex = nxt if nxt >= 0 else (-1 if fb or not tstack else tstack[-1][0])
            nxt = -1
            geom(s, False, tex, fb)
        else:
            geom(s, False, -1, False)
    f.certified = bool(certified)
    f.tris = np.array(tris) if tris else _EMPTY3
    f.tri_color = np.array(tcol, dtype=np.int64)
    f.tri_ok = np.array(tok, dtype=bool) & f.certified
    f.lines = np.array(segs) if segs else _EMPTY2
    f.line_color = np.array(scol, dtype=np.int64)
    f.steps = step
    if specs:
        f.tri_tex = np.array(ttex, dtype=np.int64)
        f.tri_fb = np.array(tfb, dtype=bool)
        f.line_fb = np.array(lfb, dtype=bool)
        f.vis_tris = np.array(vtris) if vtris else _EMPTY3
        f.vis_color = np.array(vcol, dtype=np.int64)
        f.vis_tex = np.array(vtex, dtype=np.int64)
    else:
        f.vis_refs = []
    return f


_NAME_RX = re.compile(r"^\s*1(?:\s+\S+){13}\s+(.*?)\s*$")


def _color(s: str) -> int:
    if s.startswith("0x") or s.startswith("0X"):
        return int(s, 16)
    if s.startswith("#"):
        return 0x2000000 | int(s[1:], 16)
    return int(s)


_DRAWN = frozenset("12345")      # the first character of a line that draws (a part, a line, a triangle, a quad)


_LINE_BREAKS = "\n\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029"      # (what str.splitlines() breaks a line at)


def _first_data_line(text: str) -> int:
    """Where the first `0 !DATA` line starts (a line that, stripped, begins so), or -1."""
    i = text.find("0 !DATA ")
    while i >= 0:
        j = i
        while j > 0 and text[j - 1] not in _LINE_BREAKS and text[j - 1].isspace():
            j -= 1
        if j == 0 or text[j - 1] in _LINE_BREAKS:
            return j
        i = text.find("0 !DATA ", i + 1)
    return -1


def split_mpd(text: str) -> list[tuple[str, list[str], int]]:
    """Split a (multi-part) LDraw document into (name, lines, first_line) blocks.
    (The pictures a document carries come last in what brickcad writes - a sticker's face, a thousand lines of
    base64 each: with no model after them, the blocks are those of the text before them. A cinema with 14
    stickers read them line by line again at every change: 8 of its 120 seconds; round 34.)"""
    k = _first_data_line(text)
    if k > 0 and text.find("0 FILE ", k) < 0 and text.find("0 NOFILE", k) < 0:
        return _split_mpd(text[:k])
    return _split_mpd(text)


def _split_mpd(text: str) -> list[tuple[str, list[str], int]]:
    lines = text.splitlines()
    blocks: list[tuple[str, list[str], int]] = []
    cur_name, cur, start = None, [], 1
    in_data = False
    implicit = False          # a main model before the first 0 FILE line (single-file models, packed MPDs)
    for i, raw in enumerate(lines):
        if cur_name is not None and (raw[:1] in _DRAWN or raw.startswith("0 !BRICKCAD ")):
            cur.append(raw)   # (a part or a shape, or brickcad's note of one: no 0 FILE, !DATA or NOFILE line -
            continue          # most of a model's lines, looked at without stripping each)
        s = raw.strip()
        if s.startswith("0 FILE ") or s.startswith("0 !DATA "):
            if cur_name is not None and not in_data:
                blocks.append((cur_name, cur, start))
            in_data = s.startswith("0 !DATA ")
            cur_name, cur, start = s.split(None, 2)[2].strip(), [], i + 2
            continue
        if s == "0 NOFILE":
            if cur_name is not None and not in_data:
                blocks.append((cur_name, cur, start))
            cur_name, cur, in_data = None, [], False
            continue
        if cur_name is None:
            if not blocks and s:
                cur_name, cur, start = "main.ldr", [raw], i + 1
                implicit = True
            continue
        cur.append(raw)
    if cur_name is not None and not in_data:
        blocks.append((cur_name, cur, start))
    if implicit and len(blocks) > 1 and not any(l.strip().startswith("1 ") for l in blocks[0][1]):
        # text before the first 0 FILE is the main model only if it places something (packed MPDs);
        # a comment or a colour table alone is a preamble
        blocks = blocks[1:]
    return blocks


_SPLIT_DATA: dict = {}      # the text from the first `0 !DATA` line on -> what _split_data makes of it (the last 4)


def split_data(text: str) -> dict[str, bytes]:
    """The files an MPD document carries as `0 !DATA <name>` blocks (pictures: a sticker's face, a printed
    part's texture): normalised name -> bytes. Each block is base64 in `0 !: ` lines up to the next 0 FILE,
    0 !DATA or 0 NOFILE line. Nothing before the first such block is any of it: the rest is kept by its text (a
    document made again after each change carries the same pictures - 11 of a cinema's 120 seconds; round 34)."""
    k = _first_data_line(text)
    if k < 0:
        return _split_data(text) if "0 !DATA " in text else {}
    tail = text[k:]
    got = _SPLIT_DATA.pop(tail, None)
    if got is None:
        got = _split_data(tail)
        if len(_SPLIT_DATA) >= 4:
            del _SPLIT_DATA[next(iter(_SPLIT_DATA))]
    _SPLIT_DATA[tail] = got
    return dict(got)


def _split_data(text: str) -> dict[str, bytes]:
    import base64
    out: dict[str, bytes] = {}
    cur, buf = None, []

    def done():
        if cur is not None:
            b64 = "".join(buf)
            try:
                out[cur] = base64.b64decode(b64 + "=" * (-len(b64) % 4))
            except ValueError:
                pass
    for raw in text.splitlines():
        if raw[:1] in _DRAWN or raw.startswith("0 !BRICKCAD "):
            continue          # (neither a block's first or last line nor a `0 !:` line)
        s = raw.strip()
        if s.startswith("0 FILE ") or s.startswith("0 !DATA ") or s == "0 NOFILE":
            done()
            cur = norm_name(s.split(None, 2)[2]) if s.startswith("0 !DATA ") and len(s.split(None, 2)) > 2 else None
            buf = []
        elif cur is not None and s.startswith("0 !:"):
            buf.append(s[4:].strip())
    done()
    return out


# ---------------------------------------------------------------- colours

@dataclass
class Colour:
    code: int
    name: str
    rgb: tuple[int, int, int]
    edge: tuple[int, int, int]
    alpha: int = 255
    material: str = ""


def _hex(s: str) -> tuple[int, int, int]:
    s = s.lstrip("#")
    return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)


class Colours:
    def __init__(self, ldconfig: Path):
        self.by_code: dict[int, Colour] = {}
        self.lego_id: dict[int, int] = {}
        rx = re.compile(r"^0\s+!COLOUR\s+(\S+)\s+CODE\s+(\d+)\s+VALUE\s+(#\w+)\s+EDGE\s+(#\w+)(.*)$")
        lego = None
        for line in ldconfig.read_text(errors="replace").splitlines():
            lm = re.search(r"//\s*LEGOID\s+(\d+)", line)
            if lm:
                lego = int(lm.group(1))
                continue
            m = rx.match(line.strip())
            if not m:
                continue
            if lego is not None:
                self.lego_id[int(m.group(2))] = lego
                lego = None
            rest = m.group(5)
            alpha = 255
            am = re.search(r"ALPHA\s+(\d+)", rest)
            if am:
                alpha = int(am.group(1))
            mat = ""
            for k in ("CHROME", "PEARLESCENT", "RUBBER", "METAL", "MATTE_METALLIC", "MATERIAL"):
                if k in rest:
                    mat = k.lower()
                    break
            c = Colour(int(m.group(2)), m.group(1), _hex(m.group(3)), _hex(m.group(4)), alpha, mat)
            self.by_code[c.code] = c

    def get(self, code: int) -> Colour:
        if code in self.by_code:
            return self.by_code[code]
        if code >= 0x2000000:
            rgb = ((code >> 16) & 255, (code >> 8) & 255, code & 255)
            return Colour(code, f"#{code & 0xFFFFFF:06X}", rgb, (51, 51, 51))
        return Colour(code, f"unknown_{code}", (255, 0, 255), (0, 0, 0))

    def name(self, code: int) -> str:
        return self.get(code).name

    def _bricklink(self) -> dict:
        """BrickLink's colour names (as find() keys them) -> the LEGO colour id each is (data/bricklink_colors.tsv)."""
        if getattr(self, "_bl", None) is None:
            self._bl = {}
            try:
                tsv = Path(__file__).parent / "data" / "bricklink_colors.tsv"
                for line in tsv.read_text(encoding="utf-8").splitlines():
                    if line.startswith("#") or line.startswith("bricklink_id"):
                        continue
                    f = line.split("\t")
                    if len(f) >= 3 and f[2].strip().isdigit():
                        k = f[1].strip().lower().replace(" ", "_").replace("-", "_").replace("gray", "grey")
                        self._bl.setdefault(k, int(f[2]))
            except OSError:
                pass
        return self._bl

    def find(self, name_or_code) -> int:
        if isinstance(name_or_code, int):
            return name_or_code
        s = str(name_or_code).strip()
        if s.lstrip("-").isdigit():
            return int(s)
        key = s.lower().replace(" ", "_").replace("-", "_").replace("gray", "grey")
        aliases = {"light_bluish_grey": "light_bluish_grey", "lbg": "light_bluish_grey", "dbg": "dark_bluish_grey",
                   "light_stone_grey": "light_bluish_grey", "dark_stone_grey": "dark_bluish_grey",
                   "trans_clear": "trans_clear", "transparent": "trans_clear", "flat_silver": "flat_silver",
                   "reddish_brown": "reddish_brown", "medium_stone_grey": "light_bluish_grey"}
        key = aliases.get(key, key)
        for c in self.by_code.values():
            if c.name.lower() == key:
                return c.code
        # a BrickLink name LDraw does not have - "Dark Purple" (LEGO's Medium Lilac): round 32's town square asked
        # for torso="Dark_Purple" and got "unknown colour". By the LEGO colour both tables name
        bl = self._bricklink().get(key)
        if bl is not None:
            got = sorted(code for code, lid in self.lego_id.items() if lid == bl)
            if got:
                return got[0]
        for c in self.by_code.values():
            if key in c.name.lower():
                return c.code
        import difflib
        near = difflib.get_close_matches(key, [c.name.lower() for c in self.by_code.values()], 4, 0.6)
        raise KeyError(f"unknown colour {name_or_code!r}" + (f"; did you mean {', '.join(near)}?" if near else
                                                              "; see the colours tool"))


# ---------------------------------------------------------------- flattened geometry

@dataclass
class Flat:
    tris: np.ndarray        # (N,3,3) float64
    tri_color: np.ndarray   # (N,) int64; 16 = inherit
    tri_ok: np.ndarray      # (N,) bool; winding reliable (CCW = outward normal by right-hand rule? see normals())
    lines: np.ndarray       # (M,2,3)
    line_color: np.ndarray  # (M,)
    # what a renderer that draws textures draws instead (TEXMAP; None where the part has none): `hide` the
    # triangles it leaves out - drawn in the layer, or FALLBACK - and `line_hide` the lines; the layer itself:
    # triangles, their texture coordinates (u, v from the picture's top left), colours and pictures
    hide: np.ndarray = None
    line_hide: np.ndarray = None
    tex_tris: np.ndarray = None
    tex_uv: np.ndarray = None
    tex_color: np.ndarray = None
    tex_name: np.ndarray = None

    def bbox(self) -> tuple[np.ndarray, np.ndarray]:
        # (kept while its triangles and lines are the same arrays: a render asks it of every part it draws -
        # 99,000 times for a cinema's booklet, an eighth of the time it took)
        c = self.__dict__.get("_bbox")
        if c is not None and c[0] is self.tris and c[1] is self.lines:
            return c[2].copy(), c[3].copy()
        if len(self.tris):
            p = self.tris.reshape(-1, 3)
        elif len(self.lines):
            p = self.lines.reshape(-1, 3)
        else:
            return np.zeros(3), np.zeros(3)
        lo, hi = p.min(0), p.max(0)
        self.__dict__["_bbox"] = (self.tris, self.lines, lo, hi)
        return lo.copy(), hi.copy()

    def extent(self, m) -> tuple[np.ndarray, np.ndarray]:
        """Where the shape reaches placed at 4x4 m: its own box turned with it where m turns it by quarter turns,
        its points where it turns it at an angle (the box of a turned box is up to a third bigger: plants at 30
        degrees made a model 33 x 33 studs on a plate of 32 x 32)."""
        M = np.asarray(m, float)
        R, t = M[:3, :3], M[:3, 3]
        lo, hi = self.bbox()
        a = np.abs(R)
        if np.allclose(a, np.round(a), atol=1e-6):
            c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        else:
            c = self.__dict__.get("_verts")
            if c is None:
                p = self.tris.reshape(-1, 3) if len(self.tris) else self.lines.reshape(-1, 3)
                c = np.unique(np.round(p, 3), axis=0) if len(p) else np.zeros((1, 3))
                self.__dict__["_verts"] = c
        w = c @ R.T + t
        return w.min(0), w.max(0)


def _xf(m: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ m[:3, :3].T + m[:3, 3]


class TexAcc:
    """The texture layer of a file being flattened, put together from its own TEXMAP lines and its sub-files'
    layers: the file's own mapped triangles, its `0 !:` triangles, a sub-file's whole geometry where it is placed
    inside a START block (the texture goes on into it unless it maps its own), a sub-file in a FALLBACK section
    left out. Used by every flattening (the kernel's and the studio's) the same way; nothing is made where no
    file in the tree has a TEXMAP."""

    def __init__(self, f: "LFile"):
        self.f = f
        self.on = bool(f.textures)
        self.hide: list = []                  # one entry a block of triangles, in the order they are put together
        self.lhide: list = []
        self.tt, self.tu, self.tc, self.tn = [], [], [], []
        n = len(f.tris)
        if self.on and f.tri_tex is not None:
            self.hide.append((f.tri_tex >= 0) | f.tri_fb)
            self.lhide.append(f.line_fb if f.line_fb is not None else np.zeros(len(f.lines), bool))
            for k in np.unique(f.tri_tex[f.tri_tex >= 0]):
                sel = f.tri_tex == k
                self._add(f.tris[sel], f.tri_color[sel], f.textures[int(k)])
            if f.vis_tris is not None and len(f.vis_tris):
                for k in np.unique(f.vis_tex):
                    if k >= 0:
                        sel = f.vis_tex == k
                        self._add(f.vis_tris[sel], f.vis_color[sel], f.textures[int(k)])
        else:
            self.hide.append(n)
            self.lhide.append(len(f.lines))

    def _add(self, t, c, spec):
        if not len(t):
            return
        self.tt.append(t)
        self.tu.append(tex_uv(spec, t.reshape(-1, 3)).reshape(-1, 3, 2))
        self.tc.append(np.asarray(c, np.int64))
        self.tn.append(np.full(len(t), spec.png, dtype=object))

    def _own_layer(self, r, sub, m, flip):
        st = getattr(sub, "tex_tris", None)
        if st is None or not len(st):
            return
        self.on = True
        t = (st.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]).reshape(-1, 3, 3)
        uv = sub.tex_uv
        if flip:
            t, uv = t[:, [0, 2, 1]], uv[:, [0, 2, 1]]
        c = sub.tex_color.copy()
        if r.color != MAIN:
            c[c == MAIN] = r.color
        self.tt.append(t); self.tu.append(uv); self.tc.append(c); self.tn.append(sub.tex_name)

    def child(self, r, sub, t, c, n_lines, m, flip):
        """A sub-file placed by a geometry line of the file: t, c its triangles and colours as put into the
        file's own (placed, wound, colours inherited)."""
        sh = getattr(sub, "hide", None)
        n = len(t)
        if r.fb:
            self.on = True
            self.hide.append(np.ones(n, bool))
            self.lhide.append(np.ones(n_lines, bool))
            return
        lh = getattr(sub, "line_hide", None)
        self.lhide.append(lh if lh is not None else n_lines)
        if r.tex >= 0 and r.tex < len(self.f.textures):
            self.on = True
            vis = ~sh if sh is not None else np.ones(n, bool)
            self.hide.append(np.ones(n, bool))
            self._add(t[vis], c[vis], self.f.textures[r.tex])
        else:
            self.hide.append(sh if sh is not None else n)
            if sh is not None:
                self.on = True
        self._own_layer(r, sub, m, flip)

    def vis_child(self, r, sub, t, c, m, flip):
        """A sub-file placed by a `0 !:` line: in the texture layer alone, under the texture of its block."""
        if r.tex < 0 or r.tex >= len(self.f.textures):
            return
        self.on = True
        sh = getattr(sub, "hide", None)
        vis = ~sh if sh is not None else np.ones(len(t), bool)
        self._add(t[vis], c[vis], self.f.textures[r.tex])
        self._own_layer(r, sub, m, flip)

    def result(self) -> dict:
        """hide, line_hide and the layer, for the flattened file - {} where nothing in it has a texture."""
        if not self.on:
            return {}
        hide = np.concatenate([np.zeros(h, bool) if isinstance(h, int) else h for h in self.hide]) \
            if self.hide else np.zeros(0, bool)
        lh = np.concatenate([np.zeros(h, bool) if isinstance(h, int) else h for h in self.lhide]) \
            if self.lhide else np.zeros(0, bool)
        if self.tt:
            tt, tu = np.concatenate(self.tt), np.concatenate(self.tu)
            tc, tn = np.concatenate(self.tc), np.concatenate(self.tn)
        else:
            tt, tu = np.zeros((0, 3, 3)), np.zeros((0, 3, 2))
            tc, tn = np.zeros(0, np.int64), np.zeros(0, dtype=object)
        return dict(hide=hide, line_hide=lh, tex_tris=tt, tex_uv=tu, tex_color=tc, tex_name=tn)


class Library:
    """The LDraw parts library plus the LDCad shadow library (for connector metadata)."""

    def __init__(self, ldraw_dir: Path | None = None, shadow_dir: Path | None = None):
        p = paths()
        self.root = Path(ldraw_dir or p.ldraw)
        self.shadow_root = Path(shadow_dir or p.shadow)
        self.index: dict[str, Path] = {}
        self.shadow_index: dict[str, Path] = {}
        self._files: dict[str, LFile] = {}
        self._flat: dict[str, Flat] = {}
        self._build_index()
        self.colours = Colours(self.root / "LDConfig.ldr")

    def _build_index(self):
        for base, prefix in ((self.root / "parts", ""), (self.root / "p", "")):
            self._scan(base, prefix, self.index)
        for base in (self.root / "models",):
            if base.exists():
                for e in os.scandir(base):
                    if e.is_file():
                        self.index.setdefault(e.name.lower(), Path(e.path))
        if self.shadow_root.exists():
            self._scan(self.shadow_root / "parts", "", self.shadow_index)
            self._scan(self.shadow_root / "p", "", self.shadow_index)

    @staticmethod
    def _scan(base: Path, prefix: str, out: dict):
        if not base.exists():
            return
        stack = [(base, prefix)]
        while stack:
            d, pre = stack.pop()
            for e in os.scandir(d):
                if e.is_dir():
                    stack.append((Path(e.path), pre + e.name.lower() + "/"))
                elif e.is_file():
                    out.setdefault(pre + e.name.lower(), Path(e.path))

    def version(self) -> str:
        cfg = self.root / "LDConfig.ldr"
        upd = sorted((self.root / "models").glob("Note*CA.txt")) if (self.root / "models").exists() else []
        return f"{len(self.index)}-{int(cfg.stat().st_mtime)}-{upd[-1].name if upd else ''}"

    def has(self, name: str) -> bool:
        return norm_name(name) in self.index

    def file(self, name: str) -> LFile | None:
        key = norm_name(name)
        f = self._files.get(key)
        if f is not None:
            return f
        path = self.index.get(key)
        if path is None:
            return None
        text = path.read_text(encoding="utf-8", errors="replace")
        f = parse_text(key, text.splitlines(), str(path))
        sp = self.shadow_index.get(key)
        if sp is not None:
            sh = parse_text(key, sp.read_text(encoding="utf-8", errors="replace").splitlines(), str(sp))
            f.snaps += [(-ln, s) for ln, s in sh.snaps]   # negative line = from the shadow file
        self._files[key] = f
        return f

    def flat(self, name: str, scope: "Scope | None" = None) -> Flat | None:
        """Geometry of a file with all sub-files expanded (colour 16 left in place)."""
        key = norm_name(name)
        if scope is not None and key in scope.files:
            return scope.flat(key)
        hit = self._flat.get(key)
        if hit is not None:
            return hit
        f = self.file(key)
        if f is None:
            return None
        out = self._flatten(f, lambda n: self.flat(n))
        self._flat[key] = out
        return out

    @staticmethod
    def _flatten(f: LFile, child) -> Flat:
        T, C, OK, L, LC = [f.tris], [f.tri_color], [f.tri_ok], [f.lines], [f.line_color]
        acc = TexAcc(f)
        for r in f.refs:
            sub = child(r.name)
            if sub is None:
                continue
            m = r.m
            flip = bool((np.linalg.det(m[:3, :3]) < 0) ^ r.invert)
            t = _EMPTY3
            c = np.zeros(0, np.int64)
            if len(sub.tris):
                t = _xf(m, sub.tris.reshape(-1, 3)).reshape(-1, 3, 3)
                if flip:
                    t = t[:, [0, 2, 1]]
                c = sub.tri_color.copy()
                if r.color != MAIN:
                    c[c == MAIN] = r.color
                T.append(t); C.append(c); OK.append(sub.tri_ok & f.certified)
            if len(sub.lines):
                L.append(_xf(m, sub.lines.reshape(-1, 3)).reshape(-1, 2, 3))
                lc = sub.line_color.copy()
                if r.color != MAIN:
                    lc[lc == MAIN] = r.color
                LC.append(lc)
            acc.child(r, sub, t, c, len(sub.lines), m, flip)
        for r in f.vis_refs:
            sub = child(r.name)
            if sub is None or not len(sub.tris):
                continue
            m = r.m
            flip = bool((np.linalg.det(m[:3, :3]) < 0) ^ r.invert)
            t = _xf(m, sub.tris.reshape(-1, 3)).reshape(-1, 3, 3)
            if flip:
                t = t[:, [0, 2, 1]]
            c = sub.tri_color.copy()
            if r.color != MAIN:
                c[c == MAIN] = r.color
            acc.vis_child(r, sub, t, c, m, flip)
        return Flat(np.concatenate(T) if len(T) > 1 else f.tris,
                    np.concatenate(C), np.concatenate(OK),
                    np.concatenate(L) if len(L) > 1 else f.lines,
                    np.concatenate(LC), **acc.result())

    def texture(self, name: str) -> bytes | None:
        """A texture's picture from the library: textures/<name> first, then <name>, under parts/ and p/."""
        key = norm_name(name)
        for k in ("textures/" + key, key):
            path = self.index.get(k)
            if path is not None and path.suffix.lower() == ".png":
                try:
                    return path.read_bytes()
                except OSError:
                    return None
        return None


_PREFIXED = re.compile(r"^.+? - (.+\.dat)$")
_FLEXNAME = re.compile(r"^(ls\d+[a-z]?|x993|lsynth\w*)\.dat$")


def base_name(name: str) -> str:
    """'42069 - 88323.dat' (a part embedded in an OMR file) -> '88323.dat'."""
    m = _PREFIXED.match(name)
    return m.group(1) if m else name


def role(name: str, f: LFile | None, lib: "Library") -> str:
    """'part', 'flex' (segment of a hose, cable, chain, tread...), 'decor' (a bare primitive), 'chain' (a link
    of a chain or tread) or 'sticker' (a film on a part's face: it is in the parts list and in the pictures,
    and it is no solid - it holds nothing, lies loose on nothing and stops nothing that moves past it. 8880's
    pop-up headlights were stopped after one degree by a sticker drawn 4 LDU off its panel).
    Kept on the file by the name it is asked under - an LFile is not changed once made, and one that is no alias
    is all its role hangs on (asked for each part of each model each time a model changes: 606,663 times in one
    2,300-part build; round 34)."""
    if f is None or f.alias_of:
        return _role(name, f, lib)
    memo = f.__dict__.get("_roles")
    if memo is None:
        memo = f.__dict__["_roles"] = {}
    r = memo.get(name)
    if r is None:
        r = memo[name] = _role(name, f, lib)
    return r


def _role(name: str, f: LFile | None, lib: "Library") -> str:
    base = base_name(name)
    if f is not None and f.alias_of and lib is not None:
        tgt = lib.file(f.alias_of)
        if tgt is not None and tgt is not f:
            return role(f.alias_of, tgt, lib)
    if f is not None:
        if f.flex or "lsynth" in f.title.lower() or f.title.startswith(("~Hose Flexible Segment", "~Electric Cable")):
            return "flex"
        if f.kind.endswith("Primitive") or f.source and "/p/" in f.source.replace("\\", "/"):
            return "decor"
        t = f.title.lstrip("=~_").lower()
        if t.startswith("sticker") or f.category.strip().lower() == "sticker":
            # (a model's own sticker files are often titled by their number: 164's "004757e", category Sticker)
            return "sticker"
        if t.startswith(("technic chain", "chain link", "technic tread", "tread", "minifig chain")) or "chain link" in t:
            return "chain"
    if _FLEXNAME.match(base):
        return "flex"
    return "part"


class Scope:
    """Files embedded in one document (MPD submodels and unofficial parts), over the library."""

    def key(self, part: str):
        """Cache key for a part: its name for library parts, its content for embedded ones."""
        f = self.files.get(part)
        return part if f is None else ("emb", part, f.digest)

    def __init__(self, lib: Library, blocks: list[tuple[str, list[str], int]], source: str = "",
                 dirs: list | None = None, data: dict | None = None):
        self.lib = lib
        self.data: dict[str, bytes] = dict(data or {})     # `0 !DATA` files the document carries (pictures)
        self.files: dict[str, LFile] = {}
        self.order: list[str] = []
        self.external: set[str] = set()       # files read from the document's folder, not embedded
        self.dirs = [Path(d) for d in (dirs or [])]
        self._missing: set[str] = set()
        for name, lines, start in blocks:
            f = parse_kept(name, lines, source, start)
            if f.name in self.files:
                continue
            self.files[f.name] = f
            self.order.append(f.name)
        self._flat: dict[str, Flat] = {}

    def _find_external(self, key: str) -> LFile | None:
        """Files the document references from its own folder (multi-file LDR models, local parts)."""
        if key in self._missing or not self.dirs:
            return None
        for d in self.dirs:
            for sub in ("", "parts/", "p/", "models/", "s/"):
                p = d / (sub + key)
                cand = [p]
                if not p.exists():
                    # case-insensitive match in that folder
                    par = p.parent
                    if par.exists():
                        low = p.name.lower()
                        cand = [q for q in par.iterdir() if q.name.lower() == low]
                for q in cand:
                    if q.exists() and q.is_file():
                        text = q.read_text(encoding="utf-8", errors="replace").lstrip("\ufeff")
                        blocks = split_mpd(text)
                        if len(blocks) == 1 and blocks[0][0] == "main.ldr":
                            blocks = [(key, blocks[0][1], blocks[0][2])]
                        first = None
                        for name, lines, start in blocks:
                            f = parse_text(name, lines, str(q), start)
                            if f.name not in self.files:
                                self.files[f.name] = f
                                self.external.add(f.name)
                            first = first or f
                        if key not in self.files and first is not None:
                            self.files[key] = first
                            self.external.add(key)
                        return self.files.get(key)
        self._missing.add(key)
        return None

    def texture(self, name: str) -> bytes | None:
        """A texture's picture: carried by the document (`0 !DATA`), then beside it (textures/ first), then in the
        library."""
        key = norm_name(name)
        for k in (key, "textures/" + key, key.rsplit("/", 1)[-1]):
            if k in self.data:
                return self.data[k]
        for d in self.dirs:
            for sub in ("textures/", ""):
                q = d / (sub + key)
                if q.is_file() and q.suffix.lower() == ".png":
                    try:
                        return q.read_bytes()
                    except OSError:
                        pass
        return self.lib.texture(key)

    def file(self, name: str) -> LFile | None:
        key = norm_name(name)
        f = self.files.get(key)
        if f is not None:
            return f
        f = self.lib.file(key)
        if f is not None:
            return f
        f = self._find_external(key)
        if f is None and key.startswith("b/b") and self.lib.has(key[3:]):
            # LDBoxer's reduced "boxed" parts stand for the full part
            return self.lib.file(key[3:])
        return f

    def is_part(self, name: str) -> bool:
        """True for a part (a leaf of the model): library parts and embedded part files."""
        key = norm_name(name)
        if key not in self.files and not self.lib.has(key):
            self._find_external(key)
            if key not in self.files and key.startswith("b/b") and self.lib.has(key[3:]):
                return True
        f = self.files.get(key)
        if f is not None:
            k = f.kind.lower()
            if "part" in k or "shortcut" in k or "primitive" in k:
                return True
            if k in ("model", "submodel", "unofficial_model"):
                return False
            # untyped embedded file: a model if it references other models or has STEPs
            return not f.refs and len(f.tris) > 0
        lf = self.lib.file(key)
        return lf is not None

    def flat(self, name: str) -> Flat | None:
        key = norm_name(name)
        if key in self._flat:
            return self._flat[key]
        f = self.files.get(key)
        if f is None:
            if not self.lib.has(key) and self._find_external(key) is not None:
                return self.flat(key)
            if not self.lib.has(key) and key.startswith("b/b") and self.lib.has(key[3:]):
                return self.lib.flat(key[3:])
            return self.lib.flat(key)
        self._flat[key] = None  # cycle guard
        out = Library._flatten(f, lambda n: self.flat(n))
        self._flat[key] = out
        return out
