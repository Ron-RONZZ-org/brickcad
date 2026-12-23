"""Offscreen rendering of models (OpenGL 3.3 via moderngl), in the clean style of building instructions.

Parts are drawn instanced per part type; colour 16 takes the instance colour, edges (LDraw type 2
lines) are drawn dark. Highlighted parts can be shown normally while the rest is faded.
"""
from __future__ import annotations

import functools
import math
import threading
from dataclasses import dataclass

import numpy as np

_VS = """
#version 330
uniform mat4 vp;
in vec3 pos; in vec3 nrm; in vec4 col; in float inherit;
in vec4 m0; in vec4 m1; in vec4 m2; in vec4 m3; in vec4 icol;
out vec3 v_n; out vec4 v_c;
void main() {
    mat4 m = mat4(m0, m1, m2, m3);
    vec4 w = m * vec4(pos, 1.0);
    gl_Position = vp * w;
    v_n = normalize(mat3(m) * nrm);
    v_c = inherit > 0.5 ? icol : vec4(col.rgb, col.a * icol.a);
}
"""
_FS = """
#version 330
in vec3 v_n; in vec4 v_c;
uniform vec3 light; uniform vec3 eye_dir; uniform float ambient;
out vec4 f;
void main() {
    vec3 n = normalize(v_n);
    if (dot(n, eye_dir) > 0.0) n = -n;
    float d = abs(dot(n, light));
    float l = ambient + (1.0 - ambient) * d;
    f = vec4(v_c.rgb * l, v_c.a);
}
"""
# a part's printed or stuck-on pictures (TEXMAP): the picture over the colour of the face it is on - where the
# picture is see-through the part's colour shows - and nothing outside the picture
_TVS = """
#version 330
uniform mat4 vp;
in vec3 pos; in vec3 nrm; in vec2 uv; in vec4 col; in float inherit;
in vec4 m0; in vec4 m1; in vec4 m2; in vec4 m3; in vec4 icol;
out vec3 v_n; out vec4 v_c; out vec2 v_uv;
void main() {
    mat4 m = mat4(m0, m1, m2, m3);
    vec4 w = m * vec4(pos, 1.0);
    gl_Position = vp * w;
    v_n = normalize(mat3(m) * nrm);
    v_c = inherit > 0.5 ? icol : vec4(col.rgb, col.a * icol.a);
    v_uv = uv;
}
"""
_TFS = """
#version 330
in vec3 v_n; in vec4 v_c; in vec2 v_uv;
uniform vec3 light; uniform vec3 eye_dir; uniform float ambient; uniform float texfade; uniform float wash;
uniform sampler2D tex;
out vec4 f;
void main() {
    vec3 n = normalize(v_n);
    if (dot(n, eye_dir) > 0.0) n = -n;
    float d = abs(dot(n, light));
    float l = ambient + (1.0 - ambient) * d;
    vec4 t = texture(tex, v_uv);
    if (v_uv.x < 0.0 || v_uv.x > 1.0 || v_uv.y < 0.0 || v_uv.y > 1.0) t = vec4(0.0);
    vec3 c = mix(v_c.rgb, mix(t.rgb, vec3(1.0), wash), t.a);
    float a = max(v_c.a, t.a * texfade);
    f = vec4(c * l, a);
}
"""
_LVS = """
#version 330
uniform mat4 vp;
in vec3 pos; in vec4 m0; in vec4 m1; in vec4 m2; in vec4 m3; in vec4 ecol;
out vec4 v_c;
void main() {
    mat4 m = mat4(m0, m1, m2, m3);
    gl_Position = vp * (m * vec4(pos, 1.0));
    gl_Position.z -= 0.0004 * gl_Position.w;
    v_c = ecol;
}
"""
_LFS = """
#version 330
in vec4 v_c; out vec4 f;
void main() { f = v_c; }
"""
# the edge lines of a pass, drawn on a layer of their own, laid over the picture (premultiplied, pixel for pixel)
_QVS = """
#version 330
in vec2 pos;
void main() { gl_Position = vec4(pos, 0.0, 1.0); }
"""
_QFS = """
#version 330
uniform sampler2D tex;
out vec4 f;
void main() { f = texelFetch(tex, ivec2(gl_FragCoord.xy), 0); }
"""


def _uncrowded(px: np.ndarray, cap: float = 0.4, r: int = 2) -> np.ndarray:
    """A layer of edge lines (premultiplied RGBA, rows of uint8) faded where the lines crowd: where they cover more
    than `cap` of the (2r + 1)-pixel square round a pixel they are faded there until they cover that much. A white
    fluted column 92947 at a building's scale - 730 lines on a 2 x 2 round brick, its flutes a pixel apart - was
    drawn all but black, and a designer took a plain round brick instead (round 33's bank); a stud's ring seen
    from far off is the same. One line (a part's outline), a corner where lines meet, lines three pixels apart are
    left as they were drawn."""
    a = px[..., 3].astype(np.float64) / 255.0
    if not a.any():
        return px
    k = 2 * r + 1
    c = np.pad(np.pad(a, r).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    mean = (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)
    f = np.minimum(1.0, cap / np.maximum(mean, 1e-9))
    if (f >= 1.0).all():
        return px
    return np.rint(px.astype(np.float64) * f[..., None]).astype(np.uint8)


def look(eye, target, up):
    f = target - eye
    f = f / np.linalg.norm(f)
    s = np.cross(f, up); s /= np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def ortho(w, h, n, f):
    m = np.eye(4)
    m[0, 0], m[1, 1], m[2, 2] = 2 / w, 2 / h, -2 / (f - n)
    m[2, 3] = -(f + n) / (f - n)
    return m


def persp(fovy, aspect, n, f):
    t = 1 / math.tan(math.radians(fovy) / 2)
    m = np.zeros((4, 4))
    m[0, 0], m[1, 1] = t / aspect, t
    m[2, 2], m[2, 3] = (f + n) / (n - f), 2 * f * n / (n - f)
    m[3, 2] = -1
    return m


@dataclass
class View:
    lat: float = 30.0       # degrees above the horizon
    lon: float = 45.0       # degrees around the vertical, 0 = looking from the front (-Z side)
    zoom: float = 1.0
    perspective: bool = False
    target: tuple | None = None


def project(points, bbox, size=(800, 600), view: "View | None" = None):
    """World points -> pixel coordinates of an orthographic render framed on `bbox` (the same arithmetic as
    Renderer.render without perspective or target): (N, 2) array, x right, y down."""
    view = view or View()
    W, H = size
    flip = np.diag([1.0, -1.0, -1.0, 1.0])
    Pw = np.asarray(bbox, float) @ flip[:3, :3].T
    center = (Pw.min(0) + Pw.max(0)) / 2
    la, lo_ = math.radians(view.lat), math.radians(view.lon)
    d = np.array([math.cos(la) * math.sin(lo_), math.sin(la), math.cos(la) * math.cos(lo_)])
    radius = np.linalg.norm(Pw - center, axis=1).max() + 1
    up = np.array([0, 1.0, 0]) if abs(d[1]) < 0.99 else np.array([0, 0, -1.0])
    eye = center + d * radius * 3
    V = look(eye, center, up)
    q = (Pw - center) @ V[:3, :3].T
    shift = V[:3, :3].T @ np.array([(q[:, 0].max() + q[:, 0].min()) / 2, (q[:, 1].max() + q[:, 1].min()) / 2, 0.0])
    center, eye = center + shift, eye + shift
    V = look(eye, center, up)
    q = (Pw - center) @ V[:3, :3].T
    scale = max((np.ptp(q[:, 0]) + 4) / W, (np.ptp(q[:, 1]) + 4) / H) / view.zoom
    p = (np.asarray(points, float).reshape(-1, 3) @ flip[:3, :3].T - center) @ V[:3, :3].T
    return np.stack([W / 2 + p[:, 0] / scale, H / 2 - p[:, 1] / scale], 1)


# One OpenGL context for the process, drawn with by one thread at a time, made current on that thread first: the
# MCP server runs each tool call on a worker thread of a pool, and a context current only on the thread that made
# it took the whole server down (SIGSEGV) at the second picture drawn on another thread.
_GL = threading.RLock()


def _standalone_context():
    """An OpenGL 3.3 context without a window. macOS and a Linux desktop give one as they are; a Linux machine
    with no display (a server, a container, a virtual machine) has no X server to ask, and there the context
    comes from EGL - Mesa's, which draws in software where there is no GPU. EGL hands out the GL functions
    through libGL, so that is needed too (Debian/Ubuntu: libegl1, libgl1 and libgl1-mesa-dri; Fedora:
    mesa-libEGL, mesa-libGL and mesa-dri-drivers)."""
    import os
    import sys

    import moderngl
    tried = []
    backends = [None]
    if sys.platform.startswith("linux"):
        # (no display: EGL first - asking X for a context only fails after looking for libGL)
        backends = ["egl", None] if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY") else [None, "egl"]
    for backend in backends:
        try:
            if backend is None:
                return moderngl.create_standalone_context(require=330)
            return moderngl.create_standalone_context(require=330, backend=backend)
        except Exception as e:                                          # (moderngl raises plain Exception)
            tried.append(f"{backend or 'default'}: {e}")
    raise RuntimeError("no OpenGL 3.3 context could be made for rendering (" + "; ".join(tried) + "). On a Linux "
                       "machine without a display install Mesa's EGL, libGL and the software driver - Debian/Ubuntu: "
                       "`apt install libegl1 libgl1 libgl1-mesa-dri`, Fedora: "
                       "`dnf install mesa-libEGL mesa-libGL mesa-dri-drivers`")


def _current(fn):
    @functools.wraps(fn)
    def wrap(self, *a, **k):
        with _GL, self.ctx:
            return fn(self, *a, **k)
    return wrap


class Renderer:
    _ctx = None

    def __init__(self, lib):
        self.lib = lib
        self._parts: dict = {}
        self._tex: dict = {}
        with _GL:
            if Renderer._ctx is None:
                Renderer._ctx = _standalone_context()
            self.ctx = Renderer._ctx
            with self.ctx:
                self.prog = self.ctx.program(vertex_shader=_VS, fragment_shader=_FS)
                self.lprog = self.ctx.program(vertex_shader=_LVS, fragment_shader=_LFS)
                self.tprog = self.ctx.program(vertex_shader=_TVS, fragment_shader=_TFS)
                self.qprog = self.ctx.program(vertex_shader=_QVS, fragment_shader=_QFS)
                self.quad = self.ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], "f4").tobytes())

    def _pictures(self, flat, scope) -> dict | None:
        """The pictures of a part's texture layer, name -> bytes; None if it has none, or one of them is nowhere
        to be found (then the part is drawn as a renderer without textures draws it: its FALLBACK)."""
        if flat.tex_tris is None or not len(flat.tex_tris):
            return None
        out = {}
        for n in sorted(set(flat.tex_name.tolist())):
            b = scope.texture(n) if scope is not None and hasattr(scope, "texture") else self.lib.texture(n)
            if b is None:
                return None
            out[n] = b
        return out

    def _gl_texture(self, data: bytes):
        import hashlib
        import io

        import moderngl
        from PIL import Image
        h = hashlib.blake2b(data, digest_size=12).hexdigest()
        tx = self._tex.get(h)
        if tx is not None:
            return tx
        im = Image.open(io.BytesIO(data)).convert("RGBA")
        if max(im.size) > 2048:
            k = 2048 / max(im.size)
            im = im.resize((max(1, round(im.size[0] * k)), max(1, round(im.size[1] * k))), Image.LANCZOS)
        # (rows from the top: texture coordinate v = 0 is the picture's top row, as TEXMAP has it)
        tx = self.ctx.texture(im.size, 4, im.tobytes())
        tx.build_mipmaps()
        tx.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        tx.repeat_x = tx.repeat_y = False
        try:
            tx.anisotropy = 8.0
        except Exception:
            pass
        self._tex[h] = tx
        return tx

    def _vbo(self, t, colors, uv=None):
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        cols = np.zeros((len(t), 4), np.float32)
        inh = np.zeros(len(t), np.float32)
        for code in np.unique(colors):
            sel = colors == code
            if code == 16:
                inh[sel] = 1
            else:
                c = self.lib.colours.get(int(code))
                cols[sel] = [*(np.array(c.rgb) / 255.0), c.alpha / 255.0]
        parts = [t.reshape(-1, 3), np.repeat(n, 3, 0)]
        if uv is not None:
            parts.append(uv.reshape(-1, 2))
        v = np.concatenate(parts + [np.repeat(cols, 3, 0), np.repeat(inh, 3)[:, None]], 1).astype("f4")
        return self.ctx.buffer(v.tobytes()), len(v)

    def _part(self, key, flat, scope=None):
        pics = self._pictures(flat, scope)
        if pics is not None:
            import hashlib
            key = (key, tuple((n, hashlib.blake2b(b, digest_size=8).hexdigest()) for n, b in pics.items()))
        hit = self._parts.get(key)
        if hit is not None:
            return hit
        t, tc, lines = flat.tris, flat.tri_color, flat.lines
        if pics is not None:
            if flat.hide is not None:
                t, tc = t[~flat.hide], tc[~flat.hide]
            if flat.line_hide is not None and len(lines):
                lines = lines[~flat.line_hide]
        if not len(t) and pics is None:
            self._parts[key] = None
            return None
        vbo, nv = self._vbo(t, tc) if len(t) else (None, 0)
        lines = lines.reshape(-1, 3).astype("f4") if len(lines) else None
        lbo = self.ctx.buffer(lines.tobytes()) if lines is not None else None
        tgroups = []
        for name, data in (pics or {}).items():
            sel = flat.tex_name == name
            tb, tn = self._vbo(flat.tex_tris[sel], flat.tex_color[sel], flat.tex_uv[sel])
            tgroups.append((tb, tn, self._gl_texture(data)))
        self._parts[key] = (vbo, nv, lbo, 0 if lines is None else len(lines), tgroups)
        return self._parts[key]

    def _lines(self, lbo, inst_):
        """A part's edge lines, once for each placing in inst_ (its matrix and the lines' colour)."""
        ebo = self.ctx.buffer(inst_.tobytes())
        lvao = self.ctx.vertex_array(self.lprog, [(lbo, "3f", "pos"),
                                                  (ebo, "4f 4f 4f 4f 4f/i", "m0", "m1", "m2", "m3", "ecol")])
        lvao.render(mode=self.ctx.LINES, instances=len(inst_))
        lvao.release(); ebo.release()

    def _lines_laid_over(self, fbo, later, size, layer):
        """The edge lines of the parts a pass drew solid, drawn after all of them on a layer of their own - hidden
        by the same faces, in front of the same faces as when each was drawn with its part - and laid over the
        picture, faded where they crowd (_uncrowded). They write their depth as before: what a later pass draws
        is hidden by them as it was."""
        W, H = size
        if not layer:
            layer["ms"] = self.ctx.framebuffer(color_attachments=[self.ctx.renderbuffer((W, H), 4, samples=4)],
                                               depth_attachment=fbo.depth_attachment)
            layer["out"] = self.ctx.framebuffer(color_attachments=[self.ctx.renderbuffer((W, H), 4)])
        lf = layer["ms"]
        lf.use()
        lf.depth_mask = False                             # (the colour cleared, the depth kept)
        lf.clear(0.0, 0.0, 0.0, 0.0)
        lf.depth_mask = True
        self.ctx.disable(self.ctx.BLEND)
        for lbo, inst_ in later:
            inst_ = inst_.copy()
            inst_[:, 19] = 1.0           # (opaque, as drawn on the picture itself: the layer's alpha says how much
            self._lines(lbo, inst_)      # of a pixel lines cover)
        self.ctx.copy_framebuffer(layer["out"], lf)
        px = np.frombuffer(layer["out"].read(components=4), np.uint8).reshape(H, W, 4)
        tx = self.ctx.texture((W, H), 4, np.ascontiguousarray(_uncrowded(px)).tobytes())
        fbo.use()
        mask_ = fbo.depth_mask
        fbo.depth_mask = False
        self.ctx.disable(self.ctx.DEPTH_TEST)
        self.ctx.enable(self.ctx.BLEND)
        self.ctx.blend_func = self.ctx.ONE, self.ctx.ONE_MINUS_SRC_ALPHA
        tx.use(0)
        self.qprog["tex"].value = 0
        vao = self.ctx.vertex_array(self.qprog, [(self.quad, "2f", "pos")])
        vao.render(mode=self.ctx.TRIANGLE_STRIP)
        vao.release(); tx.release()
        self.ctx.blend_func = self.ctx.SRC_ALPHA, self.ctx.ONE_MINUS_SRC_ALPHA
        self.ctx.disable(self.ctx.BLEND)
        self.ctx.enable(self.ctx.DEPTH_TEST)
        fbo.depth_mask = mask_

    @_current
    def render(self, instances, scope, path=None, size=(800, 600), view: View | None = None,
               highlight: set | None = None, background=(1, 1, 1), bbox=None, edges=True, others: str = "fade",
               ambient: float = 0.42, glass: bool = False, alpha: bool = False):
        """instances: list of Instance (world). highlight: indices drawn solid; others faded.
        ambient: how bright a face turned away from the light is (0.42: strong shading, white reads as grey
        in shadow; 0.62: white stays white). glass: transparent colours are drawn see-through, after everything
        else (off: they are drawn solid - what the booklet comparison was calibrated on).
        alpha: a transparent RGBA image with the background cleared (for compositing a hero render on
        artwork); the background colour is ignored. Returns a PIL image (and writes `path` if given)."""
        from PIL import Image
        view = view or View()
        W, H = size
        fbo = self.ctx.framebuffer(color_attachments=[self.ctx.renderbuffer((W, H), 4, samples=4)],
                                   depth_attachment=self.ctx.depth_renderbuffer((W, H), samples=4))
        out_fbo = self.ctx.framebuffer(color_attachments=[self.ctx.renderbuffer((W, H), 4)])
        fbo.use()
        if alpha:
            fbo.clear(0.0, 0.0, 0.0, 0.0)
        else:
            fbo.clear(*background, 1.0)
        self.ctx.enable(self.ctx.DEPTH_TEST)
        self.ctx.disable(self.ctx.CULL_FACE)
        # bounds
        pts = []
        for ins in instances:
            f = scope.flat(ins.part)
            if f is None or not len(f.tris):
                continue
            lo, hi = f.bbox()
            c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            pts.append(c @ ins.m[:3, :3].T + ins.m[:3, 3])
        if not pts:
            if alpha:
                img = Image.new("RGBA", size, (0, 0, 0, 0))
            else:
                img = Image.new("RGB", size, tuple(int(255 * b) for b in background))
            if path:
                img.save(path)
            return img
        P = np.vstack(pts) if bbox is None else np.asarray(bbox)
        # LDraw is -Y up: flip Y for the camera
        flip = np.diag([1.0, -1.0, -1.0, 1.0])
        Pw = P @ flip[:3, :3].T
        center = Pw.mean(0) if view.target is None else (np.asarray(view.target, float) @ flip[:3, :3].T)
        center = (Pw.min(0) + Pw.max(0)) / 2 if view.target is None else center
        la, lo_ = math.radians(view.lat), math.radians(view.lon)
        d = np.array([math.cos(la) * math.sin(lo_), math.sin(la), math.cos(la) * math.cos(lo_)])
        radius = np.linalg.norm(Pw - center, axis=1).max() + 1
        eye = center + d * radius * 3
        V = look(eye, center, np.array([0, 1.0, 0]) if abs(d[1]) < 0.99 else np.array([0, 0, -1.0]))
        q = (Pw - center) @ V[:3, :3].T
        if view.target is None:
            # centre the picture on the projected extent, not on the 3D box centre
            shift = V[:3, :3].T @ np.array([(q[:, 0].max() + q[:, 0].min()) / 2, (q[:, 1].max() + q[:, 1].min()) / 2, 0.0])
            center = center + shift
            eye = eye + shift
            V = look(eye, center, np.array([0, 1.0, 0]) if abs(d[1]) < 0.99 else np.array([0, 0, -1.0]))
            q = (Pw - center) @ V[:3, :3].T
        span_x, span_y = np.ptp(q[:, 0]) + 4, np.ptp(q[:, 1]) + 4
        scale = max(span_x / W, span_y / H) / view.zoom
        if view.perspective:
            Pm = persp(30, W / H, radius * 0.5, radius * 6)
            dist = max(span_x / W * H, span_y) / 2 / math.tan(math.radians(15)) / view.zoom
            eye = center + d * (dist + radius)
            V = look(eye, center, np.array([0, 1.0, 0]) if abs(d[1]) < 0.99 else np.array([0, 0, -1.0]))
            Pm = persp(30, W / H, max(dist - radius * 1.5, 1), dist + radius * 2)
        else:
            near_, far_ = radius * 0.5, radius * 6
            if bbox is not None and pts:
                # (a picture framed on some parts: the planes that cut what is drawn take in all of it - framed on
                # one building of a town square, the buildings in front of it were drawn cut through where they
                # came nearer the camera than half the building's own size; round 32. Not a perspective's:
                # nothing behind its eye can be drawn)
                t_ = (np.vstack(pts) @ flip[:3, :3].T - center) @ d
                to_eye = float(np.linalg.norm(eye - center))
                near_ = min(near_, to_eye - float(t_.max()) - 2.0)
                far_ = max(far_, to_eye - float(t_.min()) + 2.0)
            Pm = ortho(W * scale, H * scale, near_, far_)
        VP = (Pm @ V @ flip).astype("f4")
        light = np.array([0.3, 0.8, 0.5]); light /= np.linalg.norm(light)
        self.prog["vp"].write(VP.T.tobytes())
        self.prog["light"].value = tuple(float(x) for x in light)
        self.prog["eye_dir"].value = tuple(float(x) for x in d)
        self.prog["ambient"].value = float(ambient)
        self.lprog["vp"].write(VP.T.tobytes())
        self.tprog["vp"].write(VP.T.tobytes())
        self.tprog["light"].value = tuple(float(x) for x in light)
        self.tprog["eye_dir"].value = tuple(float(x) for x in d)
        self.tprog["ambient"].value = float(ambient)
        self.tprog["tex"].value = 0
        groups: dict = {}
        layer: dict = {}                                  # (the lines' own layer, made when first wanted)
        for k, ins in enumerate(instances):
            if ins.role == "decor" and False:
                continue
            key = scope.key(ins.part) if hasattr(scope, "key") else ins.part
            groups.setdefault((key, ins.part), []).append(k)
        clear = (lambda k: self.lib.colours.get(instances[k].color).alpha < 255) if glass else (lambda k: False)
        # others="fade" is an x-ray: the faded parts go down first, as a ghost that hides nothing, and the
        # highlighted ones are drawn over them whole - a gear train inside four walls shows through all of them
        # (drawn after the solid parts, every wall in front laid its veil and its edge lines over the mechanism)
        xray = others == "fade" and highlight is not None
        for solid_pass in ((False, True, None) if xray else (True, False, None)):
            if solid_pass is None and not glass:
                break
            see_through = (solid_pass is False and others == "fade") or solid_pass is None
            if see_through:
                self.ctx.enable(self.ctx.BLEND)
                self.ctx.blend_func = self.ctx.SRC_ALPHA, self.ctx.ONE_MINUS_SRC_ALPHA
            else:
                self.ctx.disable(self.ctx.BLEND)
            fbo.depth_mask = not see_through              # what is see-through hides nothing behind it
            later = []                                    # (the lines of the parts drawn solid: after them all)
            for (key, part), ks in groups.items():
                f = scope.flat(part)
                if f is None:
                    continue
                g = self._part(key, f, scope)
                if g is None:
                    continue
                vbo, nv, lbo, nl, tgroups = g
                if solid_pass is None:                    # the see-through parts, last
                    sel = [k for k in ks if clear(k)]
                    solid_here = lambda k: highlight is None or k in highlight
                else:
                    sel = [k for k in ks if (highlight is None or k in highlight) == solid_pass and not clear(k)]
                    solid_here = lambda k, sp=solid_pass: sp
                if not sel:
                    continue
                mats, cols, ecols = [], [], []
                for k in sel:
                    ins = instances[k]
                    mats.append(ins.m.T.astype("f4").ravel())
                    c = self.lib.colours.get(ins.color)
                    rgb = np.array(c.rgb) / 255.0
                    if solid_here(k) or others == "normal":
                        a = c.alpha / 255.0
                        if glass and a < 1.0:
                            # real clear plastic hides little: a lamp must show through four walls of it, and
                            # the lamp itself (a coloured clear part) should read as its colour
                            pale = min(c.rgb) > 215
                            a *= 0.28 if pale else 0.8
                            ea = 0.22 if pale else 0.6
                        e = np.array(c.edge) / 255.0          # LDConfig edge colours are made for this
                        ea = 1.0
                    elif others == "dim":
                        rgb = rgb * 0.55 + 0.45            # washed out but solid
                        a = c.alpha / 255.0
                        e = np.array([0.55, 0.55, 0.55])
                        ea = 0.8
                    else:
                        a, e, ea = 0.12, np.array([0.6, 0.6, 0.6]), 0.25
                    cols.append([*rgb, a])
                    ecols.append([*e, ea])
                ibo = self.ctx.buffer(np.concatenate([np.array(mats, "f4"), np.array(cols, "f4")], 1).tobytes())
                if vbo is not None:
                    vao = self.ctx.vertex_array(self.prog, [(vbo, "3f 3f 4f 1f", "pos", "nrm", "col", "inherit"),
                                                            (ibo, "4f 4f 4f 4f 4f/i", "m0", "m1", "m2", "m3", "icol")])
                    vao.render(instances=len(sel))
                    vao.release()
                if tgroups:
                    self.tprog["texfade"].value = 0.12 if (solid_pass is False and others == "fade") else 1.0
                    # (a picture on a part washed out as the part is: an earlier step's sticker)
                    self.tprog["wash"].value = 0.45 if (solid_pass is False and others == "dim") else 0.0
                    for tb, tn, tx in tgroups:
                        tx.use(0)
                        tvao = self.ctx.vertex_array(self.tprog, [(tb, "3f 3f 2f 4f 1f", "pos", "nrm", "uv", "col", "inherit"),
                                                                  (ibo, "4f 4f 4f 4f 4f/i", "m0", "m1", "m2", "m3", "icol")])
                        tvao.render(instances=len(sel))
                        tvao.release()
                if edges and lbo is not None:
                    inst_ = np.concatenate([np.array(mats, "f4"), np.array(ecols, "f4")], 1)
                    if see_through:
                        self._lines(lbo, inst_)
                    else:
                        later.append((lbo, inst_))
                ibo.release()
            if later:
                self._lines_laid_over(fbo, later, (W, H), layer)
            if highlight is None and solid_pass is True and not glass:
                break
        fbo.depth_mask = True
        self.ctx.disable(self.ctx.BLEND)
        self.ctx.copy_framebuffer(out_fbo, fbo)
        for f_ in layer.values():
            for a in f_.color_attachments:
                a.release()
            f_.release()
        data = out_fbo.read(components=4 if alpha else 3)
        img = Image.frombytes("RGBA" if alpha else "RGB", (W, H), data).transpose(Image.FLIP_TOP_BOTTOM)
        for a in fbo.color_attachments:
            a.release()
        fbo.depth_attachment.release()
        fbo.release()
        out_fbo.color_attachments[0].release()
        out_fbo.release()
        if path:
            img.save(path)
        return img
