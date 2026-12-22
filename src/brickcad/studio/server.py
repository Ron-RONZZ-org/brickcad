"""The studio's local web server: the page (web/studio), and the model it shows as data.

    brickcad studio model.mpd            # open a model and the page
    open_studio (MCP tool)               # the agent's own session, shown to the person, live

The page and an agent work on one Session: what the agent changes the page shows (it follows the session's
revision through /api/events), and what the person changes by hand on the page (/api/edit: move, turn,
recolour, delete, add on a seat, undo - studio/edits.py) the agent finds with changes(since=rev). Edits and the
agent's tool calls take turns (mcp_server._EDIT), and the page's reads of the model wait for the change under way.
With mcp=True the same process also serves brickcad's MCP tools at /mcp (streamable HTTP) - an agent connected
there builds in the model the page shows. The page's selection is kept at /api/selection, for an agent to read
what the person points at.

Several agents, each in a project of its own, each have a studio of their own: the port asked for (8766) or the
next free one, and the page names the folder its brickcad works in.

Routes: GET /  /static/<path>  /api/session  /api/scene?model=  /api/colours  /api/mesh?key=&q=
/api/texture?name=&color= (a picture a part is drawn with: a sticker's)  /api/sticker-sheet?model= (a PDF)  /api/build
/api/motions  /api/selection  /api/examples  /api/events (server-sent events);  POST /api/motion  /api/open
/api/selection  /api/edit (POSTs carry the header X-Brickcad: 1, which a page of another site cannot send)."""
from __future__ import annotations

import asyncio
import copy
import json
import os
import threading
import time
import webbrowser
from pathlib import Path

WEB = Path(__file__).resolve().parent.parent / "web" / "studio"
_TYPES = {".js": "text/javascript", ".css": "text/css", ".html": "text/html", ".hdr": "application/octet-stream",
          ".jpg": "image/jpeg", ".png": "image/png", ".json": "application/json", ".txt": "text/plain",
          ".md": "text/markdown"}


class Studio:
    def __init__(self, session_getter=None, port: int = 8766, host: str = "127.0.0.1", shared: bool = False):
        from .. import mcp_server as m
        self.m = m
        self.get = session_getter or m._sess
        self.port, self.host = port, host
        # shared: the page shows the session an agent works in (open_studio) - no other model is opened there,
        # it would take away the one the agent is building
        self.shared = shared
        self.locks: dict = {}                  # kind -> lock: one long piece of work of each kind at a time
        self.cache: dict = {}
        self.meshes: dict = {}                 # (part, quality, lines) -> its mesh as sent (kept apart: see _keep)
        self.working: dict = {}                # what is being worked out now -> an event set when it is done
        self._tell = threading.Lock()
        self.stands: dict = {}                 # (session, revision, model, motions so far) -> the session so posed
        self.selection: dict = dict(ids=[], rev=None, at=0.0)
        self.server = None
        self.thread = None

    # ------------------------------------------------------------------ data (blocking; called in threads)
    def _cached(self, kind, model, fn, *extra, long: bool = False, lane: str | None = None):
        """fn(session) for the model shown, kept for the session's revision. Worked out between two changes to
        the model, never during one (an agent's tool call, an edit on the page): a quick one with the changes
        held back meanwhile; a long one (a build plan, a motion: seconds) on a copy of the session as it stood,
        so that the agent and the person go on changing the model meanwhile. Long ones of a kind go one at a
        time - of a `lane`, where one is given: what the page asks for ahead of the person has a lane of its
        own, so that what the person asks for does not wait behind it - and the very same thing asked for
        twice at once is worked out once."""
        s = self.get()
        key = (kind, id(s), s.rev, model or s.main, *extra)
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        if long:
            with self._tell:
                ev = self.working.get(key)
                if ev is None:
                    self.working[key] = threading.Event()
            if ev is not None:
                ev.wait(900.0)
                hit = self.cache.get(key)
                # (not there: it failed, or the model changed meanwhile - worked out here, for the model as it is)
                return hit if hit is not None else self._cached(kind, model, fn, *extra, long=True, lane=lane)
            try:
                return self._long(kind, model, fn, extra, lane)
            finally:
                with self._tell:
                    self.working.pop(key).set()
        with self.m._EDIT:
            hit = self.cache.get(key)
            if hit is None:
                hit = fn(s)
                # (changed by what it did itself: not kept for the revision it was asked for)
                if self.get() is s and s.rev == key[2]:
                    self._keep(key, hit)
        return hit

    def _long(self, kind, model, fn, extra, lane):
        with self.locks.setdefault(lane or kind, threading.Lock()):
            with self.m._EDIT:
                s = self.get()
                key = (kind, id(s), s.rev, model or s.main, *extra)
                hit = self.cache.get(key)
                if hit is None:
                    c = _frozen(s)
                    c._frozen_of = (id(s), s.rev)
            if hit is None:
                hit = fn(c)
                self._keep(key, hit)
        return hit

    def _keep(self, key, hit):
        """Kept, the oldest let go first: at most 48 things, and motions' frames up to 300 MB of them. (The
        parts' meshes were kept in the same place and everything was thrown out at 64 things: a model of 60
        kinds of part kept one motion at a time, and the motion it had worked out ahead not at all.)"""
        self.cache.pop(key, None)
        self.cache[key] = hit
        big = lambda v: len(v.get("mats") or "") if isinstance(v, dict) else 0
        while len(self.cache) > 48 or (len(self.cache) > 1 and sum(big(v) for v in self.cache.values()) > 3.0e8):
            self.cache.pop(next(iter(self.cache)))

    def session_info(self) -> dict:
        s = self.get()
        # folder: where this brickcad works - an agent's project (its server runs there), where its models are
        # saved; several agents' pages side by side are told apart by it
        return dict(rev=s.rev, model=s.main, models=list(s.models), path=str(getattr(s, "path", "") or ""),
                    parts=sum(len(v.refs) for v in s.models.values()), shared=self.shared, folder=str(self.m._here()))

    def scene(self, model=None) -> dict:
        from .scene import scene
        return self._cached("scene", model, lambda s: scene(s, model or None))

    def colours(self) -> dict:
        from .scene import colour_table
        return self._cached("colours", None, lambda s: colour_table(s.lib))

    def mesh(self, key: str, quality: str, lines: bool = False) -> bytes:
        from ..config import paths
        from .meshes import mesh_bytes
        s = self.get()
        with self.m._EDIT:
            scope = s.doc().scope
        mk = (key, quality, lines)
        hit = self.meshes.get(mk)
        if hit is not None and hit[0] == id(scope):
            return hit[1]
        data = mesh_bytes(scope, key, quality, cache_dir=paths().cache / "studio", lines=lines)
        while len(self.meshes) > 1500:
            self.meshes.pop(next(iter(self.meshes)), None)
        self.meshes[mk] = (id(scope), data)
        return data

    def texture(self, name: str, color: int) -> bytes | None:
        """A picture a part is drawn with (texture_png), from the model as it stands."""
        from .meshes import texture_png
        s = self.get()
        with self.m._EDIT:
            scope = s.doc().scope
        mk = ("tex", name, int(color))
        hit = self.meshes.get(mk)
        if hit is not None and hit[0] == id(scope):
            return hit[1]
        data = texture_png(scope, s.lib, name, int(color))
        if data is not None:
            self.meshes[mk] = (id(scope), data)
        return data

    def sticker_sheet(self, model=None) -> bytes | None:
        """The model's stickers on A4 at true size, a PDF to print and cut out (stickers.sheet); None: it has
        none."""
        import tempfile
        from .. import stickers as _stk
        s = self.get()
        with tempfile.TemporaryDirectory() as d:
            with self.m._EDIT:
                res = _stk.sheet(s, Path(d) / "stickers", model=model or None)
            pdf = res.get("pdf")
            return Path(pdf).read_bytes() if pdf and Path(pdf).exists() else None

    def build(self, model=None) -> dict:
        from .scene import build_plan
        return self._cached("build", model, lambda s: build_plan(s, model or None), long=True)

    def motions(self, model=None) -> dict:
        from .motions import list_motions
        return self._cached("motions", model, lambda s: list_motions(s, model or None), long=True)

    def motion(self, req: dict) -> dict:
        """One motion's frames, from where the model stands: as built, or - `pose`: the motions made before it,
        [{part, about, mode, q}], each taken q from where the one before left the model - as those left it.
        One motion over, the next goes on from there: a boom raised stays up while its jib goes out. The
        pose is kept here, beside the model (the model's own lines, and the agent's work in it, are untouched);
        `stand` in the reply is where the parts stand before this motion begins."""
        from .motions import motion_frames, stand_rows
        part, about = req.get("part"), req.get("about") or None
        mode = "slide" if req.get("mode") == "slide" else "turn"
        model = req.get("model") or None
        chain = tuple((str(p.get("part")), p.get("about") or None, "slide" if p.get("mode") == "slide" else "turn",
                       round(float(p.get("q") or 0.0), 3)) for p in (req.get("pose") or [])[:200])

        def work(c):
            st, notes = self._stood(c, model, chain)
            d = motion_frames(st, part, about, mode, model)
            if chain:
                d["stand"] = stand_rows(c, st, model)
                d["pose"] = notes
            return d
        # (ahead: asked for by the page before the person did - see _cached)
        return self._cached("motion", model, work, part, about, mode, chain, long=True,
                            lane="motion ahead" if req.get("ahead") and not chain else None)

    def _stood(self, c, model, chain):
        """The session copy `c` standing as the motions of `chain` leave it, one after the other (each kept:
        one more motion is one more drive, not all of them again), and what came of each."""
        if not chain:
            return c, []
        key = (getattr(c, "_frozen_of", id(c)), model or c.main, chain)
        hit = self.stands.get(key)
        if hit is None:
            from .motions import stand_after
            prev, notes = self._stood(c, model, chain[:-1])
            part, about, mode, q = chain[-1]
            st, note = stand_after(prev, part, about, mode, q, model)
            hit = (st, notes + [note])
            while len(self.stands) >= 24:
                self.stands.pop(next(iter(self.stands)))
            self.stands[key] = hit
        return hit

    def open(self, path: str) -> dict:
        if self.shared:
            return dict(error="this page shows the model an agent is working on: ask the agent to open another "
                              "one (opening it here would take its model away)")
        p = Path(path).expanduser()
        if not p.exists() or p.suffix.lower() not in (".ldr", ".mpd", ".dat", ".io"):
            return dict(error=f"no model at {path}")
        with self.m._EDIT:
            # (the page draws it as soon as it is read: the health check of a scene of 375,000 parts took 165 s
            # before the page could start - the Check button asks for it)
            res = json.loads(self.m.open_model(str(p), check=False))
            self.cache.clear()
            self.stands.clear()
        if "error" in res:
            return res
        return dict(ok=True, **res)

    def edit(self, req: dict) -> dict:
        """An edit the person makes on the page (studio/edits.py): one step of the session's history."""
        from .edits import edit
        with self.m._EDIT:
            return edit(self, self.get(), req)

    def examples(self) -> list:
        """The models of brickcad's own page (in a working copy of brickcad, not in an install)."""
        from ..config import ROOT
        out = []
        for f in sorted((ROOT / "docs" / "assets" / "models").glob("*.mpd")):
            out.append(dict(name=f.stem, run=f.stem, path=str(f)))
        return out

    def here(self, limit: int = 40) -> list:
        """The models in the folder brickcad works in and the folders under it (three deep), newest first."""
        return models_in(self.m._here(), limit)

    # ------------------------------------------------------------------ the web app
    def app(self, with_mcp: bool = False):
        from starlette.applications import Starlette
        from starlette.concurrency import run_in_threadpool
        from starlette.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
        from starlette.routing import Route

        def js(x, status=200):
            return Response(json.dumps(x, separators=(",", ":"), default=_jd), status, media_type="application/json")

        def _dump(x):
            return json.dumps(x, separators=(",", ":"), default=_jd).encode()

        async def js_big(x):
            # (a scene of 375,000 parts is 74 MB of JSON: written out in a thread, not on the loop that serves the
            # meshes and the events meanwhile; round 36)
            return Response(await run_in_threadpool(_dump, x), media_type="application/json")

        def guarded(fn):
            async def inner(req):
                if req.method == "POST" and req.headers.get("x-brickcad") != "1":
                    return JSONResponse(dict(error="missing X-Brickcad header"), 403)
                try:
                    return await fn(req)
                except Exception as e:                      # (the page shows it)
                    return JSONResponse(dict(error=f"{type(e).__name__}: {e}"), 500)
            return inner

        async def index(req):
            return HTMLResponse((WEB / "index.html").read_text(encoding="utf-8"),
                                headers={"Cache-Control": "no-cache"})

        async def static(req):
            rel = req.path_params["path"]
            p = (WEB / rel).resolve()
            if WEB.resolve() not in p.parents or not p.is_file():
                return JSONResponse({"error": "not found"}, 404)
            heavy = p.suffix in (".hdr", ".jpg", ".png") or "vendor" in p.parts
            return FileResponse(p, media_type=_TYPES.get(p.suffix, None),
                                headers={"Cache-Control": "max-age=86400" if heavy else "no-cache"})

        async def session(req):
            return js(self.session_info())

        async def scene(req):
            return await js_big(await run_in_threadpool(self.scene, req.query_params.get("model")))

        async def colours(req):
            return js(await run_in_threadpool(self.colours))

        async def mesh(req):
            data = await run_in_threadpool(self.mesh, req.query_params["key"], req.query_params.get("q", "photo"),
                                           req.query_params.get("lines") == "1")
            return Response(data, media_type="application/octet-stream", headers={"Cache-Control": "no-cache"})

        async def texture(req):
            data = await run_in_threadpool(self.texture, req.query_params["name"], int(req.query_params.get("color", "16")))
            if data is None:
                return JSONResponse({"error": "no such picture"}, 404)
            return Response(data, media_type="image/png", headers={"Cache-Control": "max-age=3600"})

        async def sticker_sheet(req):
            data = await run_in_threadpool(self.sticker_sheet, req.query_params.get("model"))
            if data is None:
                return JSONResponse({"error": "no stickers in this model"}, 404)
            return Response(data, media_type="application/pdf",
                            headers={"Cache-Control": "no-cache", "Content-Disposition": 'inline; filename="stickers.pdf"'})

        async def build(req):
            return await js_big(await run_in_threadpool(self.build, req.query_params.get("model")))

        async def motions(req):
            return await js_big(await run_in_threadpool(self.motions, req.query_params.get("model")))

        async def motion(req):
            return await js_big(await run_in_threadpool(self.motion, await req.json()))

        async def open_(req):
            body = await req.json()
            res = await run_in_threadpool(self.open, body.get("path", ""))
            return js(res, 400 if "error" in res else 200)

        async def examples(req):
            return js(dict(examples=await run_in_threadpool(self.examples), here=await run_in_threadpool(self.here),
                           folder=str(self.m._here())))

        async def selection(req):
            if req.method == "POST":
                body = await req.json()
                self.selection = dict(ids=[str(x) for x in body.get("ids", [])][:200], rev=self.get().rev,
                                      at=time.time(), **({"note": str(body["note"])[:500]} if body.get("note") else {}),
                                      **({"model": str(body["model"])} if body.get("model") else {}))
            return js(self.selection)

        async def edit(req):
            body = await req.json()
            try:
                return js(await run_in_threadpool(self.edit, body))
            except (KeyError, ValueError, IndexError, TypeError, FileNotFoundError) as e:
                # (what the person asked cannot be done: the page says why)
                msg = e.args[0] if isinstance(e, KeyError) and e.args else str(e)
                return js(dict(error=str(msg)), 400)

        async def events(req):
            async def gen():
                last = None
                while True:
                    if await req.is_disconnected():
                        break
                    s = self.get()
                    now = (id(s), s.rev, s.main)
                    if now != last:
                        last = now
                        yield f"data: {json.dumps(dict(rev=s.rev, model=s.main, session=id(s)))}\n\n"
                    else:
                        yield ": keep-alive\n\n"
                    await asyncio.sleep(0.5)
            return StreamingResponse(gen(), media_type="text/event-stream",
                                     headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

        routes = [Route("/", index), Route("/static/{path:path}", static),
                  Route("/api/session", guarded(session)), Route("/api/scene", guarded(scene)),
                  Route("/api/colours", guarded(colours)), Route("/api/mesh", guarded(mesh)),
                  Route("/api/texture", guarded(texture)), Route("/api/sticker-sheet", guarded(sticker_sheet)),
                  Route("/api/build", guarded(build)), Route("/api/motions", guarded(motions)),
                  Route("/api/motion", guarded(motion), methods=["POST"]),
                  Route("/api/open", guarded(open_), methods=["POST"]),
                  Route("/api/examples", guarded(examples)),
                  Route("/api/selection", guarded(selection), methods=["GET", "POST"]),
                  Route("/api/edit", guarded(edit), methods=["POST"]),
                  Route("/api/events", events)]
        from starlette.middleware import Middleware
        from starlette.middleware.gzip import GZipMiddleware
        if with_mcp:
            # brickcad's own tools on the same session, for an agent that builds while the person watches
            base = self.m.mcp.streamable_http_app(streamable_http_path="/mcp")
            base.router.routes[0:0] = routes
            base.add_middleware(GZipMiddleware, minimum_size=2048, compresslevel=GZ_LEVEL)
            return base
        return Starlette(routes=routes, middleware=[Middleware(GZipMiddleware, minimum_size=2048, compresslevel=GZ_LEVEL)])

    def start(self, background: bool = True, with_mcp: bool = False, open_browser: bool = False,
              announce=None) -> str:
        """Serve the page: on `port`, or the next free one when another studio has it (another agent's, working
        on another project - its url would show that one's model). Returns the url it really has.
        Under systemd socket activation (LISTEN_FDS) the listening socket systemd passed is served instead of
        binding one: the first connection starts the unit, so no studio process runs while it is unused."""
        import uvicorn
        got = inherited_socket()
        if got is None:
            sock, self.port = listen(self.host, self.port)
        else:
            sock, self.port = got
        url = f"http://{self.host}:{self.port}/"
        if announce:
            announce(url)
        cfg = uvicorn.Config(self.app(with_mcp=with_mcp), host=self.host, port=self.port, log_level="warning")
        self.server = uvicorn.Server(cfg)
        if open_browser:
            threading.Timer(1.0, lambda: webbrowser.open(url)).start()
        if background:
            self.thread = threading.Thread(target=self.server.run, kwargs=dict(sockets=[sock]), daemon=True)
            self.thread.start()
        else:
            self.server.run(sockets=[sock])
        return url


def inherited_socket():
    """(socket, port) from systemd socket activation (LISTEN_FDS, fd 3), or None. Only a listening TCP socket
    whose LISTEN_PID is this process is taken; anything else systemd may have passed is left alone."""
    import os
    import socket
    try:
        n = int(os.environ.get("LISTEN_FDS", "0") or 0)
    except ValueError:
        n = 0
    if n < 1:
        return None
    forced = str(os.environ.get("BRICKCAD_SOCKET_ACTIVATION", "")).lower() in ("1", "true", "yes")
    pid = os.environ.get("LISTEN_PID")
    if not forced and pid not in (None, "") and (not str(pid).isdigit() or int(pid) != os.getpid()):
        # (a wrapper such as xvfb-run sits between systemd and us: LISTEN_PID names the wrapper, so the unit
        # sets BRICKCAD_SOCKET_ACTIVATION=1; otherwise only a matching PID is trusted, as systemd specifies)
        return None
    try:
        sock = socket.socket(fileno=3)
    except OSError:
        return None
    try:
        if sock.family not in (socket.AF_INET, socket.AF_INET6) or \
                sock.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN) != 1:
            sock.close()
            return None
        return sock, int(sock.getsockname()[1])
    except OSError:
        return None


def listen(host: str, port: int, tries: int = 30):
    """A socket listening on `port` - or on the next free port after it (port 0: any free one). Bound here,
    before the server starts, so the url given out is the one served."""
    import socket
    last = None
    for p in ([0] if port == 0 else range(port, port + tries)):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, p))
            sock.listen(128)
        except OSError as e:
            sock.close()
            last = e
            continue
        return sock, sock.getsockname()[1]
    raise OSError(f"no free port from {port} to {port + tries - 1} ({last})")


_SKIP = {"node_modules", "__pycache__", "site-packages", "venv", "env"}


def models_in(root: Path, limit: int = 40, depth: int = 3, budget: int = 20000) -> list:
    """The .mpd / .ldr files in `root` and the folders under it (`depth` deep, hidden ones and environments
    left out; at most `budget` entries looked at), newest first: [{name (relative), path, mtime}]."""
    found, seen, todo = [], 0, [(Path(root), 0)]
    while todo and seen < budget:
        d, k = todo.pop(0)
        try:
            entries = list(os.scandir(d))
        except OSError:
            continue
        for e in entries:
            seen += 1
            if e.name.startswith("."):
                continue
            try:
                if e.is_dir(follow_symlinks=False):
                    if k + 1 < depth and e.name not in _SKIP:
                        todo.append((Path(e.path), k + 1))
                elif e.name.lower().endswith((".mpd", ".ldr")):
                    found.append((e.stat().st_mtime, Path(e.path)))
            except OSError:
                continue
    found.sort(key=lambda t: -t[0])
    return [dict(name=str(p.relative_to(root)), path=str(p), mtime=round(t)) for t, p in found[:limit]]


# gzip's quickest level: the page is served on this machine, where bytes cost little and time much - a scene of
# 375,000 parts (74 MB of JSON) took 1.7 s to squeeze at level 9 and takes 0.14 s at 1 (6.9 MB, not 5.0); round 36
GZ_LEVEL = 1


def _frozen(s):
    """The session as it stands, copied to be read at length (its parts library, analyser and the document
    already read are shared: they are not changed by an edit, only replaced)."""
    c = copy.copy(s)
    c.models = copy.deepcopy(s.models)
    c._undo, c._redo, c._hist = [], [], {}
    return c


def _jd(o):
    if hasattr(o, "tolist"):
        return o.tolist()
    return str(o)


def serve(model: str | None = None, port: int = 8766, open_browser: bool = True, with_mcp: bool = False):
    """brickcad studio [model]: open the model (or an empty one) and serve the page until stopped."""
    from .. import mcp_server as m
    if model:
        m.open_model(str(Path(model).expanduser()), check=False)
    st = Studio(port=port)

    def say(url):
        print(f"brickcad studio: {url}" + (f"   (MCP tools: {url}mcp)" if with_mcp else ""), flush=True)
    st.start(background=False, with_mcp=with_mcp, open_browser=open_browser, announce=say)
