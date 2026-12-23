"""brickcad command line: check, render, search, info, mechanism, drive, travel, teeth, assembly, review,
instructions, cover, box, package, view, studio, mcp, setup."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="brickcad")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="joints, collisions and pieces of a model")
    c.add_argument("model"); c.add_argument("--submodel", default=None); c.add_argument("--full", action="store_true")
    r = sub.add_parser("render", help="draw a model to PNG")
    r.add_argument("model"); r.add_argument("-o", "--out", default="render.png")
    r.add_argument("--lat", type=float, default=30); r.add_argument("--lon", type=float, default=45)
    r.add_argument("--size", default="1024x768"); r.add_argument("--step", type=int, default=None)
    s = sub.add_parser("search", help="find parts by title words"); s.add_argument("query", nargs="+")
    i = sub.add_parser("info", help="a part's title, size and connectors"); i.add_argument("part")
    sub.add_parser("mcp", help="run the MCP server (stdio)")
    st = sub.add_parser("setup", help="register the MCP server and skills with Claude Code or Codex")
    st.add_argument("--client", choices=("claude", "codex"), default="claude", help="defaults to Claude Code")
    st.add_argument("--target", default=".", help="project folder (defaults to the current folder)")
    st.add_argument("--apply", action="store_true", help="write the configuration and link the skills")
    ins = sub.add_parser("instructions", help="building instructions (HTML + PDF)")
    ins.add_argument("model"); ins.add_argument("-o", "--out", default="instructions")
    ins.add_argument("--split", type=int, default=0, help="at most this many parts per step")
    cv = sub.add_parser("cover", help="LEGO-style box cover (PNG) from the design properties")
    cv.add_argument("model"); cv.add_argument("-o", "--out", default="cover.png")
    cv.add_argument("--title", default=None); cv.add_argument("--logo", default=None)
    cv.add_argument("--age", dest="intended_age", default=None)
    cv.add_argument("--set-number", dest="set_number", default=None)
    cv.add_argument("--pieces", default=None, help="piece count (default: computed from the BOM)")
    cv.add_argument("--dpi", type=int, default=300); cv.add_argument("--page", default="a4")
    cv.add_argument("--no-pdf", dest="pdf", action="store_false", help="skip the vector cover.pdf")
    cv.add_argument("--background", default=None, help="theme name, photo:<name> (bundled CC0) or auto")
    cv.add_argument("--photo", default=None, help="photo file for the cover (background or scene role)")
    cv.add_argument("--photo-role", dest="photo_role", default=None, choices=["background", "scene"])
    cv.add_argument("--photo-filter", dest="photo_filter", default=None,
                    help="background: auto|soft|blur|dim|duotone|none; scene: none|vignette|mild|duotone")
    cv.add_argument("--focus", nargs="+", default=None, help="'auto' or two numbers x y in 0..1")
    cv.add_argument("--lat", type=float, default=30); cv.add_argument("--lon", type=float, default=45)
    bx = sub.add_parser("box", help="LEGO-style set box / gusseted paper bag print files")
    bx.add_argument("model"); bx.add_argument("-o", "--out", default=None)
    bx.add_argument("--format", choices=("box", "bag"), default="box")
    bx.add_argument("--size", default=None, help="WxHxD mm, small|medium|large|xl (default by pieces)")
    bx.add_argument("--title", default=None); bx.add_argument("--logo", default=None)
    bx.add_argument("--theme", default=None); bx.add_argument("--age", dest="intended_age", default=None)
    bx.add_argument("--set-number", dest="set_number", default=None)
    bx.add_argument("--pieces", default=None); bx.add_argument("--dpi", type=int, default=300)
    bx.add_argument("--background", default=None); bx.add_argument("--photo", default=None)
    bx.add_argument("--photo-role", dest="photo_role", default=None, choices=["background", "scene"])
    bx.add_argument("--photo-filter", dest="photo_filter", default=None)
    bx.add_argument("--focus", nargs="+", default=None)
    bx.add_argument("--tile", default=None, help="tiled print paper, e.g. a4")
    bx.add_argument("--pack-factor", dest="pack_factor", type=float, default=1.5)
    bx.add_argument("--lat", type=float, default=30); bx.add_argument("--lon", type=float, default=45)
    bx.add_argument("--no-preview", dest="preview", action="store_false")
    pk = sub.add_parser("package", help="package a model (model, instructions, cover, box, BOM, ZIP)")
    pk.add_argument("model"); pk.add_argument("-o", "--out", default=None)
    pk.add_argument("--name", default=None); pk.add_argument("--format", choices=("box", "bag"), default="box")
    pk.add_argument("--tile", default=None); pk.add_argument("--dpi", type=int, default=300)
    pk.add_argument("--size", default=None); pk.add_argument("--no-zip", dest="zip", action="store_false")
    pk.add_argument("--cover-only", dest="instructions_pdf", action="store_false")
    me = sub.add_parser("mechanism", help="what can move in a model: motions, gear meshes, loose shafts")
    me.add_argument("model"); me.add_argument("--ground", default=None)
    dr = sub.add_parser("drive", help="turn a part and follow the mechanism")
    dr.add_argument("model"); dr.add_argument("part"); dr.add_argument("by", type=float, nargs="?", default=360.0)
    dr.add_argument("--about", default=None); dr.add_argument("--slide", action="store_true")
    dr.add_argument("--hold", nargs="*", default=None); dr.add_argument("--picture", default=None)
    dr.add_argument("--through", action="store_true", help="do not stop at the first contact")
    rv = sub.add_parser("review", help="everything wrong or doubtful about a model, in one list")
    rv.add_argument("model")
    tr = sub.add_parser("travel", help="both ends of a mechanism's range, and what ends it each way")
    tr.add_argument("model"); tr.add_argument("part"); tr.add_argument("--about", default=None)
    tr.add_argument("--slide", action="store_true"); tr.add_argument("--picture", default=None)
    tr.add_argument("--watch", nargs=2, action="append", default=None, metavar=("A", "B"),
                    help="follow the free space between two parts (ids), or the distance between two connectors (p3:c2)")
    te = sub.add_parser("teeth", help="how meshing gears' teeth stand as drawn; --seat turns shafts until they mesh")
    te.add_argument("model"); te.add_argument("--seat", default=None, metavar="OUT", help="seat them and save to OUT")
    asm = sub.add_parser("assembly", help="can every part be put in - in the order built, or in any")
    asm.add_argument("model")
    for name, hlp in (("studio", "the model on a desk, photo-real: edit it by hand, replay its building, set its "
                                 "mechanisms going"), ("view", "the same as studio")):
        sd = sub.add_parser(name, help=hlp)
        sd.add_argument("model", nargs="?"); sd.add_argument("--port", type=int, default=8766)
        sd.add_argument("--no-browser", action="store_true", help="do not open a browser")
        sd.add_argument("--mcp", action="store_true",
                        help="also serve brickcad's MCP tools at /mcp on the same model (an agent builds, the page shows it)")
    a = ap.parse_args(argv)
    if a.cmd == "mcp":
        from .mcp_server import main as m
        return m()
    if a.cmd in ("studio", "view"):
        from .studio.server import serve
        return serve(a.model, a.port, open_browser=not a.no_browser, with_mcp=a.mcp)
    if a.cmd == "setup":
        return _setup(a.target, a.apply, a.client)
    from .session import Session, render
    if a.cmd == "instructions":
        from .session import instructions
        print(json.dumps(instructions(Session.open(a.model), a.out, max_parts_per_step=a.split)))
        return
    if a.cmd == "cover":
        from .cover import make_cover
        focus = a.focus
        if isinstance(focus, list):
            if len(focus) == 1 and focus[0].lower() == "auto":
                focus = "auto"
            elif len(focus) == 2:
                try:
                    focus = [float(focus[0]), float(focus[1])]
                except ValueError:
                    raise SystemExit(f"--focus takes 'auto' or two numbers in 0..1, not {a.focus!r}")
            else:
                raise SystemExit(f"--focus takes 'auto' or two numbers in 0..1, not {a.focus!r}")
        print(json.dumps(make_cover(Session.open(a.model), a.out, title=a.title, logo=a.logo,
                                    intended_age=a.intended_age, set_number=a.set_number,
                                    pieces=a.pieces, dpi=a.dpi, page=a.page, lat=a.lat, lon=a.lon,
                                    background=a.background, photo=a.photo, photo_role=a.photo_role,
                                    photo_filter=a.photo_filter, focus=focus, pdf=bool(a.pdf)),
                         default=str))
        return
    if a.cmd == "box":
        from .box import make_box
        focus = a.focus
        if isinstance(focus, list):
            if len(focus) == 1 and focus[0].lower() == "auto":
                focus = "auto"
            elif len(focus) == 2:
                focus = [float(focus[0]), float(focus[1])]
        out = a.out
        if out is None:
            out = "box_net.png" if a.format == "box" else "bag_net.png"
        print(json.dumps(make_box(Session.open(a.model), out, format=a.format, size=a.size,
                                  dpi=a.dpi, title=a.title, logo=a.logo, intended_age=a.intended_age,
                                  set_number=a.set_number, theme=a.theme, pieces=a.pieces,
                                  background=a.background, photo=a.photo, photo_role=a.photo_role,
                                  photo_filter=a.photo_filter, focus=focus, preview=bool(a.preview),
                                  tile=a.tile, pack_factor=a.pack_factor,
                                  lat=a.lat, lon=a.lon), default=str))
        return
    if a.cmd == "package":
        from .package import make_package
        sess = Session.open(a.model)
        print(json.dumps(make_package(sess, out_dir=a.out, name=a.name or Path(a.model).stem,
                                      zip=bool(a.zip), box_format=a.format, tile=a.tile,
                                      dpi=a.dpi, size=a.size,
                                      instructions_pdf=bool(a.instructions_pdf)), default=str))
        return
    if a.cmd == "mechanism":
        print(json.dumps(Session.open(a.model).mechanism(ground=a.ground), indent=1, default=str))
        return
    if a.cmd == "drive":
        print(json.dumps(Session.open(a.model).drive(a.part, a.by, about=a.about, slide=a.slide, hold=a.hold,
                                                     stop_at_contact=not a.through, picture=a.picture),
                         indent=1, default=str))
        return
    if a.cmd == "review":
        from . import mcp_server as m
        m.open_model(a.model)
        print(json.dumps(json.loads(m.review()), indent=1))
        return
    if a.cmd == "travel":
        print(json.dumps(Session.open(a.model).travel(a.part, about=a.about, slide=a.slide, picture=a.picture,
                                                      watch=a.watch), indent=1, default=str))
        return
    if a.cmd == "teeth":
        sess = Session.open(a.model)
        if a.seat:
            out = sess.mesh_teeth()
            sess.save(a.seat)
            out["saved"] = a.seat
        else:
            out = dict(meshes=sess.mechanism().get("gear_meshes", []), seating=sess.mesh_teeth(dry_run=True))
        print(json.dumps(out, indent=1, default=str))
        return
    if a.cmd == "assembly":
        print(json.dumps(Session.open(a.model).assembly_check(), indent=1, default=str))
        return
    if a.cmd == "check":
        sess = Session.open(a.model)
        rep = sess.check(a.submodel)
        if not a.full:
            rep["collisions"] = rep["collisions"][:20]
        print(json.dumps(rep, indent=1, default=str))
    elif a.cmd == "render":
        sess = Session.open(a.model)
        w, h = (int(x) for x in a.size.split("x"))
        print(render(sess, a.out, lat=a.lat, lon=a.lon, size=(w, h), step=a.step))
    elif a.cmd == "search":
        from .catalog import Catalog
        from .ldraw import Library
        for e in Catalog(Library()).search(" ".join(a.query)):
            print(f"{e['part']:12s} {e['title']}")
    elif a.cmd == "info":
        from .mcp_server import part_info
        print(part_info(a.part))


def _codex_config(path, launch, env):
    """Update only brickcad's launch settings, keeping comments, other servers and user options."""
    import tomlkit

    def table(parent, key):
        # An explicit TOML table stays attached even when other sections separate two MCP servers.
        inline = key == "env" or isinstance(parent, tomlkit.items.InlineTable)
        value = parent.setdefault(key, tomlkit.inline_table() if inline else tomlkit.table())
        if not isinstance(value, dict):
            raise SystemExit(f"Expected a table for {key} in {path}")
        return value

    try:
        cfg = tomlkit.parse(path.read_text(encoding="utf-8")) if path.exists() else tomlkit.document()
    except tomlkit.exceptions.ParseError as exc:
        raise SystemExit(f"Cannot parse {path} ({exc})") from exc
    preview = tomlkit.document()
    for doc in (cfg, preview):
        entry = table(table(doc, "mcp_servers"), "brickcad")
        if "url" in entry:
            raise SystemExit(f"An HTTP server named brickcad is already configured in {path}")
        entry.update(launch)
        table(entry, "env").update(env)
    return tomlkit.dumps(cfg), tomlkit.dumps(preview)


def _setup(target, apply, client="claude"):
    """Register the server in the project and link each skill unless its name is already taken."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    exe = Path(sys.executable).parent / "brickcad"
    t = Path(target).resolve()
    launch = {"command": str(exe), "args": ["mcp"]}
    env = {"BRICKCAD_OUT": str(t / "brickcad_out")}
    if client == "codex":
        mcp_path = t / ".codex" / "config.toml"
        skills_dir = t / ".agents" / "skills"
        content, preview = _codex_config(mcp_path, {**launch, "cwd": str(t)}, env)
    else:
        mcp_path = t / ".mcp.json"
        skills_dir = t / ".claude" / "skills"
        cfg = json.loads(mcp_path.read_text(encoding="utf-8")) if mcp_path.exists() else {}
        server = {**launch, "env": env}
        cfg.setdefault("mcpServers", {})["brickcad"] = server
        content = json.dumps(cfg, indent=1)
        preview = json.dumps({"mcpServers": {"brickcad": server}}, indent=1)
    skills = sorted(d for d in (root / "skills").iterdir() if (d / "SKILL.md").is_file())
    links = [(skills_dir / d.name, d) for d in skills]
    print(f"{'writing' if apply else 'would write'} {mcp_path}\n{preview}")
    for dst, src in links:
        print(f"keeping {dst}" if dst.exists() or dst.is_symlink() else f"link {dst} -> {src}")
    if not apply:
        print("Dry run. Add --apply to make these changes.")
        return
    mcp_path.parent.mkdir(parents=True, exist_ok=True)
    mcp_path.write_text(content, encoding="utf-8")
    skills_dir.mkdir(parents=True, exist_ok=True)
    for dst, src in links:
        if not (dst.exists() or dst.is_symlink()):
            dst.symlink_to(src, target_is_directory=True)
    print("done")


if __name__ == "__main__":
    sys.exit(main())
