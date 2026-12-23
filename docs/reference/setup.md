[← README](../../README.md)

# Setting it up, in full

Python 3.12 or later, git, curl and unzip. Tested on macOS (Apple silicon, Python 3.13) and on new Ubuntu 24.04
virtual machines, arm64 and x86_64, with uv's Python 3.13: the README's steps, then the whole test suite (2026-12-17:
722 passed on arm64, 721 on x86_64). The 15 or 16 tests that skip want something a new machine does not have: the OMR
corpus, LEGO's booklets, Node, a font with a star in it.

```
scripts/bootstrap.sh                 # the LDraw library, LDCad's shadow library, Rebrickable's tables -> data/ (~780 MB)
uv venv --python 3.13 .venv && uv pip install --python .venv/bin/python -e '.[dev]'
.venv/bin/python -m pytest tests
```

Without uv: `python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'` (Debian/Ubuntu: `apt install
python3-venv` first). On ARM Linux you also need a C++ compiler, because moderngl has no ready-made build for it:
`apt install g++` (Fedora: `dnf install gcc-c++`). On Linux the pictures - render_model, booklets, the studio's
thumbnails - are drawn off-screen with OpenGL through EGL, no display or GPU needed (Mesa's llvmpipe draws them): `apt install libegl1
libgl1 libgl1-mesa-dri` (Fedora: `dnf install mesa-libEGL mesa-libGL mesa-dri-drivers`). Stickers written in
Chinese, Japanese or Korean want a font that has them: `apt install fonts-noto-cjk` (without one the sticker tools
name the characters no font has, and draw them as boxes). Reading an official
instruction PDF (booklet tools) needs poppler's `pdftotext`; nothing else does. `BRICKCAD_LDRAW` /
`BRICKCAD_SHADOW` point at the libraries elsewhere than data/, `BRICKCAD_CACHE` moves the cache
(~/.cache/brickcad), `BRICKCAD_OUT` where pictures and booklets go (and, in `.brickcad-cache` there, what a
script's checks worked out, its calls' answers for when it is run again, and each submodel's step plan and
booklet check: `BRICKCAD_DISK_MEMO=0`, `BRICKCAD_REPLAY=0`, `BRICKCAD_MODEL_MEMO=0` turn each off). The tests that read the LDraw Official
Model Repository (`corpus/omr`, fetched by `scripts/fetch_omr.py`, not in the repository) skip without it.

CLI: `brickcad check|render|search|info|instructions|cover|box|package|studio|mcp|setup` (`view` is `studio`). `box` writes set box or gusseted paper-bag print files (CMYK art PDF, dieline PDF/SVG, preview, optional tiled A4 PDF); `package` writes a full package folder and ZIP (`--format box|bag --tile a4 --size WxHxD`). Custom SVG logos on covers need `rsvg-convert` (`apt install librsvg2-bin`); PNG, JPEG and WebP logos and photos use Pillow alone. Cover photo filters use scikit-image (installed with the package). Cover backgrounds: `--background <theme|photo:<name>|auto>`, `--photo <file> --photo-role background|scene --photo-filter <mode> --focus auto|X Y`; bundled CC0 photos are in `src/brickcad/data/backgrounds/` with credits beside them.

## Connect Codex or Claude Code

From the brickcad checkout, run the command for your client. Replace `/path/to/project` with the folder
where you want to build models. Omit `--apply` to preview the changes.

```sh
.venv/bin/brickcad setup --client codex --target /path/to/project --apply
.venv/bin/brickcad setup --target /path/to/project --apply  # Claude Code (default)
```

For Codex, setup registers the `brickcad` MCP server in the project's `.codex/config.toml` and links the
brickcad skill and the eight theme skills under `.agents/skills/`. Codex loads project configuration only
for trusted projects. Open the project in Codex and use `/mcp` to check that `brickcad` is connected.
Claude Code uses `.mcp.json` and `.claude/skills/`. Both commands leave existing skill links and folders
in place. The paths point to this checkout and its virtual environment, so keep them on this machine.

Several agents at once, each in a project of its own (`setup` in each): every agent has a brickcad server of its
own, started in its project's folder, and so its own model. A model saved by name (`save_model("car.mpd")`, or
Save on the page) goes into that folder; pictures and booklets into `<project>/brickcad_out`. Each agent's
studio gets a port of its own - 8766, or the next free one - and the page names the project's folder (in the
top bar and the tab), and lists the models in it under Open.

Studio: `brickcad studio model.mpd` opens the page in the browser (`--port`, `--no-browser`; `--mcp` also
serves the MCP tools at `http://127.0.0.1:8766/mcp`, for an agent that builds while the page shows it).
The page needs WebGL2 and opens in real time: path tracing waits for its button (Render still path traces
its one picture either way). Path tracing wants a real GPU (an Apple M4 Pro: about 6 samples a second on a
120-part model, a clean picture in half a minute; a 1,171-part model: 2 million triangles, 50 frames a
second orbiting, the path tracer's scene built in 2 s). The camera: a drag turns the view; a right-drag,
a middle-drag or a Shift-drag moves it (or choose Move: then a drag moves it); the wheel or a pinch zooms
toward the pointer; a double-click centres the view on a part; `+`/`−`, `⌥`+arrows (move), `⌥⇧`+arrows
(turn), `F` (fit the model, or what is selected); the `?` in the view bar lists them.
