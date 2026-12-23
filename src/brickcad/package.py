"""Package a model: model file, render, manual cover, instructions, box/bag artwork, parts lists, ZIP."""
from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path


def _repo_root():
    return Path(__file__).resolve().parents[2]


def make_package(session, out_dir=None, name=None, zip: bool = True, box_format: str = "box",
                 tile=None, tile_paper_mm=None, boxes=None, cover: bool = True,
                 instructions_pdf: bool = True, render: bool = True, stickers: bool = True,
                 dpi: int = 300, icc_profile=None, **box_opts) -> dict:
    """Write a complete package folder and ZIP for a model.

    Contents: `<name>.mpd`, `<name>.png` render, `<name>_cover.png` and `_cover.pdf` (manual cover),
    `instructions/` (HTML, PDF, step pages and print PDF), `<name>_box_*` or `<name>_bag_*` (net PNG,
    CMYK art PDF, dieline PDF/SVG, preview, optional tiled print PDF), parts CSV, BrickLink wanted list,
    stickers sheet/PDF and `README.txt`.  Returns a manifest dict.
    """
    from . import box as _box
    from . import export as _export
    from . import stickers as _stk
    from .cover import make_cover
    from .session import instructions, render as render_model

    src_name = Path(str(session.path)).stem if getattr(session, "path", None) else \
        Path(str(session.main)).stem
    nm = str(name or src_name).strip()
    if not nm:
        raise ValueError("package needs a name")
    if out_dir is not None:
        p = Path(out_dir)
        out = p if p.name == nm else p / nm
    else:
        out = Path.cwd() / "out" / nm
    out.mkdir(parents=True, exist_ok=True)
    files = {}

    # 1. the model file
    mpd = out / f"{nm}.mpd"
    mpd.write_text(session.to_text(), encoding="utf-8")
    files["model"] = str(mpd)

    # 2. a render
    if render:
        png = out / f"{nm}.png"
        render_model(session, png)
        files["render"] = str(png)

    # 3. instruction booklet (HTML + PDF), which also writes the manual cover (PNG + vector PDF)
    ins_dir = out / "instructions"
    cover_kw = {k: box_opts.get(k) for k in ("title", "logo", "intended_age", "set_number", "pieces",
                                            "background", "photo", "photo_role", "photo_filter",
                                            "focus", "custom_text", "custom_graphic")
                if box_opts.get(k) is not None}
    ins = instructions(session, ins_dir, cover=cover, pdf=instructions_pdf, cover_kwargs=cover_kw)
    files["instructions"] = str(ins_dir)
    if ins.get("cover"):
        files["cover"] = ins["cover"]
        cp = Path(ins["cover"])
        if cp.exists():
            alt = out / f"{nm}_cover.png"
            shutil.copy2(cp, alt)
            files["cover_copy"] = str(alt)
    cover_pdf = ins.get("cover_pdf") or (ins_dir / "cover.pdf")
    if Path(cover_pdf).exists():
        files["cover_pdf"] = str(cover_pdf)
        alt = out / f"{nm}_cover.pdf"
        shutil.copy2(cover_pdf, alt)
        files["cover_pdf_copy"] = str(alt)
    if ins.get("pdf_print"):
        files["instructions_print_pdf"] = ins["pdf_print"]
        src_print = Path(ins["pdf_print"])
        if src_print.exists():
            alt = out / f"{nm}_instructions_cmyk.pdf"
            shutil.copy2(src_print, alt)
            files["instructions_cmyk_copy"] = str(alt)
    if ins.get("pdf"):
        files["instructions_pdf"] = ins["pdf"]

    # 4. box / bag artwork, dieline, preview and optional tiles
    fmt = str(box_format or "box").lower()
    prefix = "box" if fmt == "box" else "bag"
    box_path = out / f"{nm}_{prefix}_net.png"
    bres = _box.make_box(session, box_path, model=box_opts.get("model"), format=fmt,
                         size=box_opts.get("size"), dpi=dpi, title=box_opts.get("title"),
                         logo=box_opts.get("logo"), intended_age=box_opts.get("intended_age"),
                         set_number=box_opts.get("set_number"), theme=box_opts.get("theme"),
                         pieces=box_opts.get("pieces"), background=box_opts.get("background"),
                         photo=box_opts.get("photo"), photo_role=box_opts.get("photo_role"),
                         photo_filter=box_opts.get("photo_filter"), focus=box_opts.get("focus"),
                         lat=box_opts.get("lat", 30.0), lon=box_opts.get("lon", 45.0),
                         custom_text=box_opts.get("custom_text"),
                         custom_graphic=box_opts.get("custom_graphic"),
                         preview=box_opts.get("preview", True), tile=tile or tile_paper_mm,
                         tile_margin_mm=box_opts.get("tile_margin_mm", 10.0),
                         tile_overlap_mm=box_opts.get("tile_overlap_mm", 15.0),
                         pack_factor=box_opts.get("pack_factor", 1.5), icc_profile=icc_profile)
    files["box"] = {k: bres[k] for k in ("path", "art_pdf", "dieline_pdf", "dieline_svg", "preview", "tiles")
                    if k in bres}
    files["box_info"] = {k: bres[k] for k in ("format", "size_mm", "size_source", "clamped_by_model",
                                              "pieces", "pieces_source", "warnings", "tile_info")
                         if k in bres}

    # 5. parts list, BrickLink wanted list, stickers
    parts_csv = out / f"{nm}_parts.csv"
    parts_csv.write_text(_export.bom_csv(session), encoding="utf-8")
    files["parts_csv"] = str(parts_csv)
    wanted = out / f"{nm}_wanted-list.xml"
    xml, missing = _export.bricklink_xml(session)
    wanted.write_text(xml, encoding="utf-8")
    files["wanted_list"] = str(wanted)
    files["wanted_list_unmapped"] = missing
    if stickers:
        try:
            sh = _stk.sheet(session, out / f"{nm}_stickers", dpi=dpi)
            if sh.get("pdf"):
                files["stickers_pdf"] = str(sh["pdf"])
            elif sh.get("stickers") == 0:
                pass
        except Exception as e:
            raise ValueError(f"sticker sheet failed: {e}") from e

    # 6. README (no LEGO trademark line, by design)
    readme = out / "README.txt"
    kind = "bag" if fmt == "bag" else "box"
    readme.write_text(
        f"{nm.replace('_', ' ')}\n{'=' * len(nm)}\n\n"
        "This folder holds everything needed to build the model:\n\n"
        f"  {nm}.mpd                          the model (LDraw; BrickLink Studio, LDCad, LeoCAD)\n"
        f"  {nm}.png                          a render of the finished build\n"
        f"  {nm}_cover.pdf / {nm}_cover.png   the manual cover (vector CMYK PDF / PNG)\n"
        "  instructions/index.html           the build booklet in a browser\n"
        "  instructions/instructions.pdf     the build booklet to print (cover first)\n"
        "  instructions/instructions_print.pdf  print-ready booklet (CMYK, vector cover)\n"
        f"  {nm}_{prefix}_art_cmyk.pdf        {kind} artwork, CMYK print PDF (300 DPI images + vector text)\n"
        f"  {nm}_{prefix}_dieline.pdf / .svg  cut & fold dieline (solid cut / dashed fold)\n"
        f"  {nm}_{prefix}_preview.png         a 3-D {kind} preview\n"
        f"  {nm}_{prefix}_net.png             flattened net preview\n"
        f"  {nm}_parts.csv                    the parts list (part, colour, count)\n"
        f"  {nm}_wanted-list.xml              the BrickLink wanted list (Want -> Upload)\n\n"
        "Build it in the order the booklet gives; the wanted list tells you which parts to buy.\n",
        encoding="utf-8")
    files["README"] = str(readme)

    # 7. the ZIP
    zip_path = None
    if zip:
        zip_path = out.parent / f"{nm}.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
            for path in sorted(out.rglob("*")):
                if path.is_file():
                    z.write(path, path.relative_to(out))
        files["zip"] = str(zip_path)
    return dict(folder=str(out), files=files, box=files["box"], box_info=files["box_info"],
                zip=str(zip_path) if zip_path else None)
