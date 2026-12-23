"""Set box/bag artwork, print-ready nets, tiled printing, piece counts and custom overlays."""
import json
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from brickcad import artkit
from brickcad import box as bx
from brickcad import cover as cv
from brickcad import dielines as dl
from brickcad import export as ex
from brickcad import layout2d as l2
from brickcad import package as pkg
from brickcad import packagingpreview as pv
from brickcad import properties as pr
from brickcad import stickers as stk


class StubSession:
    main = "demo.ldr"
    path = None
    source = None
    dirs = []

    def __init__(self, props=None, bom=None):
        self._props = dict(props or {})
        self._bom = list(bom or [dict(part="3001", color=1, colour="Red", count=100, title="Brick")])

    def properties(self, model=None):
        return dict(self._props)

    def _model_name(self, m):
        return self.main

    def bom(self, model=None):
        return list(self._bom)

    def _instances_of(self, m):
        return [], []

    def to_text(self):
        return "0 demo\n"

    def doc(self):
        class D:
            class scope:
                @staticmethod
                def flat(p):
                    return None
        return D()


def _hero():
    im = Image.new("RGBA", (200, 160), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rectangle([40, 50, 160, 140], fill=(200, 160, 80, 255))
    return im


def _pdf_text(path):
    exe = shutil.which("pdftotext")
    if exe:
        r = subprocess.run([exe, str(path), "-"], capture_output=True)
        if r.returncode == 0:
            return r.stdout.decode("utf-8", "replace")
    gs = shutil.which("gs")
    if gs:
        r = subprocess.run([gs, "-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=txtwrite", "-sOutputFile=-", str(path)],
                           capture_output=True)
        return r.stdout.decode("utf-8", "replace")
    return ""


def test_properties_custom_text_roundtrip_and_validation():
    lines = [
        "0 !BRICKCAD TITLE Stall",
        "0 !BRICKCAD PIECES 1132",
        "0 !BRICKCAD THEME CITY",
        "0 !BRICKCAD BOXSIZE 380 x 260 x 70",
        '0 !BRICKCAD CUSTOM_TEXT where=both text="Special Edition for Lou" x=0.06 y=0.84 align=left',
        '0 !BRICKCAD CUSTOM_TEXT where=box panel=side text="Limited 50" color=#ffffff size=0.05',
        "0 !BRICKCAD CUSTOM_GRAPHIC path=badge.png where=box x=0.9 y=0.1",
        "0 something else",
    ]
    props, keep = pr.parse_lines(lines)
    assert props["title"] == "Stall" and props["pieces"] == "1132" and props["theme"] == "CITY"
    assert props["box_size"] == "380x260x70"
    assert len(props["custom_text"]) == 2 and props["custom_text"][0]["text"] == "Special Edition for Lou"
    assert props["custom_text"][0]["where"] == "both" and props["custom_text"][0]["x"] == 0.06
    assert props["custom_graphic"][0]["path"] == "badge.png"
    assert keep == ["0 something else"]
    out = pr.to_lines(props)
    props2, keep2 = pr.parse_lines(out)
    assert props2 == props and keep2 == []
    assert "0 !BRICKCAD CUSTOM_TEXT" in "\n".join(out) and "0 !BRICKCAD BOXSIZE 380x260x70" in out
    # merging repeated lists from different places appends
    m = pr.merge_props({"custom_text": [dict(text="a", where="both", panel="front", align="left")]},
                       {"custom_text": [dict(text="b", where="box", panel="front", align="left")],
                        "title": "T"})
    assert [x["text"] for x in m["custom_text"]] == ["a", "b"] and m["title"] == "T"
    # validation
    with pytest.raises(ValueError, match="unknown field"):
        pr.clean_custom("custom_text", {"text": "x", "bogus": 1})
    with pytest.raises(ValueError, match="where"):
        pr.clean_custom("custom_text", {"text": "x", "where": "side"})
    with pytest.raises(ValueError, match="between 0 and 1"):
        pr.clean_custom("custom_text", {"text": "x", "x": 1.2})
    with pytest.raises(ValueError, match="required"):
        pr.clean_custom("custom_text", {"where": "box"})
    with pytest.raises(ValueError, match="color"):
        pr.clean_custom("custom_text", {"text": "x", "color": "notacolour"})
    with pytest.raises(ValueError, match="background"):
        pr.clean_custom("custom_text", {"text": "x", "background": "glitter"})
    with pytest.raises(ValueError, match="box_size"):
        pr.clean("not a size", "box_size")


def test_box_size_tiers_clamp_and_explicit_warning(monkeypatch):
    s = StubSession()
    monkeypatch.setattr(artkit, "model_bbox_mm", lambda sess, model=None: (0.0, 0.0, 0.0))
    r = bx.box_size_mm(s, pieces_n=1132)
    assert tuple(r["size_mm"]) == (380.0, 260.0, 70.0) and r["source"] == "pieces"
    assert r["model_bbox_mm"] == (0.0, 0.0, 0.0) and r["fits_model"]
    # bag defaults swap width/height
    rb = bx.box_size_mm(s, pieces_n=1132, swap_wh=True)
    assert tuple(rb["size_mm"]) == (260.0, 380.0, 70.0)
    assert tuple(bx.box_size_mm(s, pieces_n=100)["size_mm"]) == (140.0, 120.0, 40.0)
    assert bx.box_size_mm(s, pieces_n=6000)["size_mm"][0] > 580
    # explicit size is honoured, with a warning when the model is bigger
    monkeypatch.setattr(artkit, "model_bbox_mm", lambda sess, model=None: (500.0, 400.0, 200.0))
    rx = bx.box_size_mm(s, pieces_n=1132, size=(100, 100, 30))
    assert tuple(rx["size_mm"]) == (100.0, 100.0, 30.0) and not rx["fits_model"] and rx["warnings"]
    # automatic sizes clamp up by the model's bounding-box volume
    ra = bx.box_size_mm(s, pieces_n=100, size=None)
    w, h, d = ra["size_mm"]
    assert ra["clamped"] and "clamped_by_model" in ra["source"]
    assert w * h * d >= 1.5 * (500.0 * 400.0 * 200.0) - 1
    assert sorted(ra["size_mm"])[0] >= 200.0 * 1.05 - 5


def test_dielines_box_bag_svg_and_pdf(tmp_path):
    net = dl.box_net(380, 260, 70)
    ids = {f.id for f in net.faces}
    assert {"front", "back", "left_side", "right_side", "top_lid", "bottom_lid", "top_tuck",
            "bottom_tuck", "glue"} <= ids
    assert net.folds and net.cuts and net.adjacency
    svg = dl.dieline_svg(net, tmp_path / "box.svg")
    txt = Path(svg).read_text(encoding="utf-8")
    assert 'class="cut"' in txt and 'class="fold"' in txt and "front" in txt
    pdf = dl.dieline_pdf(net, tmp_path / "box.pdf")
    assert Path(pdf).read_bytes().startswith(b"%PDF")
    bag = dl.bag_net(260, 380, 70)
    bids = {f.id for f in bag.faces}
    assert {"front", "back", "gusset_left", "gusset_right", "glue"} <= bids
    assert any(f.id.endswith("_hem") for f in bag.faces) and any(f.id.endswith("_bottom") for f in bag.faces)
    assert Path(dl.dieline_svg(bag, tmp_path / "bag.svg")).exists()


def test_tiled_printing_keeps_faces_whole_and_adds_glue_folds(tmp_path):
    small = dl.box_net(140, 120, 40)
    plan = dl.plan_tiles(small, paper_mm=(210, 297), margin_mm=10, glue_mm=15)
    labels = [p["label"] for pg in plan["pages"] for p in pg]
    assert not any("[" in lab for lab in labels), labels       # every face whole: no face cut across pages
    assert len(labels) == len(small.faces)
    big = dl.box_net(380, 260, 70)
    plan2 = dl.plan_tiles(big, paper_mm=(210, 297), margin_mm=10, glue_mm=15)
    pieces = [p for pg in plan2["pages"] for p in pg]
    front_pieces = [p for p in pieces if p["face_id"] == "front"]
    assert len(front_pieces) > 1                              # too big for one page: split
    assert all(any(s in p["tabs"] for s in ("left", "right", "top", "bottom")) for p in front_pieces)
    touched = {p["face_id"] for p in pieces}
    assert touched == {f.id for f in big.faces}
    # each piece fits the printable area with its tabs
    for p in pieces:
        assert p["foot_w"] <= 190 + 1e-6 and p["foot_h"] <= 277 + 1e-6
    # render a tiled PDF and check the page count in its catalogue
    imgs = {k: Image.new("RGB", (120, 80), (240, 230, 200)) for k in ("front", "back", "side", "top")}
    pdf = dl.tiled_pdf(plan2, imgs, big, tmp_path / "tiles.pdf", title="Demo")
    data = Path(pdf).read_bytes()
    m = re.search(rb"/Count\s+(\d+)", data)
    assert m and int(m.group(1)) == len(plan2["pages"]) >= 2
    assert b"GLUE" in data or b"50 mm" in data or _pdf_text(pdf)
    assert "sheet 1/" in _pdf_text(pdf)


def test_make_box_and_bag_stub(tmp_path, monkeypatch):
    monkeypatch.setattr(bx, "_render_hero_alpha", lambda *a, **k: _hero())
    monkeypatch.setattr(artkit, "model_bbox_mm", lambda sess, model=None: (0.0, 0.0, 0.0))
    s = StubSession(props=dict(title="Dump Truck", theme="CITY", intended_age="8+", set_number="60494"),
                    bom=[dict(part="3001", color=1, colour="Red", count=1132, title="Brick"),
                         dict(part="sticker-x", color=1, colour="Red", count=2, title="Sticker",
                              print_yourself=True)])
    gfx = tmp_path / "badge.png"
    Image.new("RGBA", (80, 40), (255, 0, 0, 255)).save(gfx)
    r = bx.make_box(s, tmp_path / "m_box_net.png", dpi=36, tile="a4",
                    custom_text=[dict(text="Special Edition for Lou", where="box", x=0.06, y=0.15,
                                      background="plate")],
                    custom_graphic=[dict(path=str(gfx), where="box", panel="front", x=0.8, y=0.05)])
    assert r["pieces"] == 1132 and r["pieces_source"] == "computed"
    assert tuple(r["size_mm"]) == (380.0, 260.0, 70.0)
    for k in ("path", "art_pdf", "dieline_pdf", "dieline_svg", "preview", "tiles"):
        assert Path(r[k]).exists(), k
    assert r["tile_info"]["sheets"] >= 2
    art = Path(r["art_pdf"]).read_bytes()
    assert b"/DeviceCMYK" in art and b"/DeviceRGB" not in art
    net_pdf_text = _pdf_text(r["art_pdf"])
    if net_pdf_text:
        assert "1,132" in net_pdf_text and "Dump Truck" in net_pdf_text and "CITY" in net_pdf_text
        assert "Special Edition for Lou" in net_pdf_text
        assert "trademark of the LEGO Group" not in net_pdf_text
    # custom text is baked for the PNG too; the front panel is the default where=box target
    assert r["custom_graphic"]["front"]
    # bag: default dimensions are portrait (width/height swapped from the box tier)
    rb = bx.make_box(s, tmp_path / "m_bag_net.png", format="bag", dpi=36)
    assert tuple(rb["size_mm"]) == (260.0, 380.0, 70.0)
    assert Path(rb["dieline_svg"]).exists() and Path(rb["preview"]).exists()
    assert "bag mode has no top" not in " ".join(rb["warnings"])
    # explicit too-small box warns without changing the size
    monkeypatch.setattr(artkit, "model_bbox_mm", lambda sess, model=None: (500.0, 400.0, 200.0))
    rx = bx.make_box(s, tmp_path / "small_net.png", size="100x100x30", dpi=24, preview=False)
    assert tuple(rx["size_mm"]) == (100.0, 100.0, 30.0) and not rx["fits_model"] and rx["warnings"]
    # a missing custom graphic is a clear error
    with pytest.raises(FileNotFoundError, match="no graphic file"):
        bx.make_box(s, tmp_path / "bad_net.png", dpi=24, preview=False,
                    custom_graphic=[dict(path="missing-badge.png", where="box")])


def test_packaging_preview_modes_and_bag_warning(tmp_path):
    front = Image.new("RGB", (200, 300), (120, 40, 90))
    side = Image.new("RGB", (60, 300), (60, 30, 70))
    top = Image.new("RGB", (200, 60), (40, 40, 40))
    r = pv.make_packaging_preview(front, side, 260, 380, 70, tmp_path / "box.png",
                                  mode="box", top=top)
    assert r["mode"] == "box" and r["warnings"] == [] and Path(r["path"]).exists()
    with pytest.warns(UserWarning, match="bag mode has no top"):
        rb = pv.make_packaging_preview(front, side, 260, 380, 70, tmp_path / "bag_warn.png",
                                       mode="bag", top=top)
    assert rb["warnings"] == [pv.BAG_TOP_WARNING]
    rb2 = pv.make_packaging_preview(front, side, 260, 380, 70, tmp_path / "bag.png", mode="bag")
    assert rb2["mode"] == "bag" and rb2["warnings"] == [] and Path(rb2["path"]).exists()
    with pytest.raises(ValueError, match="box mode needs top"):
        pv.make_packaging_preview(front, side, 260, 380, 70, tmp_path / "bad_box.png", mode="box")
    with pytest.raises(ValueError, match="unknown packaging preview mode"):
        pv.make_packaging_preview(front, side, 260, 380, 70, tmp_path / "bad.png", mode="tube")
    # the bag is a different drawing from the box (open dark mouth, no lid)
    im_box = Image.open(tmp_path / "box.png").convert("RGB")
    im_bag = Image.open(tmp_path / "bag.png").convert("RGB")
    assert im_box.tobytes() != im_bag.tobytes()
    assert im_bag.size == (1200, 1100)
    handles = im_bag.crop((0, 60, 1200, 260)).tobytes()
    ink = sum(1 for i in range(0, len(handles), 3)
              if abs(handles[i] - 238) + abs(handles[i + 1] - 240) + abs(handles[i + 2] - 243) > 30)
    assert ink > 500                                   # handle loops rise above the bag
    mouth = im_bag.crop((300, 260, 900, 340)).tobytes()
    dark = sum(1 for i in range(0, len(mouth), 3) if max(mouth[i], mouth[i + 1], mouth[i + 2]) < 80)
    assert dark > 2000                                 # open mouth shows a dark interior


def test_bundled_font_aliases_and_pdf_embedding(tmp_path):
    for alias in ("artistic", "formal", "playful"):
        item = pr.clean_custom("custom_text", {"text": "Édition Lou", "font": alias})
        assert item["font"] == alias
    with pytest.raises(ValueError, match="font"):
        pr.clean_custom("custom_text", {"text": "x", "font": "glitter"})
    assert pr.clean_custom("custom_text", {"text": "x", "font": "/tmp/custom.ttf"})["font"] == "/tmp/custom.ttf"
    font, path, miss = stk.font_for("Édition Lou", "artistic", True, 40)
    assert Path(path).name == "GreatVibes-Regular.ttf" and not miss
    sc = l2.Scene(600, 200, dpi=72)
    sc.text(["Édition Lou"], (20, 20, 560, 120), kind="artistic", bold=True, align="center",
            colour=(30, 30, 30))
    pdf = tmp_path / "font.pdf"
    l2.write_pdf([sc], pdf, cmyk=False)
    data = Path(pdf).read_bytes()
    assert b"/FontFile2" in data and b"GreatVibes-Regular" in data


def test_make_cover_stub_pieces_custom_text_and_vector_pdf(tmp_path, monkeypatch):
    monkeypatch.setattr(cv, "_render_hero", lambda *a, **k: Image.new("RGB", (300, 220), (40, 120, 200)))
    s = StubSession(props=dict(title="Dump Truck", intended_age="8+", set_number="60494"),
                    bom=[dict(part="3001", color=1, colour="Red", count=1200, title="Brick")])
    ct = [dict(text="Special Edition for Lou", where="cover", x=0.06, y=0.90, align="left")]
    r = cv.make_cover(s, tmp_path / "cover.png", dpi=48, pdf=True, custom_text=ct)
    assert r["pieces"] == 1200 and r["pieces_source"] == "computed"
    assert Path(r["path"]).exists() and Path(r["pdf"]).exists()
    assert Path(r["pdf"]).read_bytes().startswith(b"%PDF")
    txt = _pdf_text(r["pdf"])
    if txt:
        assert "1,200 PIECES" in txt and "Special Edition for Lou" in txt
        assert "trademark of the LEGO Group" not in txt
    # pieces override and hide
    r2 = cv.make_cover(s, tmp_path / "c2.png", dpi=36, pieces=999, pdf=False)
    assert r2["pieces"] == 999 and r2["pieces_source"] == "argument"
    r3 = cv.make_cover(s, tmp_path / "c3.png", dpi=36, pieces="", pdf=False)
    assert "pieces" not in r3 and r3["pieces_source"] == "hidden"
    # overlay list replaces stored properties; "" hides
    s2 = StubSession(props=dict(title="T", custom_text=[dict(text="a", where="cover")]))
    r4 = cv.make_cover(s2, tmp_path / "c4.png", dpi=36, pdf=False)
    assert r4["custom_text"][0]["text"] == "a"
    r5 = cv.make_cover(s2, tmp_path / "c5.png", dpi=36, pdf=False, custom_text=[])
    assert "custom_text" not in r5


def test_make_package_manifest_and_zip(tmp_path, monkeypatch):
    monkeypatch.setattr(bx, "_render_hero_alpha", lambda *a, **k: _hero())
    monkeypatch.setattr(artkit, "model_bbox_mm", lambda sess, model=None: (0.0, 0.0, 0.0))

    def fake_instructions(session, out_dir, **kw):
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "cover.png").write_bytes(b"png")
        (out / "cover.pdf").write_bytes(b"%PDF-1.4\n")
        (out / "instructions.pdf").write_bytes(b"%PDF-1.4\n")
        (out / "instructions_print.pdf").write_bytes(b"%PDF-1.4\n")
        (out / "index.html").write_text("<html></html>", encoding="utf-8")
        return dict(cover=str(out / "cover.png"), cover_pdf=str(out / "cover.pdf"),
                    pdf=str(out / "instructions.pdf"), pdf_print=str(out / "instructions_print.pdf"))

    monkeypatch.setattr("brickcad.session.instructions", fake_instructions)
    monkeypatch.setattr("brickcad.session.render", lambda session, path, **kw: Path(path).write_bytes(b"png"))
    monkeypatch.setattr(ex, "bom_csv", lambda session, model=None: "part,colour\n")
    monkeypatch.setattr(ex, "bricklink_xml", lambda session, model=None: ("<INVENTORY/>\n", []))
    monkeypatch.setattr(stk, "sheet", lambda session, out, **kw: dict(stickers=0))
    s = StubSession(props=dict(title="Dump Truck", intended_age="8+", set_number="60494"))
    res = pkg.make_package(s, out_dir=str(tmp_path), name="demo_set", box_format="box", dpi=36,
                           tile="a4", custom_text=[dict(text="Special Edition for Lou", where="both")])
    folder = Path(res["folder"])
    assert folder == tmp_path / "demo_set" and folder.is_dir()
    for rel in ("demo_set.mpd", "demo_set.png", "demo_set_cover.png", "demo_set_cover.pdf",
                "demo_set_box_net.png", "demo_set_box_art_cmyk.pdf", "demo_set_box_dieline.pdf",
                "demo_set_box_dieline.svg", "demo_set_box_preview.png", "demo_set_box_tiles_a4.pdf",
                "demo_set_parts.csv", "demo_set_wanted-list.xml", "README.txt"):
        assert (folder / rel).exists(), rel
    readme = (folder / "README.txt").read_text(encoding="utf-8")
    assert "trademark" not in readme.lower() and "LEGO(R)" not in readme
    zp = Path(res["zip"])
    assert zp.exists()
    with zipfile.ZipFile(zp) as z:
        names = set(z.namelist())
        assert "demo_set.mpd" in names and "demo_set_box_art_cmyk.pdf" in names and "README.txt" in names
        assert any(n.startswith("instructions/") for n in names)
    manifest = json.loads(json.dumps(res, default=str))
    assert manifest["box_info"]["pieces"] == 100
    assert "demo_set_box_art_cmyk.pdf" in manifest["files"]["box"]["art_pdf"]
