"""Cover graphics and design-document properties (title, logo, intended age, set number)."""
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from brickcad.cover import make_cover
from brickcad.session import Session, instructions


@pytest.fixture()
def sess(lib, analyzer):
    s = Session.new("stall", lib=lib, analyzer=analyzer)
    s.add("3001", "Red")
    s.add("3001", "Blue", at=[0, -24, 0])
    return s


def _pixels(path, rgb, tol=30, box=None):
    im = Image.open(path).convert("RGB")
    if box is not None:
        im = im.crop(box)
    a = np.asarray(im, float)
    return int((np.abs(a - np.array(rgb, float)).max(axis=2) < tol).sum())


def test_design_properties_roundtrip_and_edit(sess, tmp_path):
    assert sess.properties() == {}
    r = sess.set_properties(title="  Christmas Market Stall ", logo="logo.png", intended_age="8+",
                            set_number="10300")
    assert r["properties"] == dict(title="Christmas Market Stall", logo="logo.png", intended_age="8+",
                                   set_number="10300")
    assert r["changed"] == ["intended_age", "logo", "set_number", "title"] and r["rev"] == sess.rev
    rev = r["rev"]
    # omitted fields stay as they are; one undo step takes the change back
    r2 = sess.set_properties(intended_age="9+")
    assert r2["properties"]["title"] == "Christmas Market Stall" and r2["changed"] == ["intended_age"]
    assert r2["rev"] == rev + 1
    assert sess.undo() and sess.properties()["intended_age"] == "8+"
    assert sess.describe()["design_properties"] == r["properties"]
    # saved in the file as 0 !BRICKCAD lines, in a stable order, and read back
    p = tmp_path / "m.mpd"
    sess.save(p)
    txt = p.read_text()
    tags = [ln for ln in txt.splitlines() if ln.startswith("0 !BRICKCAD ") and not ln.startswith(
        ("0 !BRICKCAD ID", "0 !BRICKCAD STUCK", "0 !BRICKCAD STICKER"))]
    assert tags == ["0 !BRICKCAD TITLE Christmas Market Stall", "0 !BRICKCAD LOGO logo.png",
                    "0 !BRICKCAD AGE 8+", "0 !BRICKCAD SETNUM 10300"]
    s2 = Session.open(p, lib=sess.lib, analyzer=sess.an)
    assert s2.properties() == r["properties"]
    # empty string clears; bad values are refused
    r3 = s2.set_properties(title="", logo="")
    assert r3["properties"] == dict(intended_age="8+", set_number="10300")
    with pytest.raises(TypeError):
        s2.set_properties(title=123)
    with pytest.raises(ValueError):
        s2.set_properties(title="two\nlines")


def test_design_properties_read_from_anywhere_in_the_file(lib, analyzer, tmp_path):
    p = tmp_path / "hand.mpd"
    p.write_text(
        "0 FILE hand.ldr\n0 hand\n0 Name: hand.ldr\n0 Author: test\n0 !LDRAW_ORG Unofficial_Model\n"
        "0 !BRICKCAD TITLE Hand Edited\n"
        "1 4 0 0 0 1 0 0 0 1 0 0 0 1 3001.dat\n"
        "0 !BRICKCAD AGE 6+\n"
        "0 STEP\n1 1 0 -24 0 1 0 0 0 1 0 0 0 1 3001.dat\n"
        "0 !BRICKCAD SETNUM 42\n0 NOFILE\n", encoding="utf-8")
    s = Session.open(p, lib=lib, analyzer=analyzer)
    assert s.properties() == dict(title="Hand Edited", intended_age="6+", set_number="42")
    out = tmp_path / "clean.mpd"
    s.save(out)
    txt = out.read_text()
    assert txt.count("0 !BRICKCAD TITLE Hand Edited") == 1 and txt.count("0 !BRICKCAD AGE 6+") == 1


def test_cover_default_properties_and_overrides(sess, tmp_path):
    # default: model name as the title, bundled wordmark, no badges
    d = make_cover(sess, tmp_path / "default.png", dpi=72)
    assert d["size"] == [595, 842] and d["dpi"] == 72 and d["title"] == "stall" and d["title_source"] == "model"
    assert d["logo_source"] == "brand" and "intended_age" not in d and "set_number" not in d
    assert _pixels(d["path"], (255, 198, 41), 40) > 2000      # brand yellow in the wordmark frame/title
    assert _pixels(d["path"], (29, 58, 112), 30) > 10000      # navy background
    # properties drive the graphic
    logo = tmp_path / "logo.png"
    im = Image.new("RGBA", (240, 100), (0, 0, 0, 0))
    dr = ImageDraw.Draw(im)
    dr.rectangle([10, 10, 230, 90], fill=(255, 0, 255, 255))
    im.save(logo)
    sess.set_properties(title="Christmas Market Stall", logo=str(logo), intended_age="8+", set_number="10300")
    c = make_cover(sess, tmp_path / "props.png", dpi=72)
    assert c["title"] == "Christmas Market Stall" and c["title_source"] == "property"
    assert c["logo_source"] == "property" and c["intended_age"] == "8+" and c["set_number"] == "10300"
    assert _pixels(c["path"], (255, 0, 255), 20, box=(0, 0, 595, 240)) > 500       # custom logo at the top
    assert _pixels(c["path"], (252, 248, 240), 10) > 20000                          # the cream hero card
    # overrides win; empty strings hide the badges and fall back to the model name
    h = make_cover(sess, tmp_path / "hidden.png", dpi=72, title="", intended_age="", set_number="",
                   logo="")
    assert h["title"] == "stall" and h["title_source"] == "model" and h["logo_source"] == "brand"
    assert "intended_age" not in h and "set_number" not in h
    o = make_cover(sess, tmp_path / "override.png", dpi=72, title="Custom name", intended_age="12+",
                   set_number="999")
    assert o["title"] == "Custom name" and o["intended_age"] == "12+" and o["set_number"] == "999"


def test_cover_is_a4_at_300_dpi_by_default(sess, tmp_path):
    r = make_cover(sess, tmp_path / "a4.png")
    assert r["size"] == [2480, 3508] and r["dpi"] == 300
    im = Image.open(r["path"])
    assert im.size == (2480, 3508) and round(im.info["dpi"][0]) == 300


def test_cover_logo_formats_relative_paths_and_errors(sess, tmp_path, monkeypatch):
    logo_png = tmp_path / "mark.png"
    Image.new("RGBA", (160, 80), (0, 200, 0, 255)).save(logo_png)
    logo_jpg = tmp_path / "mark.jpg"
    Image.new("RGB", (160, 80), (0, 200, 0)).save(logo_jpg, "JPEG")
    logo_webp = tmp_path / "mark.webp"
    Image.new("RGBA", (160, 80), (0, 0, 200, 255)).save(logo_webp, "WEBP")
    logo_svg = tmp_path / "mark.svg"
    logo_svg.write_text('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 160 80">'
                        '<rect width="160" height="80" fill="#00cc00"/></svg>', encoding="utf-8")
    for p in (logo_png, logo_jpg, logo_webp):
        r = make_cover(sess, tmp_path / f"out_{p.suffix[1:]}.png", dpi=48, logo=str(p))
        assert r["logo"] == str(p.resolve()) and Path(r["path"]).exists()
    # relative logo path resolves from the model's folder (the model file's directory)
    sess.save(tmp_path / "m.mpd")
    s2 = Session.open(tmp_path / "m.mpd", lib=sess.lib, analyzer=sess.an)
    s2.set_properties(logo="mark.png")
    r = make_cover(s2, tmp_path / "rel.png", dpi=48)
    assert r["logo"] == str(logo_png.resolve())
    # SVG logo needs rsvg-convert; it renders when the tool is there, with a clear error when it is not
    if shutil.which("rsvg-convert"):
        r = make_cover(sess, tmp_path / "svg.png", dpi=48, logo=str(logo_svg))
        assert r["logo"] == str(logo_svg.resolve())
        assert _pixels(r["path"], (0, 204, 0), 25, box=(0, 0, 397, 160)) > 100
    else:
        with pytest.raises(ValueError, match="rsvg-convert"):
            make_cover(sess, tmp_path / "svg.png", dpi=48, logo=str(logo_svg))
    with pytest.raises(FileNotFoundError, match="no logo file"):
        make_cover(sess, tmp_path / "missing.png", dpi=48, logo="does-not-exist.png")
    junk = tmp_path / "junk.png"
    junk.write_text("not an image", encoding="utf-8")
    with pytest.raises(ValueError, match="not a picture"):
        make_cover(sess, tmp_path / "junk_out.png", dpi=48, logo=str(junk))


def test_instructions_include_the_cover(sess, tmp_path):
    sess.set_properties(title="Christmas Market Stall", intended_age="8+", set_number="10300")
    res = instructions(sess, tmp_path / "book", size=(300, 225), pdf=True)
    assert Path(res["cover"]).exists() and Path(res["cover"]).name == "cover.png"
    assert "cover.png" in (tmp_path / "book" / "index.html").read_text()
    assert "Christmas Market Stall" in (tmp_path / "book" / "index.html").read_text()
    pdf = (tmp_path / "book" / "instructions.pdf").read_bytes()
    boxes = re.findall(rb"/MediaBox\s*\[([^\]]+)\]", pdf)
    assert len(boxes) >= 2
    first = [float(x) for x in boxes[0].split()]
    assert abs(first[2] - 595.2) < 1 and abs(first[3] - 841.92) < 1      # A4 portrait cover page
    dry = instructions(sess, tmp_path / "dry", size=(300, 225), pdf=False, check_only=True)
    assert "cover" not in dry and not (tmp_path / "dry" / "cover.png").exists()
    nocover = instructions(sess, tmp_path / "plain", size=(300, 225), pdf=False, cover=False)
    assert "cover" not in nocover and not (tmp_path / "plain" / "cover.png").exists()


def test_cover_mcp_tools(tmp_path, monkeypatch):
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    monkeypatch.setenv("BRICKCAD_CACHE", str(tmp_path / "cache"))
    from brickcad import mcp_server as m
    m.new_model("stall")
    m.add_part("3001", "Red")
    r = json.loads(m.set_design_properties(title="Stall", logo="", intended_age="8+", set_number="10300"))
    assert r["properties"] == dict(title="Stall", intended_age="8+", set_number="10300")
    assert json.loads(m.set_design_properties())["properties"]["title"] == "Stall"
    cov = json.loads(m.make_cover(dpi=48))
    assert Path(cov["path"]).exists() and cov["title"] == "Stall" and cov["set_number"] == "10300"
    assert cov["title_source"] == "property" and cov["logo_source"] == "brand"
    e = json.loads(m.make_cover(dpi=48, logo="missing-logo.png"))
    assert "no logo file" in e["error"]


def test_pieces_theme_box_size_and_custom_overlays_roundtrip(sess, tmp_path):
    r = sess.set_properties(pieces=1132, theme="CITY", box_size=(380, 260, 70),
                            custom_text=[dict(text="Special Edition for Lou", where="both", x=0.06, y=0.84),
                                         dict(text="Limited to 50", where="box", panel="side")],
                            custom_graphic=[dict(path="badge.png", where="box")])
    assert r["properties"]["pieces"] == "1132" and r["properties"]["theme"] == "CITY"
    assert r["properties"]["box_size"] == "380x260x70"
    assert [c["text"] for c in r["properties"]["custom_text"]] == ["Special Edition for Lou", "Limited to 50"]
    assert r["changed"] == ["box_size", "custom_graphic", "custom_text", "pieces", "theme"]
    p = tmp_path / "m2.mpd"
    sess.save(p)
    txt = p.read_text()
    assert "0 !BRICKCAD PIECES 1132" in txt and "0 !BRICKCAD THEME CITY" in txt
    assert "0 !BRICKCAD BOXSIZE 380x260x70" in txt
    assert txt.count("0 !BRICKCAD CUSTOM_TEXT ") == 2 and txt.count("0 !BRICKCAD CUSTOM_GRAPHIC ") == 1
    s2 = Session.open(p, lib=sess.lib, analyzer=sess.an)
    assert s2.properties() == r["properties"]
    # a list replaces the stored one; [] clears it
    r2 = s2.set_properties(custom_text=[dict(text="Another", where="cover")])
    assert [c["text"] for c in r2["properties"]["custom_text"]] == ["Another"]
    r3 = s2.set_properties(custom_text=[])
    assert "custom_text" not in r3["properties"] and "custom_graphic" in r3["properties"]
    with pytest.raises(ValueError, match="where"):
        s2.set_properties(custom_text=[dict(text="x", where="nowhere")])
    # the cover shows the computed piece count (stickers printed by brickcad are not pieces)
    s2.set_properties(pieces="")
    c = make_cover(s2, tmp_path / "withpieces.png", dpi=36)
    assert c["pieces"] == 2 and c["pieces_source"] == "computed"
    c2 = make_cover(s2, tmp_path / "overridden.png", dpi=36, pieces=42)
    assert c2["pieces"] == 42 and c2["pieces_source"] == "argument"
    assert Path(c2["pdf"]).exists()
