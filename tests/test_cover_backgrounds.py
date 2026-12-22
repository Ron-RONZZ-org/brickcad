"""Cover backgrounds: procedural themes, bundled CC0 photo themes, model-colour auto theme and cover photos."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageOps

from brickcad import backgrounds as bg
from brickcad import photo as ph
from brickcad.cover import make_cover
from brickcad.session import Session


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


def _contrast_ok(res):
    for name, row in res["readability"].items():
        assert row["contrast"] >= row["target"] - 0.05, (name, row)


def test_procedural_themes_render_deterministically_and_legibly(sess, tmp_path):
    for theme in bg.THEMES:
        r1 = make_cover(sess, tmp_path / f"{theme}_1.png", dpi=36, background=theme)
        r2 = make_cover(sess, tmp_path / f"{theme}_2.png", dpi=36, background=theme)
        assert r1["background_source"] == "theme" and r1["background"] == theme
        assert r1["path"] != r2["path"]
        assert (tmp_path / f"{theme}_1.png").read_bytes() == (tmp_path / f"{theme}_2.png").read_bytes()
        assert r1["palette"]["dark"] == (theme not in ("meadow", "dawn", "halftone", "studio", "sky", "sand"))
        _contrast_ok(r1)


def test_default_background_is_unchanged_navy(sess, tmp_path):
    r = make_cover(sess, tmp_path / "default.png", dpi=48)
    assert r["background_source"] == "theme" and r["background"] == "navy"
    assert r["photo"] is None and r["photo_role"] is None and r["photo_filter"] is None
    assert r["palette"]["title"] == list(bg.YELLOW) and r["palette"]["dark"] is True
    assert _pixels(r["path"], bg.NAVY, 30) > 20000
    assert _pixels(r["path"], bg.YELLOW, 40) > 1000
    # an empty background argument falls back to navy
    e = make_cover(sess, tmp_path / "empty.png", dpi=48, background="")
    assert e["background"] == "navy"


def test_bundled_cc0_photos_and_credits(sess, tmp_path):
    names = bg.bundled_names()
    assert len(names) >= 6 and {"sky", "meadow", "sand", "workbench", "night", "studio"} <= set(names)
    credits = (bg.DATA_DIR / "CREDITS.md").read_text(encoding="utf-8")
    total = 0
    for name in names:
        path = bg.DATA_DIR / f"{name}.webp"
        total += path.stat().st_size
        with Image.open(path) as im:
            assert im.width <= 1600 and im.height <= 1600
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert f"photo:{name}" in credits and digest in credits
        assert "CC0" in credits.split(f"## photo:{name}")[1].split("\n## ")[0]
        r = make_cover(sess, tmp_path / f"photo_{name}.png", dpi=36, background=f"photo:{name}")
        assert r["background_source"] == "theme" and r["background"] == f"photo:{name}"
        _contrast_ok(r)
    assert total < 2_000_000


def test_unknown_background_and_photo_theme_errors(sess, tmp_path):
    with pytest.raises(ValueError, match="unknown background"):
        make_cover(sess, tmp_path / "bad.png", dpi=36, background="no-such-theme")
    with pytest.raises(ValueError, match="unknown background"):
        make_cover(sess, tmp_path / "bad2.png", dpi=36, background="no-such-theme2")
    with pytest.raises(ValueError, match="no bundled background photo"):
        make_cover(sess, tmp_path / "bad3.png", dpi=36, background="photo:nope")


def test_auto_background_from_model_colours(sess, tmp_path):
    r = make_cover(sess, tmp_path / "auto.png", dpi=36, background="auto")
    assert r["background"] == "auto" and r["auto_background"]["kind"] == "auto"
    assert r["auto_background"]["chromatic_colours"] == 2
    assert r["auto_background"]["top"] != r["auto_background"]["bottom"]
    _contrast_ok(r)
    r2 = make_cover(sess, tmp_path / "auto2.png", dpi=36, background="auto")
    assert (tmp_path / "auto.png").read_bytes() == (tmp_path / "auto2.png").read_bytes()


def test_auto_background_grey_model_falls_back_to_navy(lib, analyzer, tmp_path):
    s = Session.new("grey", lib=lib, analyzer=analyzer)
    s.add("3001", "White")
    s.add("3001", "Black", at=[0, -24, 0])
    r = make_cover(s, tmp_path / "grey.png", dpi=36, background="auto")
    assert r["auto_background"]["kind"] == "auto" and "note" in r["auto_background"]
    assert r["palette"]["dark"] is True
    _contrast_ok(r)


def _photo(tmp_path, name="pic.jpg", mode="split"):
    path = tmp_path / name
    if mode == "split":
        # bright upper part, dark lower part: the title band needs a veil with the dark palette
        im = Image.new("RGB", (300, 400), (8, 12, 30))
        ImageDraw.Draw(im).rectangle([0, 0, 300, 160], fill=(250, 250, 250))
    elif mode == "noisy":
        rng = np.random.default_rng(7)
        im = Image.fromarray(rng.integers(0, 255, (300, 400, 3), dtype=np.uint8))
    elif mode == "halves":
        im = Image.new("RGB", (200, 100), (230, 20, 20))
        ImageDraw.Draw(im).rectangle([100, 0, 200, 100], fill=(20, 20, 230))
    im.save(path, "JPEG", quality=85)
    return path


def test_photo_background_role_filters_and_scrim(sess, tmp_path):
    noisy = _photo(tmp_path, "noisy.jpg", "noisy")
    for flt in ("auto", "soft", "blur", "dim", "duotone", "none"):
        r = make_cover(sess, tmp_path / f"bg_{flt}.png", dpi=36, photo=str(noisy), photo_role="background",
                       photo_filter=flt)
        assert r["background_source"] == "photo" and r["photo_role"] == "background"
        assert r["photo"] == str(noisy.resolve())
        assert r["photo_filter"] == ("soft" if flt == "auto" else flt)
        _contrast_ok(r)
    # explicit bad filter lists the valid choices for the role
    with pytest.raises(ValueError, match="choose one of"):
        make_cover(sess, tmp_path / "badf.png", dpi=36, photo=str(noisy), photo_role="background",
                   photo_filter="vignette")
    with pytest.raises(ValueError, match="photo role|choose one of"):
        make_cover(sess, tmp_path / "badr.png", dpi=36, photo=str(noisy), photo_role="sideways")


def test_photo_background_auto_scrim_veils_bright_title_band(sess, tmp_path):
    split = _photo(tmp_path, "split.jpg", "split")
    r = make_cover(sess, tmp_path / "veiled.png", dpi=48, photo=str(split), photo_role="background")
    assert r["palette"]["dark"] is True
    assert r["readability"]["title"]["veil_alpha"] > 0
    assert r["readability"]["title"]["contrast"] >= 4.45


def test_photo_scene_role_filters_and_missing_photo(sess, tmp_path):
    noisy = _photo(tmp_path, "noisy2.jpg", "noisy")
    for flt in ("none", "vignette", "mild", "duotone"):
        r = make_cover(sess, tmp_path / f"scene_{flt}.png", dpi=36, photo=str(noisy), photo_role="scene",
                       photo_filter=flt)
        assert r["background_source"] == "theme" and r["background"] == "navy"
        assert r["photo_role"] == "scene" and r["photo_filter"] == flt
        _contrast_ok(r)
    # a scene photo leaves the navy backdrop, and the card differs from an unphotographed cover
    d = make_cover(sess, tmp_path / "render.png", dpi=36)
    assert (tmp_path / "scene_none.png").read_bytes() != (tmp_path / "render.png").read_bytes()
    assert d["background_source"] == "theme"
    with pytest.raises(FileNotFoundError, match="no photo file"):
        make_cover(sess, tmp_path / "missing.png", dpi=36, photo="does-not-exist.jpg")
    junk = tmp_path / "junk.jpg"
    junk.write_text("not an image", encoding="utf-8")
    with pytest.raises(ValueError, match="not a picture"):
        make_cover(sess, tmp_path / "junk_out.png", dpi=36, photo=str(junk))


def test_photo_crop_focus_and_exif_orientation(tmp_path):
    halves = _photo(tmp_path, "halves.jpg", "halves")
    left = ph.load_photo(halves, (40, 40), focus=(0.05, 0.5))
    right = ph.load_photo(halves, (40, 40), focus=(0.95, 0.5))
    a_l, a_r = np.asarray(left, float), np.asarray(right, float)
    assert a_l[..., 0].mean() > a_l[..., 2].mean() + 60      # left crop is red
    assert a_r[..., 2].mean() > a_r[..., 0].mean() + 60      # right crop is blue
    with pytest.raises(ValueError, match="between 0 and 1"):
        ph.load_photo(halves, (40, 40), focus=(1.5, 0.5))
    with pytest.raises(ValueError, match="focus"):
        ph.load_photo(halves, (40, 40), focus="middle")
    # EXIF orientation: load_photo matches Pillow's exif_transpose result
    exif_im = Image.new("RGB", (60, 20), (240, 20, 20))
    ImageDraw.Draw(exif_im).rectangle([30, 0, 60, 20], fill=(20, 20, 240))
    exif = Image.Exif()
    exif[0x0112] = 6                              # rotate 90 CW when displayed
    src = tmp_path / "exif.jpg"
    exif_im.save(src, "JPEG", exif=exif)
    expected = ImageOps.exif_transpose(Image.open(src)).convert("RGB").resize((20, 60), Image.LANCZOS)
    got = ph.load_photo(src, (20, 60))
    assert np.array_equal(np.asarray(got), np.asarray(expected))


def test_photo_filter_does_not_leak_temp_or_modify_source(tmp_path):
    noisy = _photo(tmp_path, "noisy3.jpg", "noisy")
    before = hashlib.sha256(noisy.read_bytes()).hexdigest()
    ph.prepare_photo(noisy, (60, 80), "background", "soft")
    assert hashlib.sha256(noisy.read_bytes()).hexdigest() == before
    assert ph.busyness(Image.new("RGB", (120, 80), (120, 130, 140))) < 0.1
    assert ph.busyness(Image.open(noisy)) > 0.42


def test_background_properties_roundtrip_and_overrides(sess, tmp_path):
    pic = _photo(tmp_path, "prop.jpg", "noisy")
    sess.save(tmp_path / "m.mpd")
    s2 = Session.open(tmp_path / "m.mpd", lib=sess.lib, analyzer=sess.an)
    r = s2.set_properties(photo="prop.jpg", background="auto", photo_role="scene", photo_filter="duotone")
    assert r["properties"] == dict(photo="prop.jpg", background="auto", photo_role="scene",
                                   photo_filter="duotone")
    assert r["changed"] == ["background", "photo", "photo_filter", "photo_role"]
    s2.save(tmp_path / "m2.mpd")
    txt = (tmp_path / "m2.mpd").read_text(encoding="utf-8")
    assert ("0 !BRICKCAD PHOTO prop.jpg" in txt and "0 !BRICKCAD BACKGROUND auto" in txt
            and "0 !BRICKCAD PHOTOROLE scene" in txt and "0 !BRICKCAD PHOTOFILTER duotone" in txt)
    s3 = Session.open(tmp_path / "m2.mpd", lib=sess.lib, analyzer=sess.an)
    assert s3.properties()["photo_role"] == "scene"
    # relative photo path resolves beside the model file; properties drive the cover
    c = make_cover(s3, tmp_path / "prop.png", dpi=36)
    assert c["photo"] == str(pic.resolve()) and c["photo_role"] == "scene"
    assert c["photo_filter"] == "duotone" and c["background"] == "auto"
    # argument overrides win; empty strings clear/disable
    o = make_cover(s3, tmp_path / "override.png", dpi=36, photo="", background="photo:sky",
                   photo_role="background", photo_filter="blur")
    assert o["photo"] is None and o["background"] == "photo:sky"
    assert o["photo_role"] is None and o["photo_filter"] is None
    # invalid values are refused on the property too
    with pytest.raises(ValueError, match="photo_role"):
        s3.set_properties(photo_role="middle")
    with pytest.raises(ValueError, match="photo_filter"):
        s3.set_properties(photo_filter="sharpen")


def test_background_mcp_and_cli(tmp_path, monkeypatch):
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    monkeypatch.setenv("BRICKCAD_CACHE", str(tmp_path / "cache"))
    from brickcad import mcp_server as m
    m.new_model("stall")
    m.add_part("3001", "Red")
    r = json.loads(m.set_design_properties(background="sunset", photo_role="background"))
    assert r["properties"] == dict(background="sunset", photo_role="background")
    cov = json.loads(m.make_cover(dpi=36))
    assert cov["background"] == "sunset" and cov["palette"]["dark"] is True
    auto = json.loads(m.make_cover(dpi=36, background="auto"))
    assert auto["auto_background"]["kind"] == "auto"
    ph_ = tmp_path / "p.jpg"
    Image.new("RGB", (80, 120), (120, 120, 120)).save(ph_, "JPEG")
    scene = json.loads(m.make_cover(dpi=36, photo=str(ph_), photo_role="scene", focus="auto"))
    assert scene["photo_role"] == "scene" and scene["photo_filter"] == "none"
    err = json.loads(m.make_cover(dpi=36, background="nope"))
    assert "unknown background" in err["error"]
    # CLI smoke: brickcad cover --background ... --photo ... --photo-role ... --focus ...
    from brickcad.cli import main
    mdl = tmp_path / "cli.ldr"
    mdl.write_text("0 FILE cli.ldr\n0 cli\n0 Name: cli.ldr\n0 Author: test\n0 !LDRAW_ORG Unofficial_Model\n"
                   "1 4 0 0 0 1 0 0 0 1 0 0 0 1 3001.dat\n0 NOFILE\n", encoding="utf-8")
    import os
    out_png = tmp_path / "cli.png"
    old_argv = os.sys.argv
    try:
        os.sys.argv = ["brickcad", "cover", str(mdl), "-o", str(out_png), "--dpi", "36",
                       "--background", "ocean", "--photo", str(ph_), "--photo-role", "background",
                       "--photo-filter", "dim", "--focus", "0.4", "0.6"]
        main()
    finally:
        os.sys.argv = old_argv
    assert out_png.exists()
    assert out_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
