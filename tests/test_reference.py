"""Reference photos and guided reproduction: prepare/crop/calibrate/grid/colours, target inventory, compare,
stages/next steps, and the finish gate."""
import json
import os
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from brickcad import reference


def J(x):
    return json.loads(x)


@pytest.fixture
def m(tmp_path, monkeypatch):
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    monkeypatch.setenv("BRICKCAD_REFERENCES", str(tmp_path / "references"))
    monkeypatch.chdir(tmp_path)
    m.new_model("repro")
    return m


def _photo(path):
    im = Image.new("RGB", (400, 500), (250, 250, 250))
    d = ImageDraw.Draw(im)
    d.rectangle([60, 80, 340, 420], fill=(180, 150, 100))
    d.rectangle([120, 200, 180, 260], fill=(200, 30, 30))
    im.save(path)
    return path


def test_reference_add_calibrate_grid_crop_colours(m, tmp_path):
    p = _photo(tmp_path / "ref.png")
    r = J(m.reference_add(str(p), name="toy", view="front"))
    assert 250 <= r["width"] <= 300 and 320 <= r["height"] <= 380
    assert Path(r["clean"]).is_file() and Path(r["mask"]).is_file()
    assert r["foreground_fraction"] > 0.7
    cal = J(m.reference_calibrate("toy", points=[[0.15, 0.5], [0.85, 0.5]], stud_distance=14, unit="stud"))
    assert cal["px_per_stud"] == pytest.approx(0.70 * r["width"] / 14, abs=0.2)
    assert cal["px_per_plate"] == pytest.approx(cal["px_per_stud"] * 8.0 / 20.0, abs=0.02)
    assert cal["width_studs"] > 10 and cal["height_plates"] > 20
    g = J(m.reference_grid("toy"))
    assert Path(g["image"]).is_file() and g["stud_spacing_px"] > 1
    c = J(m.reference_crop("toy", box=[0.1, 0.1, 0.5, 0.5], zoom=1.0))
    assert Path(c["image"]).is_file() and "stud_box" in c
    cols = J(m.reference_colours("toy", k=2))["clusters"]
    assert cols and abs(sum(x["share"] for x in cols) - 1.0) < 0.02
    tan = max(cols, key=lambda x: x["share"])
    assert tan["rgb"] == [180, 150, 100] or sum(abs(a - b) for a, b in zip(tan["rgb"], [180, 150, 100])) < 12
    assert tan.get("ldraw_colour")


def test_reference_mask_keeps_large_openings_open(m, tmp_path):
    # a tan frame with a white opening enclosed by it: the opening is background, not model
    im = Image.new("RGB", (300, 400), (250, 250, 250))
    d = ImageDraw.Draw(im)
    d.rectangle([40, 40, 260, 360], fill=(180, 150, 100))
    d.rectangle([100, 120, 200, 280], fill=(250, 250, 250))
    p = tmp_path / "frame.png"
    im.save(p)
    r = J(m.reference_add(str(p), name="frame", view="front"))
    assert 0.6 < r["foreground_fraction"] < 0.85
    cols = J(m.reference_colours("frame", k=1))["clusters"]
    assert len(cols) <= 2
    tan = max(cols, key=lambda x: x["share"])
    assert sum(abs(a - b) for a, b in zip(tan["rgb"], [180, 150, 100])) < 12
    assert tan["ldraw_colour"]


def test_reference_rectify_makes_orthographic_image(m, tmp_path):
    p = _photo(tmp_path / "ref.png")
    r = J(m.reference_add(str(p), name="toy", view="front",
                          rectify=[[0.15, 0.16], [0.85, 0.16], [0.85, 0.84], [0.15, 0.84]]))
    assert r["rectified"] and Path(r["ortho"]).is_file() and Path(r["mask_ortho"]).is_file()
    assert r["width"] > 100 and r["height"] > 100


def test_compare_images_same_and_different(tmp_path):
    p = _photo(tmp_path / "ref.png")
    d = tmp_path / "ref"
    d.mkdir()
    meta = reference.prepare(p, d, "front")
    clean = d / meta["clean"]
    mask = d / meta["mask"]
    same = reference.compare(clean, mask, clean, tmp_path / "cmp_same.png")
    assert same["silhouette_iou"] > 0.99 and same["colour_mae"] < 1.0 and same["passed"]
    assert Path(same["image"]).is_file()
    im = Image.new("RGB", (400, 500), (250, 250, 250))
    d2 = ImageDraw.Draw(im)
    d2.rectangle([60, 80, 180, 420], fill=(180, 150, 100))
    d2.rectangle([220, 80, 340, 420], fill=(180, 150, 100))
    hp = tmp_path / "two_columns.png"
    im.save(hp)
    diff = reference.compare(clean, mask, hp, tmp_path / "cmp_diff.png", min_iou=0.95)
    assert 0.2 < diff["silhouette_iou"] < 0.9 and diff["passed"] is False


def test_reproduce_stages_next_and_finish_gate(m, tmp_path):
    p = _photo(tmp_path / "ref.png")
    J(m.reference_add(str(p), name="toy", view="front"))
    st = J(m.reproduce_start("toy"))
    assert [s["id"] for s in st["stages"]] == ["inventory", "measure", "build", "verify"]
    assert not st["stages"][0]["done"] and any(n["tool"] == "reference_inventory" for n in st["next"])
    J(m.reference_calibrate("toy", points=[[0.15, 0.5], [0.85, 0.5]], stud_distance=14))
    inv = J(m.reference_inventory("toy", add=[{"part": "3004", "color": "Tan", "count": 1, "evidence": "body"}]))
    assert inv["status"]["rows"][0]["missing"] == 1 and inv["inventory"][0]["color_code"] == 19
    nx = J(m.reproduce_next("toy"))
    assert any("3004" == str(n.get("args", {}).get("part")) for n in nx["next"])
    J(m.add_part("3004", "Tan"))
    st2 = J(m.reproduce_status("toy"))
    assert st2["stages"][0]["done"] and st2["stages"][1]["done"]
    assert st2["inventory"]["missing_total"] == 0 and st2["model"]["ok"]
    assert any(n["tool"] == "reference_verify" for n in st2["next"])
    fin = J(m.reproduce_finish("toy"))
    assert not fin["ok"] and any("comparison" in x for x in fin["issues"])
    root = Path(os.environ["BRICKCAD_REFERENCES"])
    st3 = reference.load_state(root, "toy")
    st3["last_verify"] = {"passed": True, "view": "front", "silhouette_iou": 0.8, "min_iou": 0.55}
    reference.save_state(root, "toy", st3)
    fin2 = J(m.reproduce_finish("toy"))
    assert fin2["ok"] and Path(fin2["report"]).is_file()
    assert J(m.reproduce_status("toy"))["finished"]
    nxf = J(m.reproduce_next("toy"))
    assert not any(n["tool"] == "reproduce_finish" for n in nxf["next"])
    J(m.reference_inventory("toy", add=[{"part": "3005", "color": "Tan", "count": 1}]))
    fin3 = J(m.reproduce_finish("toy"))
    assert not fin3["ok"] and any("missing" in x for x in fin3["issues"])
    fin4 = J(m.reproduce_finish("toy", accept_deviations="one brick short in the test"))
    assert fin4["ok"] and fin4["waivers"]
