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


def test_reference_warm_cast_and_floor_shadow(m, tmp_path):
    # warm paper backdrop, tan model, a floor shadow in the paper's own grey ray touching the border
    im = Image.new("RGB", (420, 520), (250, 242, 225))
    d = ImageDraw.Draw(im)
    d.rectangle([60, 80, 340, 400], fill=(200, 170, 110))
    d.rectangle([40, 400, 420, 520], fill=(200, 194, 180))      # 0.8 x the paper colour, to the bottom edge
    p = tmp_path / "warm.png"
    im.save(p)
    r = J(m.reference_add(str(p), name="warm", view="front"))
    assert r["illuminant_gain"] and all(0.85 <= g <= 1.25 for g in r["illuminant_gain"])
    assert r["shadow_fraction"] > 0.05
    assert r["height"] < 345                                    # the shadow band (40 px) is cut off
    cols = J(m.reference_colours("warm", k=2))
    assert cols["white_balance_applied"]
    main = cols["clusters"][0]
    assert main["rgb"][0] < 212 and main["rgb"][2] > 118        # white-balanced, not the raw warm cast
    assert main.get("candidates") and isinstance(main.get("ambiguous"), bool)


def test_reference_calibrate_two_axes_and_part_span(m, tmp_path):
    p = _photo(tmp_path / "ref.png")
    J(m.reference_add(str(p), name="toy", view="front"))
    cal = J(m.reference_calibrate("toy", points=[[0.15, 0.5], [0.85, 0.5]], stud_distance=14,
                                  points_vertical=[[0.5, 0.25], [0.5, 0.75]], stud_distance_vertical=10))
    assert cal["px_per_stud_y"] > cal["px_per_stud"] * 1.1
    assert cal["px_per_plate"] == pytest.approx(cal["px_per_stud_y"] * 8.0 / 20.0, abs=0.02)
    assert "scales differ" in cal.get("note", "")
    # the same width, read from the part's own size (3004 is 2 studs wide)
    cal2 = J(m.reference_calibrate("toy", points=[[0.15, 0.5], [0.85, 0.5]], part="3004"))
    assert cal2["px_per_stud"] == pytest.approx(cal["px_per_stud"] * 7.0, abs=0.3)
    # a span measured in plates converts to studs (1 plate = 0.4 stud), not read as studs
    cal3 = J(m.reference_calibrate("toy", points=[[0.15, 0.5], [0.85, 0.5]], stud_distance=35, unit="plate"))
    assert cal3["px_per_stud"] == pytest.approx(cal["px_per_stud"], rel=0.01)
    # re-adding the same photo keeps the calibration
    r2 = J(m.reference_add(str(p), name="toy", view="front"))
    assert r2["calibration_kept"] is True
    assert J(m.reproduce_status("toy"))["calibrated"] is True


def test_reproduce_reopens_on_failed_verify_snapshots_and_reports(m, tmp_path):
    from brickcad import reproduce, reference
    p = _photo(tmp_path / "ref.png")
    J(m.reference_add(str(p), name="toy", view="front"))
    J(m.reference_calibrate("toy", points=[[0.15, 0.5], [0.85, 0.5]], stud_distance=14))
    J(m.reference_inventory("toy", add=[{"part": "3004", "color": "Tan", "count": 1, "evidence": "body"}]))
    J(m.add_part("3004", "Tan"))
    st = J(m.reproduce_status("toy"))
    assert st["model"]["snapshot"] and Path(st["model"]["snapshot"]).is_file()
    root = Path(os.environ["BRICKCAD_REFERENCES"])
    stt = reference.load_state(root, "toy")
    stt["last_verify"] = {"passed": True, "view": "front", "silhouette_iou": 0.8, "min_iou": 0.55}
    reference.save_state(root, "toy", stt)
    assert J(m.reproduce_finish("toy"))["ok"]
    rep = J(m.reproduce_report("toy"))
    assert rep["ok"] and rep["finished"] and Path(rep["report"]).is_file()
    assert "## Inventory" in Path(rep["report"]).read_text()
    # a render that does not match the photo reopens the finished reproduction
    def render_small(s, path, **kw):
        im = Image.new("RGB", (400, 500), (250, 250, 250))
        d = ImageDraw.Draw(im)
        d.rectangle([20, 20, 100, 480], fill=(180, 150, 100))
        d.rectangle([300, 20, 380, 480], fill=(180, 150, 100))     # two columns: the box silhouette is half empty
        im.save(path)
    lv = reproduce.verify(root, "toy", m._sess(), view="front", render_fn=render_small, min_iou=0.9)
    assert lv["passed"] is False and lv.get("reopened")
    assert J(m.reproduce_status("toy"))["finished"] is False


def test_refused_placement_surfaces_in_status_and_next(m, tmp_path):
    p = _photo(tmp_path / "ref.png")
    J(m.reference_add(str(p), name="toy", view="front"))
    J(m.reference_inventory("toy", add=[{"part": "3004", "color": "Tan", "count": 1, "evidence": "body"}]))
    J(m.reproduce_start("toy"))
    J(m.place_on_grid("3069b", "Tan", cell=[0, 0], level=0))
    r = J(m.place_on_grid("3004", "Tan", cell=[0, 0], level=1))
    assert "refused" in r["error"]
    st = J(m.reproduce_status("toy"))
    assert st["last_refusal"] and st["last_refusal"]["error"].startswith("refused")
    nx = J(m.reproduce_next("toy"))
    assert any(n["tool"] == "fix the refused placement" for n in nx["next"])
