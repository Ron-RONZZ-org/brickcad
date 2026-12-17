"""Stickers: a picture printed on film and put on a face of a part - read from LDraw's TEXMAP, drawn by brickcad
from words, shapes or a picture file, carried in the model's file, riding with its part, printed on a sheet."""
import base64
import json
from pathlib import Path

import numpy as np
import pytest

from brickcad import stickers as stk
from brickcad.session import Session, instructions, render

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture()
def sess(lib, analyzer):
    return Session.new("t", lib=lib, analyzer=analyzer)


@pytest.fixture()
def mcp(tmp_path, monkeypatch):
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    monkeypatch.setenv("BRICKCAD_CACHE", str(tmp_path / "cache"))
    from brickcad import mcp_server as m
    return m


def _pixels(path, rgb, tol=60):
    from PIL import Image
    a = np.asarray(Image.open(path).convert("RGB"), float)
    return int((np.abs(a - np.array(rgb, float)).max(axis=2) < tol).sum())


def test_faces_a_sticker_can_go_on(sess):
    """The flat faces of a part, named as one looks at the model (front looks toward -z, top up), each with the
    largest rectangle on it that nothing of the part stands in front of: a brick's sides, a tile's top - not a
    tile's hollow underside, a stud's top, a strip beside the studs or a rim, and a part turned is read as it
    stands."""
    scope = sess.doc().scope
    f = {x["name"]: x for x in stk.faces_of(scope.flat("3009.dat"))}
    assert set(f) == {"front", "back", "left", "right"}
    x0, y0, x1, y1 = f["front"]["rect"]
    assert x1 - x0 > 110 and 20 < y1 - y0 <= 24 and np.allclose(f["front"]["n"], [0, 0, -1])
    tile = stk.faces_of(scope.flat("3069b.dat"))
    assert tile[0]["name"] == "top" and np.allclose(tile[0]["n"], [0, -1, 0])
    x0, y0, x1, y1 = tile[0]["rect"]
    assert x1 - x0 == pytest.approx(40, abs=1.5) and y1 - y0 == pytest.approx(20, abs=1.5)
    assert "bottom" not in {x["name"] for x in tile}
    slope = {x["name"]: x for x in stk.faces_of(scope.flat("3040.dat"))}
    n = slope["slope front"]["n"]
    assert n[1] < -0.5 and n[2] < -0.5
    # a 2 x 4 brick's top: studs stand on it - at most a strip between them, and said so
    top = [x for x in stk.faces_of(scope.flat("3001.dat")) if x["name"] == "top"]
    assert all(x.get("broken") for x in top)
    # turned a quarter about the vertical: its long sides look left and right, the front is an end
    R = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float)
    g = {x["name"]: x for x in stk.faces_of(scope.flat("3009.dat"), R)}
    x0, y0, x1, y1 = g["front"]["rect"]
    assert x1 - x0 == pytest.approx(20, abs=1.5) and np.allclose(g["front"]["n"], [0, 0, -1])
    assert g["left"]["rect"][2] - g["left"]["rect"][0] > 110


def test_a_sticker_is_drawn_put_on_and_kept_in_the_file(sess, tmp_path):
    """sticker on the largest free face (a brick's front), as large as it takes a little in from its edges,
    its picture carried in the model's own file - a part file with LDraw's TEXMAP and the PNG in a !DATA block
    - and which part it is stuck on as a line of brickcad's own; read back, the same picture byte for byte."""
    b = sess.add("3009", "Red")
    r = sess.stick(b, text="BAKERY", background="White", ink="Dark_Red")
    sid = r["sticker"]
    assert r["face"]["name"] == "front" and 110 < r["size"][0] < 120 and 18 < r["size"][1] < 24
    S = sess.find(sid).m
    assert np.allclose(-S[:3, 1], [0, 0, -1])                       # (its picture looks where the face looks)
    assert S[2, 3] == pytest.approx(-10, abs=0.01) and S[1, 3] == pytest.approx(12, abs=2)
    name = sess.find(sid).name
    assert name.startswith("sticker-bakery-") and sess.stuck() == {sid: b}
    p = tmp_path / "shop.mpd"
    sess.save(p)
    txt = p.read_text()
    png = name.removesuffix(".dat") + ".png"
    assert f"0 !BRICKCAD STUCK {sid} {b}" in txt and "0 !TEXMAP START PLANAR" in txt and f"0 !DATA {png}" in txt
    assert "0 !BRICKCAD STICKER " in txt and '"text":"BAKERY"' in txt
    s2 = Session.open(p, lib=sess.lib, analyzer=sess.an)
    assert s2.stuck() == {sid: b}
    assert s2.doc().scope.texture(png) == sess.doc().scope.texture(png)
    fl = s2.doc().scope.flat(name)
    assert len(fl.tex_tris) == 2 and fl.tex_uv.min() >= -1e-6 and fl.tex_uv.max() <= 1 + 1e-6
    info = s2.sticker_info(sid)
    assert info["on"] == b and info["face_name"] == "front" and info["design"]["text"] == "BAKERY"
    assert info["at"] == [0.0, 0.0] and info["turn"] == 0
    assert [x["text"] for x in s2.sticker_list()] == ["BAKERY"]
    # the words of drawn texts are listed too (a station's name and a timetable drawn as texts in boxes)
    b2 = sess.add("3009", "White", at=[0, 0, 100])
    sess.stick(b2, draw=[{"text": "QINGSHI", "box": [2, 2, 60, 8]}, {"text": "08:15", "box": [2, 11, 30, 6]}])
    assert [x.get("words") for x in sess.sticker_list()] == ["BAKERY", "QINGSHI 08:15"]


def test_a_sticker_rides_with_its_part_and_comes_off_with_it(sess, tmp_path):
    """Moved, turned or undone, the part takes its sticker along; removed, the sticker goes with it - and the
    picture with it out of the file. A part standing on a sticker hides it: check() says so."""
    b = sess.add("3009", "Red")
    sid = sess.stick(b, text="TEL 555", background="Yellow")["sticker"]
    rel = np.linalg.solve(sess.find(b).m, sess.find(sid).m)
    sess.move(b, by=[0, 0, -40])
    sess.move(b, rot=[[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    assert np.allclose(np.linalg.solve(sess.find(b).m, sess.find(sid).m), rel, atol=1e-6)
    sess.undo()
    sess.undo()
    assert np.allclose(np.linalg.solve(sess.find(b).m, sess.find(sid).m), rel, atol=1e-6)
    c = sess.add("3009", "Blue", at=[0, 0, -20])                    # (right in front of it)
    assert sess.check()["stickers"]["covered"] == [dict(sticker=sid, on=b, covered_by=[c])]
    sess.remove(c)
    assert "stickers" not in sess.check()
    sess.remove(b)
    assert sess.removed_with == [sid] and not sess.model().refs
    assert "sticker-" not in sess.to_text() and "!DATA" not in sess.to_text()
    sess.undo()
    assert sess.stuck() == {sid: b}


def test_carriers_of_stickers_in_a_file_from_elsewhere(sess, tmp_path):
    """A file that does not say what its stickers are stuck on (an official model's) has them found where they
    lie, when first asked - not when it is opened - and not written into the file when it is saved."""
    b = sess.add("3009", "Red")
    t = sess.add("3069b", "White", at=[100, 16, 0])
    s1 = sess.stick(b, text="A")["sticker"]
    s2 = sess.stick(t, face="top", text="12", background="Black", ink="White")["sticker"]
    p = tmp_path / "plain.mpd"
    sess.save(p)
    p.write_text("\n".join(x for x in p.read_text().splitlines() if not x.startswith("0 !BRICKCAD STUCK")) + "\n")
    s = Session.open(p, lib=sess.lib, analyzer=sess.an)
    assert all(getattr(m_, "carriers_todo", False) for m_ in s.models.values())
    assert s.stuck() == {s1: b, s2: t}
    assert "!BRICKCAD STUCK" not in s.to_text()
    s.move(t, by=[20, 0, 0])
    assert s.find(s2).m[0, 3] == pytest.approx(sess.find(s2).m[0, 3] + 20, abs=1e-6)


def test_a_sticker_put_somewhere_by_itself_is_on_what_is_behind_it(sess, tmp_path):
    """A sticker copied without its part, or moved by hand onto another part, is stuck to the part right behind
    it there - it goes with that part, and the file says so; one moved into the air is stuck to nothing, and
    check() says so."""
    a = sess.add("3009", "Red")
    s1 = sess.stick(a, text="7", size=[16, 16], at=[-40, 0])["sticker"]
    d = sess.duplicate([s1], by=[30, 0, 0], times=2)["made"]
    b = sess.add("3009", "Blue", at=[0, 0, 60])
    s2 = sess.stick(b, text="X", size=[16, 16])["sticker"]
    sess.move(s2, by=[0, 0, -60])                                   # by hand, onto the red brick
    assert sess.stuck() == {s1: a, d[0]: a, d[1]: a, s2: a}
    sess.move(a, by=[0, -24, 0])
    assert [round(float(sess.find(i).m[1, 3]), 3) for i in (s1, *d, s2)] == [-12.0] * 4
    assert "stickers" not in sess.check()
    sess.move(s2, by=[0, -100, 0])                                  # into the air
    assert s2 not in sess.stuck() and sess.check()["stickers"]["on_nothing"] == [s2]
    sess.move(a, by=[0, 24, 0])                                     # (it stays where it was put)
    assert round(float(sess.find(s2).m[1, 3]), 3) == -112.0
    p = tmp_path / "moved.mpd"
    sess.save(p)
    o = Session.open(p, lib=sess.lib, analyzer=sess.an)
    assert o.stuck() == {s1: a, d[0]: a, d[1]: a}
    # taken into a submodel without its part: nothing of it is left behind to trip over
    s3 = sess.stick(b, text="SHOP")["sticker"]
    sess.make_submodel([s3], "label")
    assert s3 not in sess.stuck()
    assert sess.duplicate([b], by=[0, 0, 80])["made"] and sess.mirror([b], axis="x", at=200)["made"]
    assert sess.make_submodel([b], "wall")["parts"] == 1


def test_stickers_of_ldraw_drawn_off_their_origin(sess, tmp_path):
    """LDraw draws some stickers away from their origin: one is found on the part behind its picture, not on the
    one behind its origin, and mirrored it lies over the mirror image of where it was."""
    a = sess.add("87079", "White")
    sess.add("87079", "Blue", at=[0, 0, 40])
    sid = sess.stick(a, face="top", part="6177949d")["sticker"]
    p = tmp_path / "off.mpd"
    sess.save(p)
    p.write_text("\n".join(x for x in p.read_text().splitlines() if not x.startswith("0 !BRICKCAD STUCK")) + "\n")
    assert Session.open(p, lib=sess.lib, analyzer=sess.an).stuck() == {sid: a}

    def middle(i):
        r = sess.find(i)
        lo, hi = sess.doc().scope.flat(r.name).bbox()
        return r.m[:3, :3] @ ((lo + hi) / 2) + r.m[:3, 3]
    t = sess.add("87079", "White", at=[60, 0, -200])
    s2 = sess.stick(t, face="top", part="6153754b")["sticker"]
    c0 = middle(s2)
    made = sess.mirror([t], axis="x", at=0.0)["made"]
    s2m = next(i for i in made if sess.find(i).name != "87079.dat")
    assert np.allclose(middle(s2m), c0 * [-1, 1, 1], atol=0.01)
    assert sess.stuck()[s2m] in made


def test_stickers_with_the_other_edits(sess, mcp, tmp_path):
    """A part and its sticker taken out together: both gone, neither "not found". Recoloured together in the
    studio: both take the colour. A film of a colour of one's own is written as LDraw writes such colours
    (0x2RRGGBB). A sticker that only a part file the model carries places is kept in the file."""
    from brickcad.studio import edits
    mcp.new_model("shop")
    b = json.loads(mcp.add_part("3009", "Red"))["id"]
    sid = json.loads(mcp.sticker(b, text="BAKERY", picture=False))["sticker"]
    r = json.loads(mcp.remove_part([b, sid]))
    assert r["removed"] == [b, sid] and "not_found" not in r
    a = sess.add("3009", "Red")
    s1 = sess.stick(a, text="SHOP", background="#FF8800")["sticker"]
    edits._recolor(None, sess, dict(ids=[a, s1], color=1), None)
    assert sess.find(a).color == 1 and sess.find(s1).color == 1
    s2 = sess.stick(a, face="back", text="B", background="#FF8800")["sticker"]
    assert sess.find(s2).color == 0x2FF8800 and " 0x2FF8800 " in sess.to_text()
    p = tmp_path / "own.mpd"
    sess.save(p)
    assert Session.open(p, lib=sess.lib, analyzer=sess.an).find(s2).color == 0x2FF8800
    st = stk.make(sess.lib, 36, 16, words="hello", text="HELLO")
    lines = ["0 FILE main.ldr", "0 main", "0 Name: main.ldr", "1 16 0 0 0 1 0 0 0 1 0 0 0 1 tile-with-sticker.dat",
             "0 NOFILE", "0 FILE tile-with-sticker.dat", "0 Tile with sticker", "0 Name: tile-with-sticker.dat",
             "0 !LDRAW_ORG Unofficial_Part", "1 15 0 0 0 1 0 0 0 1 0 0 0 1 3069b.dat",
             "1 16 0 0 0 1 0 0 0 1 0 0 0 1 " + st["name"], "0 NOFILE", "0 FILE " + st["name"]] + st["lines"] + \
        ["0 NOFILE", "0 !DATA " + st["png"]] + st["data"] + ["0 NOFILE"]
    o = Session.from_text("\n".join(lines) + "\n", "main.mpd", lib=sess.lib, analyzer=sess.an)
    out = o.to_text()
    assert ("0 FILE " + st["name"]) in out and ("0 !DATA " + st["png"]) in out


def test_faces_by_direction_steps_with_their_part_and_signs_in_text(sess):
    """A face is named by the way it looks too ("-x", as placement replies name directions); plan_steps puts a
    sticker in its part's step, right after it (put later, the floor above hid a sign in the booklet); a star
    in the words takes a font that has it."""
    a = sess.add("3009", "Red")
    faces = sess.sticker_faces(a)["faces"]
    assert {f["name"]: f["facing"] for f in faces} == {"front": "-z", "back": "+z", "right": "+x", "left": "-x"}
    assert sess.stick(a, face="-x", text="X", dry_run=True)["face"]["name"] == "left"
    with pytest.raises(KeyError, match="looks toward"):
        sess.stick(a, face="+y", text="X", dry_run=True)
    sess.add("3009", "Blue", at=[0, -24, 0])
    sid = sess.stick(a, text="SIGN")["sticker"]
    sess.set_step([sid], 5)
    out = sess.plan_steps()
    assert out["stickers_with_their_parts"] == 1
    refs = sess.model().refs
    assert sess.find(sid).step == sess.find(a).step and [r.id for r in refs].index(sid) == [r.id for r in refs].index(a) + 1
    sess.undo()
    assert sess.find(sid).step == 5
    f, path, miss = stk.font_for("★ STAR ★", "sans", True, 40)
    if stk.font_for("★", "sans", True, 40)[2]:
        pytest.skip("no font on this machine has a star")
    assert miss == []


def test_the_sticker_is_drawn_in_pictures_and_on_clear_film(sess, tmp_path):
    """The picture is drawn where the sticker is (a blue half and a red half on a white tile); on clear film
    (Trans_Clear) nothing is printed where the picture is clear: the tile shows through."""
    t = sess.add("3069b", "White")
    sess.stick(t, face="top", background="Red", draw=[{"rect": [0, 0, 19, 18], "fill": "Blue"}])
    out = render(sess, tmp_path / "top.png", lat=80, lon=0, size=(400, 300))
    assert _pixels(out, (180, 0, 0), 70) > 1500 and _pixels(out, (0, 85, 191), 70) > 1500
    s = Session.new("t2", lib=sess.lib, analyzer=sess.an)
    u = s.add("3069b", "White")
    r = s.stick(u, face="top", text="12", background="Trans_Clear", ink="Black")
    assert s.find(r["sticker"]).color == s.lib.colours.find("Trans_Clear")
    out = render(s, tmp_path / "clear.png", lat=80, lon=0, size=(400, 300))
    assert _pixels(out, (235, 235, 235), 25) > 3000           # (white tile under clear film; black digits)


def test_stickers_of_official_sets_and_the_list_of_parts(sess):
    """LDraw's stickers of official sets are found by words and size and put on as they are; brickcad's own are
    listed to be printed - the parts list says so, BrickLink's list leaves them out."""
    from brickcad.export import bricklink_xml
    rows = stk.search_library(sess.lib, "", size=[40, 20], limit=5)
    assert rows and all(len(r["size"]) == 2 for r in rows)
    w, h = rows[0]["size"]
    assert abs(w - 40) + abs(h - 20) < 15
    t = sess.add("3069b", "White")
    r = sess.stick(t, face="top", part=rows[0]["part"])
    assert sess.find(r["sticker"]).name == rows[0]["part"] + ".dat"
    b = sess.add("3009", "Red", at=[0, 0, 60])
    sess.stick(b, text="BAKERY")
    bom = {x["part"]: x for x in sess.bom()}
    mine = [x for x in bom.values() if x["part"].startswith("sticker-")]
    assert len(mine) == 1 and mine[0]["print_yourself"]
    assert not bom[rows[0]["part"]].get("print_yourself")
    xml, _ = bricklink_xml(sess)
    assert "sticker-" not in xml and rows[0]["part"] in xml


def test_the_sheet_to_print_is_at_true_size(sess, tmp_path):
    """Every sticker on A4 at its true size (1 LDU = 0.4 mm): numbered by the step its part comes in, as many
    copies as the model has, a 50 mm bar to check the print by; PNG pages and a PDF."""
    from PIL import Image
    a = sess.add("3009", "Red", step=1)
    b = sess.add("3009", "Red", at=[0, -24, 0], step=2)
    sa = sess.stick(a, text="ONE", background="Bright_Green", size=[77, 21])["sticker"]
    sess.stick(b, text="TWO", background="Yellow", size=[40, 20])
    sess.duplicate([a], by=[0, 0, 80])
    kinds = stk.numbered(sess)
    assert [k["text"] for k in kinds] == ["ONE", "TWO"] and [k["count"] for k in kinds] == [2, 1]
    assert kinds[0]["size_mm"] == [30.8, 8.4] and sa in kinds[0]["ids"]
    res = stk.sheet(sess, tmp_path / "st", dpi=100)
    assert res["copies"] == 3 and Path(res["pdf"]).stat().st_size > 1000
    im = np.asarray(Image.open(res["pages"][0]).convert("RGB"), float)
    assert im.shape[:2] == (1169, 827)
    green = np.abs(im - np.array(sess.lib.colours.get(sess.lib.colours.find("Bright_Green")).rgb, float)).max(axis=2) < 30
    cols = np.where(green.any(axis=0))[0]
    runs = np.split(cols, np.where(np.diff(cols) > 1)[0] + 1)
    assert len(runs) == 2 and all(abs(len(r_) - 30.8 / 25.4 * 100) <= 2 for r_ in runs)


def test_instructions_show_the_stickers_and_their_sheet(sess, tmp_path):
    """The building instructions show a sticker in the step its part comes in, numbered as on the sheet, and
    end with the sheet to print."""
    a = sess.add("3009", "Red", step=1)
    sess.stick(a, text="BAKERY")
    sess.add("3009", "White", at=[0, -24, 0], step=2)
    res = instructions(sess, tmp_path / "book", size=(500, 380), pdf=False)
    assert res["stickers"]["n"] == 1 and res["stickers"]["copies"] == 1
    assert Path(res["stickers"]["sheet"]).exists()
    assert "stickers.pdf" in (tmp_path / "book" / "index.html").read_text()


def test_the_sticker_tools(mcp, tmp_path):
    """The tools an agent uses: the faces of a part, a sticker put on (and a picture of it), LDraw's stickers
    by words, the parts list's `on`, the parts list's stickers to print, the sheet, review() on a sticker a
    brick hides, and a part removed with its stickers."""
    m = mcp
    m.new_model("shop")
    b = json.loads(m.add_part("3009", "Red"))["id"]
    f = json.loads(m.sticker_faces(b))
    assert f["default"] == "f1" and f["faces"][0]["name"] == "front" and f["faces"][0]["studs"][0] > 5.5
    if stk.font_for("面包店", "sans", True, 40)[2]:
        # (a machine with no CJK font - a fresh Linux without fonts-noto-cjk: the characters and the package are
        # named, and nothing is put on - it would print boxes)
        e = json.loads(m.sticker(b, text="BAKERY · 面包店", ink="Dark_Red", border="Dark_Red"))
        assert "包店面" in e["error"] and "fonts-noto-cjk" in e["error"]
        d = json.loads(m.sticker(b, text="BAKERY · 面包店", dry_run=True))
        assert d["characters_no_font_has"] == "包店面" and "fonts-noto-cjk" in d["fonts_hint"]
        r = json.loads(m.sticker(b, text="BAKERY", ink="Dark_Red", border="Dark_Red"))
    else:
        r = json.loads(m.sticker(b, text="BAKERY · 面包店", ink="Dark_Red", border="Dark_Red"))
        assert not r.get("characters_no_font_has")
    assert r["face"]["name"] == "front" and Path(r["picture"]).exists() and "rev" in r
    assert r["id"] == r["sticker"]                    # (its id as every placing tool says it - round 33)
    d = json.loads(m.sticker(b, face="back", text="", dry_run=True))
    assert "error" in d                                         # (a sticker of nothing)
    found = json.loads(m.stickers("police", limit=3))
    assert found["found"] == 3 and all("police" in x["title"].lower() and len(x["size"]) == 2 for x in found["stickers"])
    rows = json.loads(m.list_parts())["parts"]
    assert {x["id"]: x.get("on") for x in rows}[r["sticker"]] == b
    bom = json.loads(m.bom())
    assert bom["stickers_to_print"]
    # (the count check() gives, beside the total with the stickers: a garage's designer wrote down both - round 30)
    assert bom["parts_without_stickers"] == bom["total"] - bom["stickers_to_print"]["copies"] == json.loads(m.check())["parts"]
    sh = json.loads(m.sticker_sheet())
    assert Path(sh["pdf"]).exists() and sh["copies"] == 1
    c = json.loads(m.add_part("3009", "Blue", at=[0, 0, -20]))["id"]          # (a brick right in front of it)
    seen = [x for x in json.loads(m.review())["look_at"] if x["what"].startswith("stickers")]
    assert seen and seen[0]["covered"] == [dict(sticker=r["sticker"], on=b, covered_by=[c])]
    gone = json.loads(m.remove_part(b))
    assert gone["stickers_too"] == [r["sticker"]]


def test_stickers_in_the_studio(tmp_path, monkeypatch):
    """The studio draws a sticker's picture on it (the mesh's texture layer, the picture laid over the film's
    colour), puts one on by hand and draws one again (its face and place kept; another face: placed afresh),
    serves the sheet as a PDF, and in a motion a sticker goes where its part goes."""
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    monkeypatch.setenv("BRICKCAD_CACHE", str(tmp_path / "cache"))
    from starlette.testclient import TestClient
    from brickcad import mcp_server as m
    from brickcad.studio.meshes import mesh_bytes, unpack
    from brickcad.studio.server import Studio
    m.new_model("shop")
    st = Studio(port=0, shared=True)
    c = TestClient(st.app())

    def edit(op, status=200, **body):
        r = c.post("/api/edit", json=dict(op=op, **body), headers={"X-Brickcad": "1"})
        assert r.status_code == status, (op, r.status_code, r.text)
        return r.json()
    b = edit("add", part="3009", color=4)["id"]
    f = edit("sticker_faces", ids=[b])
    assert f["default"] == "f1" and len(f["faces"]) == 4
    r = edit("sticker", on=b, text="BAKERY", background="15", ink="320", face="f1", border=True)
    sid = r["id"]
    s = m._sess()
    assert s.stuck() == {sid: b} and r["face"]["name"] == "front"
    name = s.find(sid).name
    head, arr = unpack(mesh_bytes(s.doc().scope, name, "photo"))
    tex = head["tex"][0]
    assert tex["name"] == name.removesuffix(".dat") + ".png" and tex["count"] == 6
    assert arr["tuv"].min() >= 0 and arr["tuv"].max() <= 1 and len(arr["tpos"]) == 6
    png = c.get(f"/api/texture?name={tex['name']}&color=15")
    assert png.status_code == 200 and png.content[:4] == b"\x89PNG"
    assert c.get("/api/texture?name=nothing.png&color=15").status_code == 404
    # picked, it is drawn again: its words and colours as they were, on the same face
    p = edit("sticker_faces", ids=[sid])
    assert p["sticker"]["design"]["text"] == "BAKERY" and p["sticker"]["colours"] == dict(background=15, ink=320)
    r2 = edit("sticker", replace=sid, text="BAKERY\nsince 1999", background="15", ink="320")
    assert r2["id"] != sid and r2["face"]["name"] == "front" and s.stuck() == {r2["id"]: b}
    r3 = edit("sticker", replace=r2["id"], text="BACK", face="f2")
    assert r3["face"]["name"] == "back"
    assert edit("undo")["ok"] and s.stuck() == {r2["id"]: b}
    pdf = c.get("/api/sticker-sheet")
    assert pdf.status_code == 200 and pdf.content[:4] == b"%PDF"
    # building along: it is pressed onto its face, from in front of it
    u = st.build()["units"][r2["id"]]
    assert u["frm"] == [0.0, 0.0, -1.0] and u["how"] == "pressed onto its face"
    # a motion: the sticker on the arm moves with it, the one on the frame stays
    m.open_model(str(FIX / "actuator_arm_one_part.ldr"))
    s = m._sess()
    on_arm = s.stick("p7", text="ARM")["sticker"]
    on_base = s.stick("p1", text="BASE")["sticker"]
    rows = st.scene()["instances"]
    k = {x["id"]: x["i"] for x in rows}
    d = st.motion(dict(part="p5", about="p5"))
    assert k[on_arm] in d["moving"] and k[on_base] not in d["moving"]
    mats = np.frombuffer(base64.b64decode(d["mats"]), np.float32).reshape(d["n_frames"], len(d["moving"]), 12)

    def M(v):
        A = np.eye(4)
        A[:3, :3], A[:3, 3] = np.array(v[:9], float).reshape(3, 3).T, v[9:12]
        return A
    M0 = lambda i: np.array(rows[i]["m"], float).reshape(4, 4).T
    jc, js = d["moving"].index(k["p7"]), d["moving"].index(k[on_arm])
    rel = np.linalg.solve(M0(k["p7"]), M0(k[on_arm]))
    for fr in (0, d["n_frames"] // 2, d["n_frames"] - 1):
        assert np.allclose(np.linalg.solve(M(mats[fr, jc]), M(mats[fr, js])), rel, atol=1e-3)


def test_a_sticker_no_camera_of_its_page_shows_is_drawn_in_a_box(sess, tmp_path):
    """A popcorn counter's sticker on the side away from the camera passed as seen, and was nowhere to be found on
    its page (cinema, page 191): a sticker turned away is not seen, and one that no side of the page shows - here
    on the back of a counter, facing a wall a stud behind it - is drawn by itself at the foot of its page, on its
    part, with its number."""
    sess.add("3958", "Dark_Bluish_Grey", at=[0, 24, 20], step=1)                  # the floor
    a = sess.add("3009", "Reddish_Brown", step=1)                                  # the counter
    sess.add("3009", "Tan", at=[0, 0, 40], step=1)                                 # a wall behind it
    sess.add("3009", "Tan", at=[0, -24, 40], step=1)
    st = sess.stick(a, face="back", text="POPCORN")
    sess.find(st["sticker"]).step = 2
    res = instructions(sess, tmp_path / "book", size=(600, 450), pdf=False)
    assert res["stickers_shown_in_a_box"]["pages"] == {2: [st["sticker"]]}
    # (shown in its box, it is no hidden part: the modular's was one, with `in_front` {} - round 30)
    assert 2 not in (res.get("new_parts_hidden") or {}).get("pages", {})
    dry = instructions(sess, tmp_path / "dry", size=(600, 450), pdf=False, check_only=True)
    assert dry["stickers_shown_in_a_box"]["pages"] == {2: [st["sticker"]]} and "new_parts_hidden" not in dry
    # the box at the foot of page 2 is there: the counter's colour in it, nowhere in the same corner of page 1
    assert _pixels(tmp_path / "book" / "002.png", sess.lib.colours.get(sess.lib.colours.find("Reddish_Brown")).rgb) > 0


def test_a_sticker_wraps_a_round_face(sess, tmp_path):
    """A round brick's side, a tank, a curved slope: one round face (not the 16 narrow flat sides LDraw draws it
    with), and a sticker on it bent round it - its size as printed, TEXMAP CYLINDRICAL, read the right way round
    from outside, put on again where it was (sticker_info), and as printed on the sheet."""
    scope = sess.doc().scope
    names = [f["name"] for f in stk.all_faces_of(scope.flat("3941.dat"))]
    assert "round front" in names and "front" not in names
    slope = [f for f in stk.all_faces_of(scope.flat("15068.dat")) if f.get("kind") == "round"]
    assert len(slope) == 1 and slope[0]["along"] == "right" and slope[0]["r"] > 60
    assert not [f for f in stk.all_faces_of(scope.flat("3001.dat")) if f.get("kind") == "round"]
    a = sess.add("3941", "Yellow", [0, 0, 0])
    tank = sess.add("6218", "White", [-110, 0, 0])
    sl = sess.add("15068", "Medium_Azure", [80, 0, 0])
    sf = sess.sticker_faces(a)
    assert sess.sticker_faces(a)["default"] == next(r["face"] for r in sf["faces"] if r["name"] == "round front")
    st = sess.stick(a, face="front", text="CAFE", background="Red", ink="White")
    assert st["face"]["name"] == "round front" and st["round"]["goes_round"] == "its width"
    assert 140 <= st["round"]["wraps_deg"] <= 150                      # (made to fit: 150 degrees of it at most)
    lines = sess.embedded[st["part"] + ".dat"]
    assert any(x.startswith("0 !TEXMAP START CYLINDRICAL") for x in lines)
    assert sess.stuck()[st["sticker"]] == a
    info = sess.sticker_info(st["sticker"])
    assert info["face_name"] == "round front" and info["at"] == [0.0, 0.0] and info["turn"] == 0
    assert info["size"] == st["size"] and "round" not in info["design"]
    # at= round the tank, turned: its height round it, put on again where it was
    w = sess.stick(tank, text="WATER", background="Blue", ink="White", size=[30, 60], at=[20, 10], turn=1)
    assert w["round"]["goes_round"] == "its height"
    iw = sess.sticker_info(w["sticker"])
    assert iw["at"] == [20.0, 10.0] and iw["turn"] == 1 and iw["size"] == [30.0, 60.0]
    # on a curved slope its lettering runs along the axis: the picture kept turned in the file, printed straight
    sp = sess.stick(sl, text="SPEED", background="White", ink="Black")
    assert sp["face"]["name"].startswith("round") and sp["round"]["goes_round"] == "its height"
    pic = np.asarray(stk.picture_of(sess, sp["part"] + ".dat", sess._color("White"), 330, 370).convert("L")) < 100
    ys, xs = np.nonzero(pic)
    assert xs.max() - xs.min() > 2 * (ys.max() - ys.min())             # "SPEED" across, not up the page
    assert [r["size"] for r in sess.sticker_list() if r["id"] == sp["sticker"]][0] == pytest.approx(sp["size"], abs=0.06)
    # too long to go round, LDraw's flat stickers, a part pressed on it
    with pytest.raises(ValueError, match="goes round"):
        sess.stick(a, text="X", size=[130, 10], dry_run=True)
    with pytest.raises(ValueError, match="flat"):
        sess.stick(a, part="973p01", dry_run=True)
    assert sess.stick(tank, text="ICE", size=[20, 20], at=[20, 10], dry_run=True).get("over_stickers") == \
        [w["sticker"]]
    sess.add("3005", "Black", [0, 4, -30])
    faults = sess._sticker_faults(sess.main, *sess._parts(sess.main))
    assert [(x["sticker"], x["on"]) for x in faults["covered"]] == [(st["sticker"], a)]
    # drawn so: from the front the red film round the brick, its white letters the right way round
    render(sess, tmp_path / "front.png", lat=0, lon=0)
    assert _pixels(tmp_path / "front.png", (180, 0, 0), tol=70) > 500
    # saved and opened again: on the same parts, the same size
    sess.save(tmp_path / "round.mpd")
    s2 = Session.open(tmp_path / "round.mpd", lib=sess.lib, analyzer=sess.an)
    assert s2.stuck() == sess.stuck()
    assert sorted(r["size"] for r in s2.sticker_list()) == sorted(r["size"] for r in sess.sticker_list())


def test_a_part_over_a_stickers_margin_is_not_said_and_one_over_part_of_it_says_how_much(mcp):
    """A cinema's blade sign was among "stickers that cannot be seen" because a tile lay along the edge of its face
    (round 33's B #7). What stands in front of a sticker's margin only is not said; what hides part of it is
    `partly_covered`, with the share it hides; what hides most of it is `covered`, as before."""
    m, J = mcp, json.loads

    def one(extra):
        m.new_model("sign")
        J(m.place_on_grid("3958", "2", cell=[0, 0], level=0))
        b = J(m.place_on_grid("3004", "White", cell=[2, 2], to=[3, 2], level=1))["id"]
        st = J(m.sticker(b, text="AB", face="-z", picture=False))
        assert st["size"] == [37.5, 21.5]                       # (from 1.25 LDU over the brick's foot)
        return b, st["sticker"], extra()

    # a tile in front whose top reaches 1 LDU over the sticker's lower edge: its margin
    one(lambda: J(m.add_part("3069b", "Red", at=[60, -10.25, 30]))["id"])
    assert "stickers" not in J(m.check())
    # a tile at the brick's foot: 8 LDU up, a third of the sticker
    b, sid, t = one(lambda: J(m.place_on_grid("3069b", "Red", cell=[2, 1], to=[3, 1], level=1))["id"])
    got = J(m.check())["stickers"]
    assert "covered" not in got and got["partly_covered"][0]["sticker"] == sid
    row = got["partly_covered"][0]
    assert row["covered_by"] == [t] and 0.25 < row["hidden_share"] < 0.45 and row["hidden"] == "its lower part"
    look = [x for x in J(m.review())["look_at"] if x["what"].startswith("stickers partly hidden")]
    assert look and look[0]["partly_covered"][0]["sticker"] == sid
    d = J(m.sticker(b, text="CD", face="-z", picture=False, dry_run=True))
    assert d["covered_by"] == [t] and d["hidden"] == "its lower part"
    # a brick right in front of it: covered, as before
    b, sid, c = one(lambda: J(m.place_on_grid("3004", "Red", cell=[2, 1], to=[3, 1], level=1))["id"])
    assert J(m.check())["stickers"]["covered"] == [dict(sticker=sid, on=b, covered_by=[c])]


def test_a_runners_number_goes_on_its_chest_whichever_way_it_looks(mcp):
    """A sports day's runners were turned to run along +x: sticker(torso, face="front") put the number on a side -
    the model's front - and the designer had to name "+x" (round 34). On a minifig's torso "front" and "back" are
    its own; a brick's names stay the model's."""
    m, J = mcp, json.loads
    m.new_model("runners")
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    looks = {}
    for face in (0, 90, 270):
        f = J(m.minifig(cell=[2 + face // 15, 6], level=0, face=face))
        r = J(m.sticker(f["ids"]["torso"], text="7", size=[16, 14], at=[0, 2], face="front", picture=False))
        looks[face] = (r["face"]["facing"], r["face"]["its_own"])
        assert J(m.sticker(f["ids"]["torso"], text="8", size=[16, 14], face="back", picture=False,
                           dry_run=True))["face"]["its_own"] == "back"
    assert looks == {0: ("-z", "front"), 90: ("-x", "front"), 270: ("+x", "front")}
    rows = J(m.sticker_faces(f["ids"]["torso"]))["faces"]
    assert {x["name"]: x["its_own"] for x in rows}["right"] == "front"        # (looking along +x)
    b = J(m.place_on_grid("3004", "Red", cell=[20, 20], to=[21, 20], level=0))["id"]
    got = J(m.sticker(b, text="X", face="front", picture=False, dry_run=True))["face"]
    assert got["facing"] == "-z" and "its_own" not in got


def test_a_sticker_on_a_part_of_a_turned_submodel_says_its_own_way(mcp):
    """a campus's planner put a school bus's names on faces no one sees: face="+x" on a wall of the bus, placed a
    quarter turned in the scene, is the scene's +x (round 35). The reply says which way the face looks in the bus
    itself, and which face looks the way asked there; sticker_faces gives `in_its_submodel` for each."""
    m = mcp
    m.new_model("campus")
    json.loads(m.place_on_grid("3811", "Green", cell=[0, 0], level=0))
    m.new_submodel("bus.ldr")
    w = json.loads(m.place_on_grid("3009", "Yellow", cell=[0, 0], level=0, turn=90, model="bus.ldr"))["id"]
    pl = json.loads(m.add_part("bus.ldr", "16", at=[100, -8, 100], rot=[0, 0, 1, 0, 1, 0, -1, 0, 0]))["id"]
    on = f"{pl}.{w}"
    f = json.loads(m.sticker_faces(on))
    side = next(x for x in f["faces"] if x["facing"] == "+x")
    assert side["in_its_submodel"] == "+z" and "placed turned" in f["in_its_submodel"]
    r = json.loads(m.sticker(on, text="SCHOOL BUS", face="+x", dry_run=True))
    assert "this one looks +z in bus itself; the face that looks +x in bus is face='-z' here" in r["face_in_the_scene"]
    # (a part of the scene itself: nothing said)
    b = json.loads(m.add_part("3009", "Red", at=[0, -8, 200]))["id"]
    assert "face_in_the_scene" not in json.loads(m.sticker(b, text="SHOP", face="-z", dry_run=True))
    assert "in_its_submodel" not in json.loads(m.sticker_faces(b))
