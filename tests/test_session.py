"""Session-level behaviour: placing, snapping, posing, history, output."""
import json
from pathlib import Path

import numpy as np
import pytest

from brickcad.session import Session, instructions, render

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def sess(lib, analyzer):
    return Session.new("t", lib=lib, analyzer=analyzer)


def test_stack_best_seat_joins_all_studs(sess):
    a = sess.add("3001", "red")
    b = sess.attach("3001", "blue", onto=a)
    v = sess.verdict(b)
    assert v["ok"] and v["joined"][a]["stud"] == 8


def test_seats_group_slide_and_spin(sess):
    a = sess.add("32524", "yellow")
    ss = sess.seats("3705", onto=a, color="black")
    assert len(ss) == 7                        # 7 holes (a symmetric axle has no "other way round")
    st = ss[0]
    assert st.free_slide and st.free_spin and st.slide[1] - st.slide[0] > 60
    b = sess.attach("3705", "black", onto=a, seat=0, offset=st.offset0 + 10)
    assert sess.verdict(b)["ok"]


def test_turn_and_loop(sess):
    base = sess.add("32524", "yellow")
    pin = sess.attach("2780", "black", onto=base)
    arm = sess.attach("32524", "red", onto=pin)
    r = sess.turn(arm, about=pin, angle=45)
    assert r["turned"] == 45 and r["verdict"]["ok"]
    r = sess.turn(base, about=arm, angle=10)   # not joined directly: about the pin both sit on
    assert r["turned"] == 10 and base in r["moved"] and arm not in r["moved"]
    sess.undo()
    far = sess.add("3001", "blue", at=(400, 0, 0))
    with pytest.raises(ValueError):
        sess.turn(far, about=arm, angle=10)    # nothing joins them


def test_snap_rough_pose(sess):
    sess.add("3001", "red")
    p = sess.add("3020", "blue", at=[3, -22, -4])
    r = sess.snap(p)
    assert r["verdict"]["joined"] and np.allclose(sess.find(p).m[:3, 3], [0, -8, 0], atol=1e-3)


def test_changes_since(sess):
    a = sess.add("3001", "red")
    r0 = sess.rev
    b = sess.attach("3001", "blue", onto=a)
    sess.move(a, by=[0, 0, 20])
    c = sess.changes(r0)
    assert [x["id"] for x in c["added"]] == [b] and c["moved"][0]["id"] == a


def test_undo_redo(sess):
    a = sess.add("3001", "red")
    sess.attach("3001", "blue", onto=a)
    assert len(sess.model().refs) == 2
    sess.undo()
    assert len(sess.model().refs) == 1
    sess.redo()
    assert len(sess.model().refs) == 2


def test_save_needs_path_after_open(tmp_path, lib, analyzer):
    src = ROOT / "corpus" / "omr" / "8203-1.mpd"
    if not src.exists():
        pytest.skip("corpus not fetched")
    s = Session.open(src, lib=lib, analyzer=analyzer)
    with pytest.raises(ValueError):
        s.save()                               # never overwrites the opened file implicitly
    out = s.save(tmp_path / "x.mpd")
    s2 = Session.open(out, lib=lib, analyzer=analyzer)
    assert [r.id for r in s2.model().refs] == [r.id for r in s.model().refs]


def test_outputs(tmp_path, sess):
    from brickcad.export import bricklink_xml
    a = sess.add("3001", "red")
    sess.attach("3001", "blue", onto=a)
    assert Path(render(sess, tmp_path / "r.png")).exists()
    res = instructions(sess, tmp_path / "book", pdf=True)
    assert res["steps"] >= 1 and Path(res["pdf"]).exists()
    xml, missing = bricklink_xml(sess)
    assert "<ITEMID>3001</ITEMID>" in xml and not missing


def test_physics(sess):
    a = sess.add("3001", "red")
    sess.attach("3001", "blue", onto=a)
    p = sess.physics()
    assert p["stability"]["stands"] and 4 < p["stability"]["mass_g"] < 7


def test_one_step_is_one_undo(sess):
    """Several edits as one change (the studio's "delete these three"): one revision, taken back by one undo."""
    a = sess.add("3001", "red")
    b = sess.add("3001", "blue", at=[0, -24, 0])
    rev = sess.rev
    with sess.one_step():
        sess.move(a, by=[20, 0, 0])
        with sess.one_step():                    # (inside another: part of that one)
            sess.remove(b)
        sess.recolor(a, "green")
    assert sess.rev == rev + 1 and len(sess.model().refs) == 1
    ch = sess.changes(rev)
    assert [x["id"] for x in ch["removed"]] == [b] and [x["id"] for x in ch["moved"]] == [a]
    assert sess.undo() and len(sess.model().refs) == 2
    assert sess.find(a).color == 4 and list(sess.find(a).m[:3, 3]) == [0, 0, 0]
    sess.move(a, by=[0, 0, 20])
    assert sess.undo() and sess.find(a).m[2, 3] == 0      # (and after it, edits are steps of their own again)


def test_mirror_duplicate_submodel(sess):
    w = sess.add("41769", "green", at=[100, -48, 0])
    r = sess.mirror([w], axis="x", at=0)
    assert r["made"] and sess.find(r["made"][0]).name == "41770a.dat"     # left wing -> right wing
    k = sess.add("32526", "red", at=[0, -100, 60])
    assert sess.mirror([k], axis="z", at=0)["made"]
    a = sess.add("3001", "red", at=[0, 0, 200])
    d = sess.duplicate([a], by=[80, 0, 0], times=3)
    assert len(d["made"]) == 3
    sm = sess.make_submodel(d["made"], "row")
    assert sm["parts"] == 3 and "row.ldr" in sess.models
    assert sess.check()["n_collisions"] == 0


def test_flex_hose(sess):
    sess.add("32524", "yellow")
    r = sess.flex("ribbed_hose", ([0, -20, 60], [0, -1, 0]), ([120, -80, 100], [0, -1, 0]), color="Black")
    assert r["segments"] > 10 and 150 < r["length_ldu"] < 200
    roles = {i.role for i in sess.doc().instances() if i.part.startswith("71944")}
    assert roles == {"flex"}
    assert sess.check()["n_collisions"] == 0


def test_studio_io(tmp_path, lib, analyzer):
    import zipfile
    p = tmp_path / "m.io"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("model.ldr", "1 4 0 0 0 1 0 0 0 1 0 0 0 1 3001.dat\n1 1 0 -24 0 1 0 0 0 1 0 0 0 1 3001.dat\n")
    s = Session.open(p, lib=lib, analyzer=analyzer)
    assert s.check()["parts"] == 2 and s.check()["ok"]


def test_mosaic(tmp_path, sess):
    from PIL import Image
    img = Image.new("RGB", (40, 20), (200, 0, 0))
    for x in range(20, 40):
        for y in range(20):
            img.putpixel((x, y), (0, 0, 200))
    p = tmp_path / "flag.png"
    img.save(p)
    r = sess.mosaic(p, width=16)
    assert r["size"] == [16, 8] and r["colours"] == 2
    assert r["plates"] == 16          # each row: one 1x8 red + one 1x8 blue
    assert sess.check()["n_collisions"] == 0


def test_sculpture(tmp_path, sess):
    # a 3 x 2 x 1 box mesh (OBJ)
    v = [(0, 0, 0), (3, 0, 0), (3, 1, 0), (0, 1, 0), (0, 0, 2), (3, 0, 2), (3, 1, 2), (0, 1, 2)]
    f = [(1, 2, 3), (1, 3, 4), (5, 7, 6), (5, 8, 7), (1, 5, 6), (1, 6, 2), (2, 6, 7), (2, 7, 3), (3, 7, 8),
         (3, 8, 4), (4, 8, 5), (4, 5, 1)]
    p = tmp_path / "box.obj"
    p.write_text("".join(f"v {a} {b} {c}\n" for a, b, c in v) + "".join(f"f {a} {b} {c}\n" for a, b, c in f))
    r = sess.sculpture(p, width=6, color="Red")
    assert r["plates"] > 0 and r["pieces"] == 1 and r["floating"] == 0
    assert sess.check()["n_collisions"] == 0


def test_one_undo_per_tool_call(sess):
    sess.add("32524", "yellow")
    n0 = len(sess.model().refs), len(sess.models)
    sess.flex("ribbed_hose", ([0, -20, 60], [0, -1, 0]), ([120, -80, 100], [0, -1, 0]))
    sess.undo()
    assert (len(sess.model().refs), len(sess.models)) == n0
    a = sess.model().refs[0].id
    sess.duplicate([a], by=[0, 0, 200], times=3)
    sess.undo()
    assert len(sess.model().refs) == n0[0]
    sess.mirror([a], axis="x", at=100)
    sess.undo()
    assert len(sess.model().refs) == n0[0]


@pytest.mark.parametrize("part, base", [("6141", "32524"), ("32123b", "3705"), ("2780", "32524"), ("3001", "3001")])
def test_listed_seats_hold_when_placed(sess, part, base):
    """What seats() promises (joined parts, no collision) is what the verdict finds after placing."""
    a = sess.add(base, "yellow")
    for k, st in enumerate(sess.seats(part, color="red", onto=a, limit=6)):
        rid = sess.add(part, "red", m=st.m)
        v = sess.verdict(rid)
        assert v["ok"] and set(v["joined"]) == {j["to"] for j in st.joints}, (k, v)
        sess.undo()


def test_animate_turn_leaves_model(tmp_path, sess):
    from brickcad.session import animate_turn
    base = sess.add("32524", "yellow")
    pin = sess.attach("2780", "black", onto=base)
    arm = sess.attach("32524", "red", onto=pin)
    m0 = sess.find(arm).m.copy()
    r = animate_turn(sess, arm, pin, 90, tmp_path / "t.gif", frames=6)
    assert r["frames"] == 7 and Path(r["gif"]).exists()
    assert np.allclose(sess.find(arm).m, m0) and len(sess.model().refs) == 3


def test_axle_stop_ends_slide(sess):
    """An axle with a stop slides only until the stop meets the block; pushed in by hand it is reported."""
    cb = sess.add("6536", "black")
    r = sess.attach("24316", "grey", onto=cb, seat=1, offset=-30)     # past the stop: ends flush
    m = sess.find(r).m
    stop = m[:3, :3] @ np.array([29.0, 0, 0]) + m[:3, 3]
    assert 10 <= abs(stop[0]) <= 11.5 and sess.verdict(r)["ok"]
    sess.move(r, by=[-np.sign(stop[0]) * 12, 0, 0])                   # stop now in the middle of the hole
    v = sess.verdict(r)
    assert not v["ok"] and v["misaligned"] and v["misaligned"][0].get("why")


def test_fix_moved_turned_part(sess):
    """32531 was renumbered 32531a with a 90 degree turn; a file made for the old orientation is fixed."""
    b = sess.add("32531a", "red")
    pins = [sess.attach("2780", "black", onto=b, seat=k) for k in range(3)]
    assert sess.check()["ok"]
    sess.find(b).name = "32531.dat"                     # as an old file would have it
    sess._doc_cache = None
    c = sess.check()
    assert not c["ok"] and "fix_moved_parts" in c["hints"][0]
    r = sess.fix_moved_parts()
    assert [x["now"] for x in r["replaced"]] == ["32531a.dat"] and sess.check()["ok"]


def test_dogfood4_helpers(sess):
    """Seat ends, slide_to, twins, spacing why, blocked-section hint, submodel child connectors."""
    beam = sess.add("32524", "yellow")
    ss = sess.seats("3749", color="tan", onto=beam)
    assert set(ss[0].ends) == {"pin end", "axle end"}
    # an axle joiner on an axle end: the flipped twin is the same shape on the same slide
    ap = sess.add("11214", "grey", at=[0, -200, 0])
    assert len(sess.seats("59443", color="grey", onto=ap)) == 1
    cb = sess.add("6536", "black", at=[0, -400, 0])
    st = sess.seats("3705", color="black", onto=cb)[0]
    off = sess.offset_toward("3705", st, [30, -400, 0])
    assert abs(st.pick(off, None).m[0, 3] - 30) < 0.6
    # two pins 105 apart cannot both take one beam
    p1 = sess.add("2780", "black", rot=[0, 1, 0, -1, 0, 0, 0, 0, 1], at=[0, -600, 0])
    p2 = sess.add("2780", "black", rot=[0, 1, 0, -1, 0, 0, 0, 0, 1], at=[105, -600, 0])
    assert not sess.seats("32524", color="red", onto=[p1, p2], to=[f"{p1}:c0", f"{p2}:c0"], to_all=True)
    assert "105.0 LDU apart" in sess.seats_info["why"]


def test_round_pin_in_axle_hole_hint(sess):
    lb = sess.add("32056", "grey", rot=[-1, 0, 0, 0, 0, -1, 0, -1, 0])
    sess.add("11214", "grey", at=[0, 0, 5], rot=[0, 0, 1, 0, 1, 0, -1, 0, 0])   # pin end in the axle hole
    c = sess.check()
    assert c["collisions"] and "round pin" in c["collisions"][0].get("why", "")


def test_connectors_of_submodel_child(sess):
    sub = sess.new_model("w")
    sess.add("3001", "red", model=sub)
    sess.add("3001", "blue", at=[0, -24, 0], model=sub)
    sid = sess.add(sub, at=[100, 0, 0])
    cs = sess.connectors(f"{sid}.1")
    assert cs and abs(cs[0]["at"][0] - 100) < 70


def test_mirrored_socket_and_deep_socket(sess):
    """A round 1x1 tile (socket from an upside-down primitive) sits on a stud the right way up; a 1x1 brick
    with a 20-deep socket sits on the stud with its bottom on the plate, not sunk 16 LDU into it."""
    plate = sess.add("3024", "red")
    t = sess.attach("98138", "trans-clear", onto=plate)
    assert sess.verdict(t)["ok"] and abs(sess.find(t).m[1, 3] - (-8)) < 0.5
    sess.undo()
    b = sess.attach("60475b", "black", onto=plate)
    assert sess.verdict(b)["ok"] and abs(sess.find(b).m[1, 3] - (-24)) < 0.5    # bottom on the plate top


def test_tyre_on_rim_and_seat_options(sess):
    rim = sess.add("93593", "grey")
    ss = sess.seats("92409", color="black", onto=rim)
    assert ss and ss[0].joints[0]["kind"] == "tyre"
    a = sess.add("3001", "red", at=[0, -300, 0])
    sess.add("3001", "blue", at=[40, -300, 0])
    assert all({j["to"] for j in st.joints} == {a} for st in sess.seats("3001", color="y", onto=a, only=True))
    p = sess.add("3795", "grey", at=[0, -600, 0])                 # 2x6 plate: a 1x4 across it ties 6 ways
    near = sess.seats("3710", color="r", onto=p, align=[[1, 0, 0], [0, 0, 1]], prefer=[10, -608, -20])[0]
    assert np.allclose(near.m[:3, 3], [10, -608, -20], atol=0.5)


def test_stop_partly_in_warns(sess):
    cb = sess.add("6536", "black")
    r = sess.attach("24316", "grey", onto=cb, seat=1, offset=-30)        # flush
    m = sess.find(r).m
    stop = m[:3, :3] @ np.array([29.0, 0, 0]) + m[:3, 3]
    sess.move(r, by=[-np.sign(stop[0]) * 4, 0, 0])                      # stop 4 LDU into the hole
    v = sess.verdict(r)
    assert not v["ok"] and v.get("warnings") and "inside the hole" in v["warnings"][0]   # impossible: not ok


def test_symmetric_part_both_sides_and_submodel_ids(sess):
    beam = sess.add("32316", "yellow", rot=[0, 0, 1, 1, 0, 0, 0, 1, 0])
    hub = sess.seats("87082", color="black", onto=beam, to=[f"{beam}:c5"])
    assert len(hub) == 2 and abs(hub[0].m[2, 3] + hub[1].m[2, 3]) < 0.5      # in front and behind
    with pytest.raises(KeyError):
        sess.make_submodel(["p999"], "nose")
    pin = sess.attach("2780", "black", onto=beam)
    r = sess.make_submodel([beam, pin], "frame")
    assert r["inside"][pin] == f"{r['id']}.{pin}"
    assert sess.connectors(r["inside"][pin])
    base = sess.add("32524", "red", at=[0, -200, 0])
    ss = sess.seats("frame.ldr", onto=base, using=[f"{pin}:c0"])
    assert ss and ss[0].joints[0]["from"] == pin


@pytest.mark.skipif(not ((ROOT / "corpus" / "omr" / "42102-1.mpd").exists() and (ROOT / "tests" / "fixtures" / "42102-parts.csv").exists()),
                    reason="the OMR corpus or Rebrickable's parts list of 42102 is not here")
def test_bom_compare_official_model():
    """The official 42102 model against its Rebrickable parts list: no line differs (variants, spares,
    rubber colours and embedded part names handled); one part taken for another shows up."""
    from brickcad.session import Session
    s = Session.open(str(Path(__file__).resolve().parents[1] / "corpus" / "omr" / "42102-1.mpd"))
    csv = Path(__file__).parent / "fixtures" / "42102-parts.csv"
    assert s.bom_compare(csv)["differ"] == 0
    r = next(r for mdl in s.models.values() for r in mdl.refs if r.name == "2780.dat")
    r.name = "6558.dat"
    s._doc_cache = None
    d = s.bom_compare(csv)["lines_that_differ"]
    assert {x["part"] for x in d} >= {"2780", "6558"}


BOOK = Path("data/booklets/42044-1/instructions-1.pdf")


@pytest.mark.skipif(not BOOK.exists(), reason="local copy of LEGO's 42044 booklet")
def test_booklet_steps_42044():
    from brickcad.booklet import booklet_steps
    b = booklet_steps(BOOK)
    assert len(b["steps"]) == 43 and b["pieces"] == 112          # = the set's parts list without spares
    assert [s["pieces"] for s in b["steps"][:4]] == [3, 3, 2, 7]


@pytest.mark.skipif(not BOOK.exists(), reason="local copy of LEGO's 42044 booklet")
def test_compare_step_fits_a_right_step(tmp_path):
    from brickcad.booklet import booklet_steps, compare_step
    from brickcad.session import Session
    s = Session.open(str(Path(__file__).resolve().parent / "fixtures" / "built_42044.mpd"))
    r = compare_step(s, BOOK, booklet_steps(BOOK), 6, tmp_path)
    assert r["fit"] > 0.8 and Path(r["compare"]).exists()


@pytest.mark.skipif(not (ROOT / "corpus" / "omr" / "42044-1.mpd").exists(), reason="the OMR corpus is not here")
def test_swing_to_closes_a_loop():
    """42044: the tail built alone (dogfood control 1), hung on the frame's 15L beam by its long pin, closes onto
    the L-beam by swinging its white strut about its pivot."""
    import json
    from brickcad import mcp_server as m
    root = Path(__file__).resolve().parents[1]
    o = Session.open(str(root / "corpus" / "omr" / "42044-1.mpd"))
    ctl = Session.open(str(root / "tests" / "fixtures" / "tail_42044.mpd"))
    m.new_model("42044")
    s = m._sess()
    for r in o.models[o.main].refs:
        if r.step <= 6 and not r.name.endswith(".ldr"):
            s.add(r.name, r.color, m=r.m, step=r.step)
    sub = json.loads(m.new_submodel("tailc"))["model"]
    for r in ctl.models[ctl.main].refs:
        s.add(r.name, r.color, m=r.m, step=r.step, model=sub)
    pin = next(r.id for r in s.models[sub].refs if r.name == "32054.dat")
    wb = next(r.id for r in s.models[sub].refs if r.name == "41239.dat")
    ss = s.seats(sub, to=["p7:0"], using=[f"{pin}:0"])
    assert ss
    inst = s.add(sub, m=ss[0].m)                       # hung on p7 at whatever angle the seat came with
    r = s.swing_to(f"{inst}.{wb}", next(iter(s.verdict(wb, sub)["joined"])), "p22:c3")
    assert r["joined_target"] and not s.verdict(inst)["collisions"]


@pytest.mark.skipif(not BOOK.exists(), reason="local copy of LEGO's 42044 booklet")
def test_booklet_text_fallback_matches(tmp_path, monkeypatch):
    # some poppler builds abort in pdftotext -bbox; the pdftohtml XML reading must give the same steps
    import brickcad.booklet as bk
    a = [(s["step"], s["page"], s["pieces"]) for s in bk.booklet_steps(BOOK)["steps"]]
    bk._PAGE_CACHE.clear()
    monkeypatch.setattr(bk, "_pages", lambda p: bk._pages_xml(p, tmp_path))
    try:
        b = [(s["step"], s["page"], s["pieces"]) for s in bk.booklet_steps(BOOK)["steps"]]
    finally:
        bk._PAGE_CACHE.clear()
    assert a == b and len(a) == 43


B9390 = Path("data/booklets/9390-1")


@pytest.mark.skipif(not B9390.exists(), reason="local copy of LEGO's 9390 booklets")
def test_booklet_page_numbers_and_second_book():
    # page numbers make a perfect 1, 2, 3 ... run and must not be taken for steps; book 2 goes on from step 20;
    # parts boxes on a callout's sub-step pages count for the step that puts the callout in place
    from brickcad.booklet import booklet_steps
    b1, b2 = booklet_steps(B9390 / "instructions-1.pdf"), booklet_steps(B9390 / "instructions-2.pdf")
    assert [b1["steps"][0]["step"], b1["steps"][-1]["step"], b1["pieces"]] == [1, 19, 72]
    assert [b2["steps"][0]["step"], b2["steps"][-1]["step"], b2["pieces"]] == [20, 37, 66]


def test_a_cone_on_an_axles_end_sits_on_the_shoulder(sess):
    """A 1 x 1 cone has an axle hole in its foot and a bar-wide bore above it: an axle goes in 12 LDU, up to the
    shoulder between the two. The mesh test alone lets the axle's end nearly 1 LDU into the narrower bore, and
    the seat used to be offered there - where check() called it "a stop or collar 12.9 LDU inside the hole"
    (the shoulder's distance from the hole's mouth, not how far the axle had gone past it). The seat's range
    now ends on the shoulder, and a pose past it is measured by how far the shaft must come back."""
    ax = sess.add("3706", "black")                                   # axle 6, along x
    seats = [st for st in sess.seats("4589", color="red", onto=ax) if {j["kind"] for j in st.joints} == {"axle"}]
    assert len(seats) == 2                     # one on each end
    for st in seats:                           # 60 (half the axle) + 2 (from the shoulder to the connector's origin)
        assert [(min(abs(a), abs(b)), max(abs(a), abs(b))) for a, b in st.free_slides] == [(62.0, 70.0)]
        assert abs(abs(st.offset0) - 62.0) < 1e-6
    c = sess.attach("4589", "red", onto=ax)
    v = sess.verdict(c)
    assert v["ok"] and not v.get("warnings") and v["joined"][ax] == {"axle": 1}
    assert sess.check()["ok"] and not sess.check().get("stops_in_holes")
    x = float(sess.find(c).m[0, 3])
    sess.move(c, by=[-np.sign(x) * 0.9, 0, 0])                       # 0.9 LDU further on: the end is in the bar bore
    stops = sess.check().get("stops_in_holes") or []
    assert len(stops) == 1 and abs(stops[0]["depth"] - 0.9) < 0.11


def test_a_crank_turned_by_align_goes_on_the_end_of_its_shaft(tmp_path, monkeypatch):
    """A winch crane an agent built. Its crank - a thin beam with an axle hole in the middle and one at the end -
    was to go on the last 20 LDU of a shaft that carries a gear and runs in two bearings, arm up: align= to
    turn it, slide_to= for the place. The seat that align= handed back was a twin of the seat 40 LDU further
    along the shaft, with the seat's own offset still written on it: its free stretches were listed 40 LDU out,
    the one at the shaft's end fell outside the seat's reach, and the crank was sent to the gearbox ("the asked
    place is not free") - or, left to choose, took its middle hole and made a crank half as long. The turned
    seat now stands where the seat does and keeps its true offset."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(Path(__file__).parent / "fixtures" / "winch_crane.mpd"))
    m.remove_part("p33")
    al = [[[0, 1, 0], [0, 0, 1]], [[0, 0, 1], [0, -1, 0]]]
    st = m._sess().seats("33299a", onto=["p32"], using=[3], align=al, limit=12)[0]
    assert [(round(a, 1), round(b, 1)) for a, b in st.free_slides] == [(-30.0, -10.0), (49.5, 70.0)]
    for kw in (dict(using=[3]), dict()):
        r = json.loads(m.attach("33299a", "0", onto=["p32"], slide_to=[130, -134, 355], align=al, **kw))
        assert r["at"] == [130.0, -134.0, 355.0] and "warning" not in r and r["seat"]["pairs"] == ["c3->p32:c0"]
        assert r["verdict"]["joined"] == {"p32": {"axle": 1}} and r["verdict"]["collisions"] == []
        m.undo()
    # the same turn as four directions in turn, and in words (+y is down): round 34 read align= as one flat list
    # of directions - pairs given as pairs were "only 0-dimensional arrays can be converted", four words one pair
    for al_ in ([[0, 1, 0], [0, 0, 1], [0, 0, 1], [0, -1, 0]], ["down", "+z", "+z", "up"]):
        r = json.loads(m.attach("33299a", "0", onto=["p32"], slide_to=[130, -134, 355], align=al_, using=[3]))
        assert r["at"] == [130.0, -134.0, 355.0] and r["seat"]["pairs"] == ["c3->p32:c0"], r
        m.undo()
    assert "in pairs" in json.loads(m.attach("33299a", "0", onto=["p32"], align=["down", "+z", "up"]))["error"]
    # seats() reads it the same way: the same first seat, in words or as pairs
    a_ = json.loads(m.seats("33299a", onto=["p32"], using=[3], align=al))["seats"][0]
    b_ = json.loads(m.seats("33299a", onto=["p32"], using=[3], align=["down", "+z", "+z", "up"]))["seats"][0]
    assert a_["at"] == b_["at"] and a_["rot"] == b_["rot"]


def test_an_instruction_page_turns_to_where_its_new_parts_show(tmp_path, monkeypatch):
    """A drawbridge an agent built: the step that adds its crank - a bevel gear, an axle, two half bushes, an
    arm and a handle on the far side of a tower - was drawn from the booklet's camera with all of it behind the
    tower ("nothing flags a step whose new parts can't be seen; I had to find this by eye"). From the middle of
    each new part, toward its corners and from its ends a line to the camera is tried against what was built
    before; a page whose new parts are hidden goes round to the side that shows them, and the reply says which
    pages did - and which parts no side tried could show."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(Path(__file__).parent / "fixtures" / "drawbridge_worm.mpd"))
    r = json.loads(m.make_instructions(out_dir=str(tmp_path / "ins"), lat=30, lon=35))
    assert 18 in r["camera_moved_to_show_the_new_parts"] and "new_parts_hidden" not in r
    steps = json.loads(Path(r["steps_json"]).read_text())
    assert steps[17]["page"] == 18 and {x["part"] for x in steps[17]["parts"]} >= {"6589", "6632", "6587"}
    # a page with a camera of its own was not looked at: any view given took it off the list, shown or not
    # (a designer "fixed" thirty pages of a building with one view from above, and looked at one of them).
    # Now it is looked at - and where it hides new parts another side shows, that side is drawn (round 27:
    # three designers' cameras hid more than the booklet's own sides)
    r = json.loads(m.make_instructions(out_dir=str(tmp_path / "ins2"), lat=30, lon=35, views={"18": [30, 35]}))
    assert r["view_given_not_used"]["pages"] == [18] and "new_parts_hidden" not in r
    cam = r["view_given_not_used"]["cameras"][0]                   # what each camera hid (round 29)
    assert cam["page"] == 18 and cam["yours"] == [30.0, 35.0] and cam["yours_hid"] > cam["it_hides"] == 0
    assert 18 not in r.get("camera_moved_to_show_the_new_parts", [])
    assert (tmp_path / "ins" / "018.png").exists()


def test_a_part_looked_at_on_its_own(tmp_path, monkeypatch):
    """The 1 x 7 rack 87761 has teeth over the middle 50 LDU of its 140 and plain ends with holes: read as a
    number alone ("toothed_length_ldu: 50") a designer took it for a mistake in the catalogue and avoided the
    part, "with no cheap way to see it". part_info says that the ends are plain, and draws the part on request;
    a half pin's short end is called what it is - a stud."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("t")
    d = json.loads(m.part_info("87761", picture=True))
    assert d["gear"]["toothed_length_ldu"] == 50.0 and d["gear"]["part_length_ldu"] == 140.0 and "plain" in d["gear"]["plain_ends"]
    assert Path(d["picture"]).exists() and "picture_error" not in d
    assert "plain_ends" not in json.loads(m.part_info("3743"))["gear"]
    pin = next(c for c in json.loads(m.part_info("4274"))["connectors"] if " pin at" in c)
    assert "= a stud" in pin


def test_snap_part_turns_an_axle_to_the_cross_of_what_sits_on_it(tmp_path, monkeypatch):
    """An arm with cross holes put on an axle at 20 degrees (a lever of a linkage: its angle is the design) -
    "axle turned 20 degrees from the cross of the hole". The axle is what gives: snap_part(axle) turns it
    about its own line, with the bush that rides on it, and the model checks. Two arms a quarter turn apart
    fit one axle; two that are 45 degrees apart cannot, and the reply says so. (A wiper's designer had worked
    out the turn of every axle, bush and axle pin by hand.)"""
    import math
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))

    def rig(angles):
        m.new_model("spin")
        m.add_part("3700", at=[0, 0, 0], color="4")
        ax = json.loads(m.add_part("3706", at=[0, 10, 0], rot=[0, 0, -1, 0, 1, 0, 1, 0, 0], color="0"))["id"]
        bush = json.loads(m.attach("3713", onto=[ax], near=[0, 10, 22], color="71"))["id"]
        R0 = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
        for i, deg in enumerate(angles):
            t = math.radians(deg)
            Rz = np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])
            m.add_part("6632", at=[0, 10, -15 - 10 * i], rot=[float(v) for v in (Rz @ R0).flatten()], color="71")
        return ax, bush

    ax, bush = rig([20])
    c = json.loads(m.check())
    assert not c["ok"] and c["misaligned"][0]["why"].startswith("axle turned 20 degrees")
    assert f"snap_part('{ax}') turns the axle" in " ".join(c["hints"])
    r = json.loads(m.snap_part(ax))
    assert r["turned"] == [ax, bush] and abs(r["by_deg"]) == 20.0 and r["with_it"] == [bush]
    assert json.loads(m.check())["ok"]
    m.undo()
    assert not json.loads(m.check())["ok"]                                   # one step back
    ax, bush = rig([20, 110])
    assert "error" not in json.loads(m.snap_part(ax)) and json.loads(m.check())["ok"]
    ax, bush = rig([20, 65])
    r = json.loads(m.snap_part(ax))
    assert "not a quarter turn apart" in r["error"] and not json.loads(m.check())["ok"]


def test_a_wheel_and_its_tyre_are_matched_with_their_mirror_image(lib, analyzer):
    """mirror() takes a copy for the same part turned when its surface lies as near the mirror image as the
    part's own does. That was "within 1.2 LDU on average" for every part - and a rim 86 LDU across has its own
    samples 1.7 apart: a car's front corner mirrored came back with the rim and the tyre `unmatched` and the
    model in two pieces. The limit goes by what a perfect match of that part looks like."""
    s = Session.open(ROOT / "tests" / "fixtures" / "supercar_chassis.mpd", lib=lib, analyzer=analyzer)
    for rid in ("p44", "p45"):
        s.remove(rid)
    r = s.mirror(["p30", "p31"], axis="x", at=0.0)
    assert r["unmatched"] == [] and len(r["made"]) == 2
    rim, tyre = (s.find(x, None) for x in r["made"])
    assert (rim.name, tyre.name) == ("56908.dat", "41897.dat")
    assert rim.m[0, 3] == pytest.approx(-194.8, abs=0.6) and tyre.m[0, 3] == pytest.approx(-194.8, abs=0.6)
    c = s.check()
    assert c["pieces"] == 1 and c["n_collisions"] == 0
    # a part that has a hand is still not its own mirror image: its counterpart is taken
    s2 = Session.new("panels", lib=lib, analyzer=analyzer)
    a = s2.add("11946", 4, m=np.eye(4))
    r = s2.mirror([a], axis="x", at=100.0)
    assert r["unmatched"] == [] and s2.find(r["made"][0], None).name == "11947.dat"


def test_gears_that_run_into_each_other_are_told_how_far_off(lib, analyzer):
    """A bevel gear put 5 LDU too near the crossing of the two axles "collides" with its mate: the check says
    of two gears what a gear's place explains - which of them sits how far off, and which way to slide it (it
    was in gear_places' reply alone, and in mechanism()'s nearly_meshing for those who asked)."""
    s = Session.open(ROOT / "tests" / "fixtures" / "single_bevels.ldr", lib=lib, analyzer=analyzer)
    assert s.check()["n_collisions"] == 0
    r = s.find("p6", None)
    r.m = r.m.copy()
    r.m[2, 3] -= 5.0
    s._doc_cache = None
    c = s.check()
    assert c["n_collisions"] == 1
    row = c["collisions"][0]
    assert (row["a"], row["b"]) == ("p4", "p6")
    assert row["gears"] == ("at right angles but not in mesh: p6 sits 5.0 LDU too near to the other gear's axle "
                            "(slide it along its own)")
    assert any(h.startswith("p4 and p6 are gears that run into each other") for h in c["hints"])


def test_check_answers_kept_on_disk_between_processes(tmp_path):
    """Each script an agent runs is a new process that opens the model and checks it whole: the pairs' answers
    are written to BRICKCAD_OUT/.brickcad-cache as the process ends and read by the next - which says exactly
    what the first said. BRICKCAD_DISK_MEMO=0 writes nothing."""
    import os, subprocess, sys
    from pathlib import Path
    src = str(Path(__file__).resolve().parents[1] / "src")
    model = str(Path(__file__).resolve().parent / "fixtures" / "crane_skeleton.mpd")
    code = ("import json, sys\nfrom brickcad import mcp_server as m\nm.open_model(sys.argv[1])\n"
            "c = json.loads(m.check()); c.pop('rev', None)\nprint(json.dumps(c, sort_keys=True))\n")

    def run(out, **env):
        e = dict(os.environ, PYTHONPATH=src, BRICKCAD_OUT=str(out), **env)
        r = subprocess.run([sys.executable, "-c", code, model], capture_output=True, text=True, env=e, timeout=600)
        assert r.returncode == 0, r.stderr[-2000:]
        return r.stdout.strip().splitlines()[-1]
    a = run(tmp_path / "a")
    kept = list((tmp_path / "a" / ".brickcad-cache").glob("check-*.pkl"))
    assert len(kept) == 1 and kept[0].stat().st_size > 1000
    assert run(tmp_path / "a") == a
    assert run(tmp_path / "b", BRICKCAD_DISK_MEMO="0") == a
    assert not (tmp_path / "b" / ".brickcad-cache").exists()


def test_a_submodel_further_down_the_file_is_not_read_again(monkeypatch):
    """A submodel that only stands further down the document than when it was read - a part was added to a model
    before it - is the parse it had, its parts and snaps at their new lines: field for field what reading it
    there gives, and the first reading of it as it was (round 34: a bank's script, three storeys, read 3,889 of
    the 6,749 blocks of its documents again, 3,355 of them only further down - now 930)."""
    from brickcad import ldraw
    sub = ["0 FILE sub.ldr", "0 sub", "0 Name: sub.ldr", "1 4 0 0 0 1 0 0 0 1 0 0 0 1 3001.dat", "0 STEP",
           "0 !LDCAD SNAP_CYL [gender=M] [caps=none] [secs=R 6 8]", "1 1 0 -24 0 1 0 0 0 1 0 0 0 1 3003.dat"]
    main = ["0 FILE main.ldr", "0 main", "1 16 0 0 0 1 0 0 0 1 0 0 0 1 sub.ldr"]
    one = "\n".join(main + sub) + "\n"
    two = "\n".join(main + ["1 2 40 0 0 1 0 0 0 1 0 0 0 1 3001.dat"] + sub) + "\n"
    real = ldraw.parse_text
    read = []
    monkeypatch.setattr(ldraw, "parse_text", lambda name, *a, **k: read.append(name) or real(name, *a, **k))
    monkeypatch.setattr(ldraw, "_PARSED", {})

    def kept(text):
        return {n: ldraw.parse_kept(n, ls, "<text>", st) for n, ls, st in ldraw.split_mpd(text)}

    def fresh(text):
        return {n: real(n, ls, "<text>", st) for n, ls, st in ldraw.split_mpd(text)}

    def said(f):
        return ([(r.line, r.name, r.color, r.step, r.invert, r.m.tolist()) for r in f.refs],
                [(r.line, r.name) for r in f.vis_refs], list(f.snaps), f.steps, f.title, f.header, f.digest)
    a, b, a2 = kept(one), kept(two), kept(one)
    assert read == ["main.ldr", "sub.ldr", "main.ldr"]          # sub.ldr read once, main.ldr as each was
    for got, text in ((a, one), (b, two), (a2, one)):
        want = fresh(text)
        assert {n: said(f) for n, f in got.items()} == {n: said(f) for n, f in want.items()}
    assert [r.line for r in b["sub.ldr"].refs] == [r.line + 1 for r in a["sub.ldr"].refs]
    assert [ln for ln, _ in b["sub.ldr"].snaps] == [ln + 1 for ln, _ in a["sub.ldr"].snaps]


def test_a_document_s_pictures_are_read_once_and_apart_from_its_models(monkeypatch):
    """The pictures a document carries (`0 !DATA` blocks of base64, after its models as brickcad writes them -
    a cinema's 14 stickers, a thousand lines each) are decoded once for the same text, and its models read
    without them: the very blocks and bytes of reading it all line by line, wherever the pictures stand (round
    34: 19 of a cinema's 120 seconds of rebuilding went on reading them again at each change)."""
    import base64
    from brickcad import ldraw
    png = bytes(range(256)) * 9
    b64 = base64.b64encode(png).decode()
    data = ["0 !DATA sticker-a.png"] + ["0 !: " + b64[i:i + 76] for i in range(0, len(b64), 76)]
    data2 = ["  0 !DATA sticker-b.png"] + ["0 !: " + b64[i:i + 60] for i in range(0, len(b64), 60)]
    models = ["0 FILE main.ldr", "0 main", "1 16 0 0 0 1 0 0 0 1 0 0 0 1 sub.ldr", "0 FILE sub.ldr", "0 sub",
              "1 4 0 0 0 1 0 0 0 1 0 0 0 1 3001.dat", "0 !BRICKCAD NOTE p3 a note"]
    late = ["0 FILE late.ldr", "1 4 0 0 0 1 0 0 0 1 0 0 0 1 3003.dat"]
    texts = ["\n".join(models + data + data2) + "\n", "\r\n".join(models + data + data2),
             "\n".join(models + data + late), "\n".join(models[:3] + data + models[3:]),
             "\n".join(models + data + ["0 NOFILE"] + data2), "\n".join(data + models), "\n".join(models)]
    monkeypatch.setattr(ldraw, "_SPLIT_DATA", {})
    for t in texts:
        assert ldraw.split_mpd(t) == ldraw._split_mpd(t)
        assert ldraw.split_data(t) == ldraw._split_data(t)
    assert ldraw.split_data(texts[0]) == {ldraw.norm_name("sticker-a.png"): png, ldraw.norm_name("sticker-b.png"): png}
    assert [n for n, _, _ in ldraw.split_mpd(texts[0])] == ["main.ldr", "sub.ldr"]
    real = ldraw._split_data
    calls = []
    monkeypatch.setattr(ldraw, "_split_data", lambda t: calls.append(1) or real(t))
    changed = texts[0].replace("3001.dat", "3002.dat")          # a model changed, the pictures not
    for t in (texts[0], changed, texts[0]):
        got = ldraw.split_data(t)
        assert set(got) == {ldraw.norm_name("sticker-a.png"), ldraw.norm_name("sticker-b.png")}
        got.clear()                                              # (what a caller does with it is its own)
    assert calls == []                                           # (decoded when texts[0] was read above)


def test_box_tests_a_coordinate_at_a_time_give_the_old_answers():
    """The step planner's box tests worked a coordinate at a time (round 34) give what the rows of three gave:
    the sweep's boxes that meet (all() along each row), and the hidden-part search's slab ranges (np.where over
    the axes the camera runs across, max() and min() along each row) - for boxes on a grid, where ties abound,
    and for a camera along an axis."""
    from brickcad.assembly import _meets
    from brickcad.session import _slab_along
    rng = np.random.default_rng(34)
    for n in (0, 1, 7, 400):
        lo = np.round(rng.uniform(-200, 200, (n, 3)) / 4) * 4
        hi = lo + np.round(rng.uniform(0, 80, (n, 3)) / 4) * 4
        if n:
            lo[0, 1] = np.nan                                     # (a part with no box)
        for _ in range(20):
            top, bottom = np.round(rng.uniform(-150, 150, 3) / 4) * 4, np.round(rng.uniform(-250, 50, 3) / 4) * 4
            assert np.array_equal(_meets(lo, hi, top, bottom), (lo <= top).all(1) & (hi >= bottom).all(1))
        ok = np.isfinite(lo).all(1)
        lo, hi = lo[ok], hi[ok]
        for d in ([0.3, -0.5, 0.81], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.6, 0.0, -0.8]):
            d = np.asarray(d, float)
            par = np.abs(d) < 1e-9
            d_ = np.where(par, 1.0, d)
            plo = np.round(rng.uniform(-100, 100, 3) / 4) * 4
            phi = plo + np.round(rng.uniform(0, 40, 3) / 4) * 4
            for a_, b_ in ((plo, phi), (plo, plo)):
                s1, s2 = (lo - b_) / d_, (hi - a_) / d_
                meet = (a_ <= hi) & (lo <= b_)
                want_lo = np.where(par, np.where(meet, -np.inf, np.inf), np.minimum(s1, s2)).max(1) if len(lo) else np.zeros(0)
                want_hi = np.where(par, np.where(meet, np.inf, -np.inf), np.maximum(s1, s2)).min(1) if len(lo) else np.zeros(0)
                got_lo, got_hi = _slab_along([lo[:, c] for c in range(3)], [hi[:, c] for c in range(3)], a_, b_, d_, par)
                assert np.array_equal(got_lo, want_lo) and np.array_equal(got_hi, want_hi)


def test_a_model_is_saved_under_the_name_it_was_given(tmp_path, monkeypatch):
    """A seaside bookshop's designer (round 34): new_model("block_E") and new_submodel("E_floor1.ldr") were saved
    as block_e.ldr and e_floor1.ldr - LDraw reads names in any case, but the files are the person's."""
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    from brickcad import mcp_server as m
    J = json.loads
    assert J(m.new_model("block_E")) == {"model": "block_e.ldr", "in_the_file": "block_E.ldr"}
    assert J(m.new_submodel("E_floor1.ldr"))["in_the_file"] == "E_floor1.ldr"
    J(m.place_on_grid("3001", "Red", cell=[0, 0], level=0, model="e_floor1.ldr"))      # (any case reaches it)
    J(m.add_part("E_floor1.ldr", "16", at=[0, 0, 0]))
    J(m.save_model(str(tmp_path / "block.mpd")))
    text = (tmp_path / "block.mpd").read_text()
    for line in ("0 FILE block_E.ldr", "0 Name: block_E.ldr", "0 FILE E_floor1.ldr", "0 Name: E_floor1.ldr"):
        assert line in text.splitlines()
    assert any(x.startswith("1 16 ") and x.endswith(" E_floor1.ldr") for x in text.splitlines())
    J(m.open_model(str(tmp_path / "block.mpd")))
    J(m.save_model(str(tmp_path / "again.mpd")))
    assert (tmp_path / "again.mpd").read_text() == text
    assert J(m.new_model("plain")) == {"model": "plain.ldr"}
