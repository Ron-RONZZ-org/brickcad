"""Physics against known answers: StableLego's stairs (19 hold, 20 break) and a 1/9 gear train."""
from pathlib import Path

import pytest

from brickcad.session import Session

FIX = Path(__file__).parent / "fixtures"


@pytest.mark.parametrize("n, breaks", [(19, False), (20, True)])
def test_stairs(lib, analyzer, n, breaks):
    s = Session.open(FIX / f"stair{n}.ldr", lib=lib, analyzer=analyzer)
    weak = s.physics()["stability"]["weak_joints"]
    assert any(not w["holds"] for w in weak) == breaks


def test_gear_train_ratio(lib, analyzer):
    s = Session.open(FIX / "gear_2stage.ldr", lib=lib, analyzer=analyzer)
    sp = s.physics(drive="p3")["mechanism"]["speeds"]
    assert sorted(round(abs(v), 4) for v in sp.values()) == [0.1111, 0.3333, 1.0]


def test_axle_turned_in_a_cross_hole_is_misaligned_and_not_offered():
    import json
    import numpy as np
    from brickcad import mcp_server as m
    m.new_model("spin")
    s = m._sess()
    beam = s.add("6632", 25, m=np.eye(4))                          # thin 1x3: cross holes at both ends
    hole = next(c.split()[0] for c in json.loads(m.connectors(beam))["connectors"] if "axle hole" in c)
    ss = s.seats("32073", color=0, to=[f"{beam}:{hole}"])           # an axle 5 through one of them
    assert ss
    ax = s.attach("32073", 0, onto=[beam], seat=ss[0])
    assert s.verdict(ax)["ok"]
    r = s.find(ax)
    k = ss[0].axis / np.linalg.norm(ss[0].axis)
    th = np.radians(8.0)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    R = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K
    p = ss[0].point
    M = r.m.copy(); M[:3, :3] = R @ M[:3, :3]; M[:3, 3] = R @ (M[:3, 3] - p) + p
    s.move(ax, m=M)
    v = s.verdict(ax)
    assert not v["ok"] and any("axle turned" in c.get("why", "") for c in v["misaligned"]), v
    # a seat search never offers the turned pose
    s.remove(ax)
    for st in s.seats("32073", color=0, to=[f"{beam}:{hole}"]):
        assert all(getattr(j, "spin", 0.0) <= 4.0 for j in getattr(st, "jobjs", []))


def test_round_plate_on_a_half_pins_stud_end_rests_on_the_collar():
    """42031 steps 15-19: a 1x1 round plate on a 4274's stud end. Its socket's mouth sits on the pin's collar,
    1 LDU short of the socket's bottom - a seat on no end-to-end offset, once refused as a collision."""
    import json
    import numpy as np
    from brickcad import mcp_server as m
    m.new_model("cap")
    s = m._sess()
    elbow = s.add("32013", 15, m=np.eye(4))
    hole = next(c.split()[0] for c in json.loads(m.connectors(elbow))["connectors"] if c.split()[1:3] == ["pin", "hole"])
    pin = json.loads(m.attach("4274", "Light_Bluish_Grey", onto=[elbow], to=[f"{elbow}:{hole}"]))["id"]
    r = json.loads(m.seats("6141", "Trans_Orange", onto=[pin]))
    assert r["n"] >= 1, r
    cap = json.loads(m.attach("6141", "Trans_Orange", onto=[pin], seat=0))
    assert cap["verdict"]["ok"] and pin in cap["verdict"]["joined"], cap


def test_stud_pushed_into_a_pin_hole_up_to_its_plate_holds():
    """42031 step 14: a 1x1 round plate as a lamp in an angle connector's pin hole. The counterbore leaves 2 of
    the stud's 4 LDU gripped; the plate's face on the hole's mouth is as far as it goes, and it holds there."""
    import json
    import numpy as np
    from brickcad import mcp_server as m
    m.new_model("lamp")
    s = m._sess()
    elbow = s.add("32013", 15, m=np.eye(4))
    r = json.loads(m.seats("30057", "Trans_Red", onto=[elbow]))
    assert r["n"] == 2, r                                            # one at each mouth
    ats = sorted(round(abs(x["at"][0]), 2) for x in r["seats"])
    assert ats == [10.0, 10.0], ats                                  # exactly on the mouths (the hole is 20 long)
    lamp = json.loads(m.attach("30057", "Trans_Red", onto=[elbow], seat=0))
    assert lamp["verdict"]["ok"] and lamp["verdict"]["pieces"] == 1, lamp
    # pulled 1 LDU out it no longer holds
    ref = s.find(lamp["id"])
    k = np.array(r["seats"][0]["at"], float)
    ref.m = ref.m.copy(); ref.m[:3, 3] += k / np.linalg.norm(k) * 1.0
    s._doc_cache = None
    assert s.verdict(lamp["id"])["joined"] == {}


def _joined(session, a, b):
    return b in session.verdict(a)["joined"]


@pytest.mark.skipif(not Path("corpus/omr/21051-1.mpd").exists(), reason="the OMR corpus is not here")
def test_flower_on_a_stem_holds_by_its_short_web(lib, analyzer):
    """21051: a 5-petal flower plate (24866) on a plant stem's thin rod (19119). The hole grips over a 2 LDU web
    only; the rod runs through it. Official placements must join."""
    s = Session.open("corpus/omr/21051-1.mpd", lib=lib, analyzer=analyzer)
    insts, owners = s._instances_of(s.main)
    rep = analyzer.check(insts, s.doc().scope, depth=False)
    from brickcad.ldraw import base_name
    assert not [k for k in rep.isolated if base_name(insts[k].part) == "24866.dat"]


def test_pins_join_art_canvases_through_their_side_holes():
    """31197: 16 x 16 canvas bricks (65803) are pinned edge to edge; the shadow data has no side holes (overlay)."""
    import json
    import numpy as np
    from brickcad import mcp_server as m
    m.new_model("canvas")
    s = m._sess()
    a = s.add("65803", 15, m=np.eye(4))
    holes = [c for c in json.loads(m.connectors(a))["connectors"] if c.split()[1:3] == ["pin", "hole"]]
    assert len(holes) == 44
    pin = json.loads(m.attach("2780", "Black", onto=[a], to=[f"{a}:{holes[0].split()[0]}"]))
    assert pin["verdict"]["ok"], pin


def test_a_hexagonal_plate_takes_a_stud_under_each_of_its_twelve():
    """64566 (plate 6 x 6 hexagonal with six spokes): the shadow data stepped two spokes' stud holes across the
    spoke, two holes stood between spokes and a plate under (34.64, ±20) joined to nothing (overlay)."""
    import numpy as np
    from brickcad import mcp_server as m
    m.new_model("hexagon")
    s = m._sess()
    s.add("64566", 15, m=np.eye(4))
    rows = s.connectors("64566")
    holes = sorted((round(r["at"][0], 1), round(r["at"][2], 1)) for r in rows if r["what"] == "stud hole")
    studs = sorted((round(r["at"][0], 1), round(r["at"][2], 1)) for r in rows if r["spec"] == "cyl:M R6x4")
    assert len(holes) == 12 and holes == studs
    for x, z in [(34.641, 20), (34.641, -20)]:
        s.add("3024", 4, at=[x, 8, z])
    assert s.check()["pieces"] == 1


def test_a_stud_under_a_part_with_no_hole_there_is_said():
    """2626 (boat base 6 x 6) on a 2625 bow plate a row off where the sets put it: a stud stands under its solid
    back row - 10 studs joined and "overlap 0.9 LDU" alone, and a harbour's boat base was left out. Now the
    collision says which stud has no hole over it; a row back (as the sets have it) it sits."""
    import json
    from brickcad import mcp_server as m
    m.new_model("bow")
    m.place_on_grid("2625", "Black", cell=[0, 0], to=[5, 6], level=0)
    off = json.loads(m.place_on_grid("2626", "Red", cell=[0, 0], to=[5, 5], level=1, dry_run=True))["would"]
    assert off["collide_with"] and "has no hole for it" in off["collide_with"][0]["why"], off
    placed = json.loads(m.place_on_grid("2626", "Red", cell=[0, 0], to=[5, 5], level=1))
    assert "stud at [30.0, -10.0, 50.0]" in placed["verdict"]["collisions"][0]["why"], placed
    assert any("has no hole for it" in h for h in json.loads(m.check())["hints"])
    m.undo()
    ok = json.loads(m.place_on_grid("2626", "Red", cell=[0, -1], to=[5, 4], level=1))["verdict"]
    assert ok["ok"] and ok["joined"]["p1"]["stud"] == 10, ok


def test_bogies_go_under_a_train_base_with_cutouts():
    """92339 (train base 6 x 28 with 6 holes and twin 2 x 2 cutouts) had no file in the shadow library: nothing
    joined it from below and a tram stood on fixed wheels. Its stud holes and pin holes (overlay)."""
    import json
    import numpy as np
    from brickcad import mcp_server as m
    m.new_model("tram")
    s = m._sess()
    base = s.add("92339", 0, m=np.eye(4))
    rows = s.connectors("92339")
    under = {(r["at"][0], r["at"][2]) for r in rows if r["what"] == "stud hole" and r["length"] == 4}
    assert under == {(r["at"][0], r["at"][2]) for r in rows if r["what"] == "stud"} and len(under) == 160
    wheels = json.loads(m.attach("2878c01", "Black", onto=[base], prefer=[-180, 30, 0]))["verdict"]
    assert wheels["ok"] and wheels["joined"][base] == {"stud": 6}, wheels
    m.undo()
    bogie = json.loads(m.attach("4092a", "Black", onto=[base], prefer=[-180, 20, 0]))
    assert bogie["verdict"]["ok"] and bogie["verdict"]["joined"][base] == {"pin": 1} and bogie["at"][1] > 8, bogie


def test_window_glass_sits_in_its_frame():
    """3855b glass in a 3853 frame: the frame's glass seat lacked the glass's snap group (overlay)."""
    import json
    import numpy as np
    from brickcad import mcp_server as m
    m.new_model("window")
    s = m._sess()
    frame = s.add("3853", 15, m=np.eye(4))
    r = json.loads(m.seats("3855b", "Trans_Clear", onto=[frame]))
    assert r["n"] >= 1, r


def test_a_model_drawn_a_hair_off_the_table_stands(lib, analyzer):
    """A car on its springs, drawn with its rear tyres 2.7 LDU off the floor (a quarter of a degree nose down):
    set down it rocks that much and stands on all four. It was "does not stand" - its centre of mass 274 LDU
    outside the two tyres that touch - and a thing review() says must be fixed, until settle(apply=True) had
    redrawn it. It is judged as it rests, and said; a model that falls further than a degree is not."""
    import math
    import numpy as np
    s = Session.open(FIX / "supercar_chassis.mpd", lib=lib, analyzer=analyzer)
    st = s.physics()["stability"]
    assert st["stands"] and "set_down" not in st and st["tip_margin_ldu"] == pytest.approx(225.4, abs=0.5)

    def tilt(deg):
        a = math.radians(deg)
        R = np.eye(4)
        R[1, 1] = R[2, 2] = math.cos(a)
        R[1, 2], R[2, 1] = -math.sin(a), math.sin(a)
        for ref in s.models[s.main].refs:
            ref.m = R @ ref.m
        s._doc_cache = None
        s._mech_cache = s._mech_cache_road = None
    tilt(0.25)
    st = s.physics()["stability"]
    assert st["stands"] and st["tip_margin_ldu"] == pytest.approx(225.4, abs=0.5)
    assert st["on_ground"] == ["p253", "p267", "p31", "p45"]
    down = st["set_down"]
    assert down["rocks_deg"] == pytest.approx(0.3, abs=0.06) and "settle(apply=True)" in down["what"]
    assert down["as_drawn"] == dict(stands=False, tip_margin_ldu=pytest.approx(-273.6, abs=0.5), on_ground=["p31", "p45"])
    # three degrees more: that is no drawing a hair off - as it lies, it does not stand
    tilt(3.0)
    st = s.physics()["stability"]
    assert st["stands"] is False and "set_down" not in st
