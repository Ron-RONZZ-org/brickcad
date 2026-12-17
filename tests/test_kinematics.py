"""Kinematics against known answers: gear ratios, a worm, a rack, bevels, a locked ring of gears, and two whole
models - a helicopter's crank, pistons and rotors, and a car's steering linkage with its end stops."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from brickcad.session import Session

FIX = Path(__file__).parent / "fixtures"


def _rot(axis, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array({"x": [[1, 0, 0], [0, c, -s], [0, s, c]], "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]],
                     "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[axis])


def _m(at, R=np.eye(3)):
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = R, at
    return m


def _row(d, part):
    return next(r for r in d["moves"] if part in r["parts"])


def test_two_stage_train(lib, analyzer):
    s = Session.open(FIX / "gear_2stage.ldr", lib=lib, analyzer=analyzer)
    m = s.mechanism()
    assert m["degrees_of_freedom"] == 1 and len(m["gear_meshes"]) == 2
    d = s.drive("p3", 360, collisions=False)
    assert _row(d, "p5")["ratio"] == "-1/3" and _row(d, "p8")["ratio"] == "1/9"
    assert _row(d, "p8")["turned"] == pytest.approx(40.0, abs=0.01)


def test_worm_turns_its_gear_one_tooth_a_turn(lib, analyzer):
    s = Session.new("worm", lib=lib, analyzer=analyzer)
    w = s.add("4716", 0, m=_m([0, 0, 0], _rot("y", 90)))       # the worm along x
    g = s.add("3648b", 7, m=_m([0, 40, 0]))                     # a 24-tooth gear, axis z, 40 LDU off
    m = s.mechanism()
    assert m["gear_meshes"][0]["kind"] == "worm" and m["degrees_of_freedom"] == 1
    assert set(m["assumed"]["parts"]) == {w, g}                 # nothing holds either shaft
    d = s.drive(w, 360, collisions=False)
    # a right-handed thread turning about +x carries the tooth it holds toward -x: the gear turns backwards
    assert _row(d, g)["ratio"] == "-1/24" and _row(d, g)["about"] == [0.0, 0.0, 1.0]


def test_rack_moves_one_tooth_per_tooth(lib, analyzer):
    s = Session.new("rack", lib=lib, analyzer=analyzer)
    rk = s.add("3743", 7, m=_m([0, 0, 0]))
    pn = s.add("3647", 0, m=_m([0, -14, 0]))                    # 8 teeth: pitch radius 10 above the pitch line
    d = s.drive(pn, 180, collisions=False)
    r = _row(d, rk)
    # the pinion sits above the rack (-y is up) and turns counter-clockwise about +z: its lowest tooth, and
    # the rack with it, go toward -x - one tooth of rack (7.854 LDU) for each of its eight teeth
    assert r["does"] == "slides" and r["along"] == [1.0, 0.0, 0.0]
    assert r["ldu_per_turn"] == pytest.approx(-8 * 2.5 * math.pi, abs=0.01)
    assert r["moved"] == pytest.approx(-31.42, abs=0.02) and d["reached"] and "rack_ends" not in d
    # ... as far as the rack has teeth: a whole turn would take a 1 x 4 rack 62.8 LDU, and its ten teeth end
    # 39 LDU from its middle - the drive ends where the pinion runs off them, and says so
    d = s.drive(pn, 360, collisions=False)
    assert not d["reached"] and 240 < d["done"] < 256 and "end of the teeth of the rack" in d["stopped"]["why"]
    assert _row(d, rk)["moved"] == pytest.approx(-43.8, abs=0.6) and d["rack_ends"][0]["teeth_left_ldu"] < 1.0
    back = s.drive(pn, -360, collisions=False)
    assert not back["reached"] and -256 < back["done"] < -240
    # two racks laid end to end are one run of teeth: a pinion over their joint is in mesh with both and
    # leaves neither (a slide table on two 1 x 4 racks was stopped after 7 LDU, "at the end of the teeth")
    s2 = Session.new("racks", lib=lib, analyzer=analyzer)
    r1 = s2.add("3743", 7, m=_m([0, 0, 0]))
    r2 = s2.add("3743", 7, m=_m([80, 0, 0]))
    s2.add("3020", 7, m=_m([40, 8, 10]))                            # a 2 x 4 plate under their joint: one body
    p2 = s2.add("3647", 0, m=_m([40, -14, 0]))
    for by in (360, -360):
        d = s2.drive(p2, by, collisions=False)
        assert d["reached"] and "rack_ends" not in d, d.get("stopped")
        assert abs(_row(d, r1)["moved"]) == pytest.approx(62.83, abs=0.05)
    far = s2.drive(p2, 720, collisions=False)                       # ... to the end of the second one
    assert not far["reached"] and "laid end to end" in far["stopped"]["why"] and "159 LDU" in far["stopped"]["why"]


def test_bevels_across(lib, analyzer):
    s = Session.new("bevel", lib=lib, analyzer=analyzer)
    a = s.add("32270", 0, m=_m([0, 0, 0]))
    b = s.add("32270", 0, m=_m([20, 0, 20], _rot("y", 90)))
    m = s.mechanism()
    assert m["gear_meshes"][0]["kind"] == "crossed"
    d = s.drive(a, 90, collisions=False)
    assert _row(d, b)["turned"] == pytest.approx(90.0, abs=0.01) and _row(d, b)["about"] == [1.0, 0.0, 0.0]


def test_ring_of_three_gears_is_locked_and_says_why(lib, analyzer):
    s = Session.new("ring", lib=lib, analyzer=analyzer)
    ids = [s.add("4019", 0, m=_m(p)) for p in ([0, 0, 0], [40, 0, 0], [20, 34.641, 0])]
    m = s.mechanism()
    assert m["degrees_of_freedom"] == 0 and all("still" in x for x in m["gear_meshes"])
    d = s.drive(ids[0], 90, collisions=False)
    assert "locked" in d and len([b for b in d["would_move_without"] if "gear_mesh" in b]) == 3


def test_gears_a_little_too_far_apart_are_named(lib, analyzer):
    s = Session.new("near", lib=lib, analyzer=analyzer)
    s.add("3647", 0, m=_m([0, 0, 0]))
    s.add("3648b", 0, m=_m([45, 0, 0]))
    m = s.mechanism()
    assert not m["gear_meshes"] and "5.0 LDU too far apart" in m["nearly_meshing"][0]["off"]


def test_helicopter_crank_pistons_and_rotors(lib, analyzer):
    """42057 as agents built it: the knob's shaft drives the crankshaft 5:3, the crank its two pistons (20 LDU
    of stroke each, half a turn apart) and, by bevels, the rotor mast; a second 5:3 step drives the tail."""
    s = Session.open(FIX / "heli_engine_rotor.mpd", lib=lib, analyzer=analyzer)
    m = s.mechanism()
    main = next(x for x in m["motions"] if x["drive"]["part"] == "p35")
    does = {r["parts"][0]: r for r in main["moves"]}
    assert does["p71"]["ratio"] == "-5/3" and does["p69"]["ratio"] == "25/9"
    assert does["p76"]["does"] == "slides" and does["p77"]["does"] == "slides"      # not "still" at dead centre
    assert not m.get("can_slide_out") and all("still" not in x for x in m["gear_meshes"])
    d = s.drive("p35", 360)
    assert d["done"] == 360.0 and "stopped" not in d and "collisions" not in d and "came_apart" not in d
    # the rotor's mast is upright: its turn is counted counter-clockwise seen from above (axes point up, +x, +z)
    assert _row(d, "p197")["turned"] == pytest.approx(600.0, abs=0.05) and _row(d, "p197")["about"] == [0.0, -1.0, 0.0]
    a, b = _row(d, "p76"), _row(d, "p77")
    assert a["along"] == b["along"] == [0.0, -1.0, 0.0]
    # 20 LDU of stroke each, one going down while the other comes up
    assert sorted([a["between"], b["between"]]) == [pytest.approx([-20.0, 0.0], abs=0.05), pytest.approx([0.0, 20.0], abs=0.05)]
    assert _row(d, "p72")["does"] == "moves"                                        # the connecting rod


def test_steering_linkage_to_its_stops_and_posed(lib, analyzer):
    """A car an agent designed: the roof knob's shaft turns both knuckles 1:1 through a tie rod, until the rod
    meets the crossbeam."""
    s = Session.open(FIX / "steer_car.mpd", lib=lib, analyzer=analyzer)
    m = s.mechanism()
    assert m["degrees_of_freedom"] == 5 and len(m["turns_freely"]) == 4             # the steering, and four wheels
    assert {(r["part"]) for r in m["turns_freely"]} == {"p29", "p35", "p32", "p38"}
    d = s.drive("p19", 60)
    assert d["stopped"]["by"] == [dict(a="p3", b="p14")] and 28.0 <= d["stopped"]["at"] <= 33.0
    assert _row(d, "p6")["turned"] == pytest.approx(d["done"], abs=0.05)
    assert _row(d, "p11")["turned"] == pytest.approx(d["done"], abs=0.05)
    assert _row(d, "p14")["does"] == "moves"
    back = s.drive("p19", -60)
    assert -33.0 <= back["stopped"]["at"] <= -28.0
    before = s.find("p6").m.copy()
    r = s.drive("p19", 20, apply=True)
    assert r["applied"] and r["moved"] == 16 and not np.allclose(s.find("p6").m, before)
    c = s.check()
    assert c["n_collisions"] == 0 and c["pieces"] == 1
    s.undo()
    assert np.allclose(s.find("p6").m, before)


def test_frame_and_pins_cannot_be_driven(lib, analyzer):
    s = Session.open(FIX / "steer_car.mpd", lib=lib, analyzer=analyzer)
    assert "part of the frame" in s.drive("p1", 30)["error"]


def test_tools_reply_and_draw(tmp_path, monkeypatch):
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "steer_car.mpd"))
    mech = json.loads(m.mechanism())
    assert mech["motions"][0]["drive"] == dict(part="p19", about="p3")
    r = json.loads(m.drive("p19", 25, picture=True))
    assert r["done"] == 25.0 and Path(r["picture"]).exists()
    assert "error" in json.loads(m.drive("nope", 10))


def test_gravity_on_a_beam_hanging_by_one_pin(lib, analyzer):
    """A beam 3 pinned by one end hole to a long beam, sticking out level: its weight turns it about the pin
    with mass x g x the 20 LDU from the pin to its middle; let go, it swings down and settles hanging."""
    from brickcad.physics import part_mass
    s = Session.new("pendulum", lib=lib, analyzer=analyzer)
    on_edge = _rot("z", 90)                                                   # a beam lies along z; its holes now along x
    long = s.add("32278", 71, m=_m([0, 0, 0], on_edge))                       # beam 15
    pin = s.add("2780", 0, m=_m([10, 0, 0]))                                   # through its middle hole, along x
    arm = s.add("32523", 4, m=_m([20, 0, 20], on_edge))                       # beam 3: its end hole on the pin
    assert s.check()["ok"]
    m = s.mechanism()
    row = next(r for r in m["turns_freely"] if r["part"] == arm)
    grams = part_mass(lib.flat("32523.dat"))
    want = grams * 1e-3 * 9.81 * 20 * 0.4            # N*mm: its middle is 20 LDU out along +z, and +y is down
    assert row["axis"] == [1.0, 0.0, 0.0] and row["on_a_friction_pin"]
    assert row["gravity_nmm"] == pytest.approx(-want, rel=0.05)                # turning about +x lifts it: gravity is against
    d = s.drive(arm, -180, collisions=False)
    assert "run on" in d["gravity"]["let_go"] and "settle near -90" in d["gravity"]["let_go"]
    assert "friction joint" in d["gravity"]["let_go"] and "N*mm here" in d["gravity"]["let_go"]    # said with its figure
    up = s.drive(arm, 90, collisions=False)                                   # lifting it: against its weight from the start
    assert "run back" in up["gravity"]["let_go"] and up["gravity"]["most_against_nmm"] == pytest.approx(want, rel=0.05)


def test_a_jib_swung_out_tips_its_base(lib, analyzer):
    """A beam 15 standing on a pin in a brick on a 4 x 4 plate: upright it stands; swung out, the model's
    centre of mass leaves the plate before the beam is level."""
    s = Session.new("jib", lib=lib, analyzer=analyzer)
    s.add("3031", 72, m=_m([0, 24, 0]))                                      # plate 4 x 4
    s.add("3700", 4, m=_m([0, 0, 10]))                                       # Technic brick 1 x 2 with hole, on it
    s.add("2780", 0, m=_m([0, 10, 20], _rot("y", 90)))                        # a pin through the hole
    arm = s.add("32278", 14, m=_m([0, -130, 30], _rot("x", 90)))              # beam 15 upright, its lowest hole on the pin
    c = s.check()
    assert c["ok"] and s.physics()["stability"]["stands"]
    d = s.drive(arm, 80)
    assert d["done"] == 80.0 and 20.0 <= d["tips_over"]["at"] <= 60.0
    assert "tips_over" not in s.drive(arm, 15)


def test_a_worm_is_not_driven_from_its_gear(lib, analyzer):
    s = Session.new("worm", lib=lib, analyzer=analyzer)
    w = s.add("4716", 0, m=_m([0, 0, 0], _rot("y", 90)))
    g = s.add("3648b", 7, m=_m([0, 40, 0]))
    assert "warning" not in s.drive(w, 90, collisions=False) and s.drive(w, 90, collisions=False)["reached"]
    held = s.drive(g, 10, collisions=False)                        # from the gear: it is what the worm is for
    assert "a worm holds it" in held["locked"] and held["held_by_worm"] == dict(worm=w, gear=g) and held["done"] == 0.0
    shown = s.drive(g, 10, collisions=False, through_worm=True)    # ... unless asked what it would do
    assert shown["reached"] and "a real worm does not allow" in shown["warning"]


def test_differential_of_an_official_set(lib, analyzer):
    """42039's rear axle: a 20-tooth pinion on the differential's 28-tooth ring. Both half shafts go round with
    the housing at 5/7; hold one, and the other goes twice as fast."""
    path = Path("corpus/omr/42039-1.mpd")
    if not path.exists():
        pytest.skip("the OMR corpus is not here")
    s = Session.open(path, lib=lib, analyzer=analyzer)
    d = s.drive("p6", 360, collisions=False)
    assert _row(d, "p7")["ratio"] == "5/7" and _row(d, "p11")["ratio"] == "5/7" and _row(d, "p10")["ratio"] == "5/7"
    d = s.drive("p6", 360, hold=["p10"], collisions=False)
    assert _row(d, "p7")["ratio"] == "5/7" and _row(d, "p11")["ratio"] == "10/7"
    assert not any("p10" in r["parts"] for r in d["moves"])


def test_one_part_assemblies_are_taken_apart(lib, analyzer):
    """LDraw gives a universal joint, a linear actuator and a shock absorber each as one part. For the analysis
    they are their sub-parts: a universal joint's ends turn on its centre's two axes; an actuator's piston
    slides as far as its extended file is from its contracted one; a shock absorber gives a stud."""
    from brickcad import motion
    uj = motion._assembly(lib, "61903.dat")
    assert sorted(n for n, _ in uj["children"]) == ["62519.dat", "62520.dat", "62520.dat"] and not uj["sliders"]
    la = motion._assembly(lib, "61927-f1.dat")
    (mov, sta, u, p, lo, hi), = la["sliders"]
    # (the bush its axle goes in is the lead screw: a piece of its own, not part of the body)
    assert (lo, hi) == (0.0, 100.0) and la["fixed"] == [[1, 2], [3, 4]] and la["screws"][0][:3] == (0, 3, 1)
    assert motion._assembly(lib, "3001.dat") is None and motion._assembly(lib, "32524.dat") is None
    path = Path("corpus/omr/42077-1.mpd")
    if not path.exists():
        pytest.skip("the OMR corpus is not here")
    s = Session.open(path, lib=lib, analyzer=analyzer)                       # a rally car on four shock absorbers
    d = s.drive("p1.p646.p41", 300, slide=True, collisions=False)             # push one in as far as it goes
    assert d["done"] == 20.0 and "end of its travel" in d["stopped"]["why"] and d["driver"]["axis"][1] < 0   # upward
    assert any(r["does"] == "swings" and r["between"][1] - r["between"][0] > 5 for r in d["moves"])   # its arm follows
    assert s.drive("p1.p646.p41", -300, slide=True, collisions=False)["done"] == 0.0                  # it is fully out


def test_flapping_bird_and_its_push_rod(lib, analyzer):
    """A hand-cranked bird an agent designed: crank, connecting rod, a push rod sliding in three plates, a yoke
    and two links to the wings. One turn is one flap. The connecting rod pushes the rod up to 14 degrees off
    its line and 46 LDU below its guides: by the friction estimate a quarter of the push goes into the guides,
    which is not remarked on. (It was "stiff" at 23 degrees while the angle was taken on the line between the
    rod's two joints, which sit a stud apart along their pins: see the automaton's rod.)"""
    s = Session.open(FIX / "flap_bird.mpd", lib=lib, analyzer=analyzer)
    assert s.mechanism()["degrees_of_freedom"] == 1
    d = s.drive("p26", 360)
    assert d["reached"] and "stopped" not in d and "came_apart" not in d
    wings = [r for r in d["moves"] if r["does"] == "swings" and "Wing" in r["what"]]
    assert len(wings) == 2 and all(abs(w["between"][1] - w["between"][0] - 59.4) < 0.5 for w in wings)
    assert all(abs(w["turned"]) < 0.5 for w in wings)                         # back where they began
    assert "transmission" not in d                                            # 13.8 degrees, factor 0.27
    assert d["gravity"]["most_against_nmm"] > 1.0                             # lifting the rod, yoke and wings


def test_clearance_along_a_motion(lib, analyzer):
    s = Session.open(FIX / "steer_car.mpd", lib=lib, analyzer=analyzer)
    c = s.drive("p19", 25, clearance=True)["clearance"]
    first = c["closest"][0]
    assert {first["a"], first["b"]} == {"p3", "p14"} and first["gap_ldu"] < 1.0   # the tie rod nears the crossbeam
    assert c["sliding_face_to_face"] > 5


def test_a_tappet_lifts_a_lever_and_lets_it_fall(lib, analyzer):
    """A crank arm with an axle stub in its end, and a beam hinged on a free pin lying across its path. As a
    stop: the stub meets the beam at 69 degrees. With contacts that push: the beam is lifted 34 degrees on its
    pin, and falls back level once the stub has passed - the crank goes all the way round."""
    s = Session.open(FIX / "tappet_lever.ldr", lib=lib, analyzer=analyzer)
    d = s.drive("p2", 360)
    assert not d["reached"] and d["stopped"]["by"] == [dict(a="p4", b="p6")] and 66 <= d["stopped"]["at"] <= 71
    d = s.drive("p2", 360, push=True)
    assert d["reached"] and "stopped" not in d
    p, = d["pushed"]
    assert p["parts"] == ["p6"] and p["pushed_by"] == ["p4"] and p["falls_back"] and p["ends_at"] == 0.0
    assert -38 <= p["swings"][0] <= -30 and p["swings"][1] == 0.0 and 68 <= p["from_"] <= 80


def test_gears_drawn_tooth_on_tooth_are_seated_by_turning_a_shaft(lib, analyzer):
    """Two 24-tooth gears three holes apart, each on an axle with an arm, both drawn at the same angle: their
    teeth stand tip to tip. mechanism() says so; mesh_teeth() turns one shaft - axle, gear and arm - by half a
    tooth, after which the teeth go between each other and the arms are no longer parallel (as when built)."""
    s = Session.open(FIX / "geared_arms.ldr", lib=lib, analyzer=analyzer)
    row, = s.mechanism()["gear_meshes"]
    assert row["teeth_as_drawn"] == "tooth on tooth" and "mesh_teeth()" in row["to_mesh"] and row["teeth"] == [24, 24]
    dry = s.mesh_teeth(dry_run=True)
    assert dry["turned"][0]["n"] == 3 and 6.5 <= abs(dry["turned"][0]["by_deg"]) <= 7.6 and "rev" not in dry
    assert s.mechanism()["gear_meshes"][0]["teeth_as_drawn"] == "tooth on tooth"          # a dry run changes nothing
    did = s.mesh_teeth()
    assert did["turned"][0]["turned"] == ["p5", "p6", "p7"] and did["were_meshed"] == 0
    assert s.mechanism()["gear_meshes"][0]["teeth_as_drawn"] == "between each other"
    c = s.check()
    assert c["ok"] and c["pieces"] == 1 and not c["collisions"]
    za, zb = s.find("p4").m[:3, 2], s.find("p7").m[:3, 2]                                 # the arms' long axes
    assert 6.5 <= math.degrees(math.acos(float(za @ zb))) <= 7.6
    assert s.mesh_teeth()["turned"] == []                                                 # and it is done
    d = s.drive("p5", 30)
    assert d["reached"] and {r["ratio"] for r in d["moves"] if r.get("ratio")} == {"1", "-1"}


def test_travel_gives_both_ends_at_once(lib, analyzer):
    """A steering's lock to lock with what ends it each way; a crank that goes round with the wings' extremes."""
    s = Session.open(FIX / "steer_car.mpd", lib=lib, analyzer=analyzer)
    part = s.mechanism()["motions"][0]["drive"]["part"]
    t = s.travel(part)
    lo, hi = t["range"]
    assert -36 <= lo <= -28 and 28 <= hi <= 36 and abs(t["sweep"] - (hi - lo)) < 0.01
    assert [e["way"] for e in t["ends"]] == ["-", "+"] and all(e["by"] for e in t["ends"])
    assert all(b["at_the_ends"][0] is not None and b["at_the_ends"][1] is not None for b in t["bodies"][:3])
    s = Session.open(FIX / "flap_bird.mpd", lib=lib, analyzer=analyzer)
    part = s.mechanism()["motions"][0]["drive"]["part"]
    t = s.travel(part)
    assert t["range"] == [None, None] and "free" in t["ends"][0] and "round" in t["range_means"]
    wings = [b for b in t["bodies"] if b["does"] == "swings"]
    assert len(wings) == 2 and all(55 <= b["goes_between"][1] - b["goes_between"][0] <= 125 for b in wings)
    assert s.check()["ok"]                                    # the model is left as it was


def test_the_gap_between_two_parts_is_followed_through_a_motion(lib, analyzer):
    """Two arms geared together: 2 LDU apart as drawn, 42 at their widest - read off one travel call."""
    s = Session.open(FIX / "geared_arms.ldr", lib=lib, analyzer=analyzer)
    assert s.gap("p4", "p7") == 2.0 and s.gap("p4", ["p7"]) == 2.0 and s.gap("p4", "p99") is None
    w, = s.travel("p5", watch=[["p4", "p7"]])["watched"]
    assert w["gap_now"] == dict(ldu=2.0, studs=0.1) and w["least"]["ldu"] == 2.0 and 40 <= w["most"]["ldu"] <= 44
    d = s.drive("p5", 90, watch=[["p4", "p7"]])
    assert d["watched"][0]["gap_at_start"]["ldu"] == 2.0 and d["watched"][0]["gap_at_end"]["ldu"] > 2.0
    # one part followed by itself (the water tower's nozzle, round 30: travel answered "'least'" and no range)
    t = s.travel("p5", watch=["p7"])
    w, = t["watched"]
    assert w["part"] == "p7" and {"at_low_end", "now", "at_high_end"} <= set(w)
    assert set(w["studs_above_the_ground"]) >= {"low_end", "now", "high_end", "most", "least"}


def test_where_the_next_gear_goes(lib, analyzer):
    """One 24-tooth gear on a beam of fifteen holes: an 8-tooth gear meshes two holes along, a 24 three, a 40
    four; 16 teeth want 50 LDU and find no hole. A place taken up is in mesh when built."""
    s = Session.open(FIX / "geared_arms.ldr", lib=lib, analyzer=analyzer)
    for rid in ("p5", "p6", "p7"):
        s.remove(rid)                                         # one gear left, on its axle through the beam
    got = s.gear_places("3647", "p3")
    assert got["places"] and all(p["mesh"] == "parallel 24:8" and "-3 per turn" in p["ratio"] for p in got["places"])
    zs = sorted(p["gear_centre"][2] for p in got["places"])
    assert zs == [-60.0, 20.0] and all(p.get("room") for p in got["places"])     # two holes either side of z = -20
    assert sorted(p["gear_centre"][2] for p in s.gear_places("3648b", "p3")["places"]) == [40.0]   # the beam ends at -60
    none = s.gear_places("94925", "p3")
    assert not none["places"] and none["needs"] == [dict(teeth=[24, 16], parallel_axles_apart=50.0)]
    assert "error" in s.gear_places("3001", "p3")
    # taken up the way the reply says: an axle through the hole, the gear slid to the place
    from brickcad import mcp_server as m
    m.open_model(str(FIX / "geared_arms.ldr"))
    for rid in ("p5", "p6", "p7"):
        m.remove_part(rid)
    p = next(x for x in json.loads(m.gear_places("3647", "p3"))["places"] if x["gear_centre"][2] == 20.0)
    assert "attach(" in p["how"] and p["on"][0].startswith("p1:c")
    axle = json.loads(m.attach("3705", "0", to=[p["on"][0]]))["id"]
    gear = json.loads(m.attach("3647", "71", onto=[axle], slide_to=p["at"]))
    assert gear["verdict"]["ok"] and gear["at"] == p["at"]
    mesh, = json.loads(m.mechanism())["gear_meshes"]
    assert {mesh["a"], mesh["b"]} == {"p3", gear["id"]} and mesh["teeth"] == [24, 8]


def test_where_a_rack_lies_against_a_gear():
    """A rack can lie on four sides of a gear; put at a place the tool names, it is in mesh."""
    from brickcad import mcp_server as m
    m.open_model(str(FIX / "geared_arms.ldr"))
    for rid in ("p5", "p6", "p7"):
        m.remove_part(rid)
    r = json.loads(m.gear_places("3743", "p3"))
    assert len(r["places"]) == 4 and {p["side"] for p in r["places"]} == {
        "on the gear's +x side", "on the gear's -x side", "on the gear's +z side", "on the gear's -z side"}
    p = next(x for x in r["places"] if x.get("room"))
    assert p["moves"].startswith("188.5 LDU per turn")                # 24 teeth: 2 pi 30
    rack = json.loads(m.add_part("3743", "71", at=p["at"], rot=p["rot"]))
    assert not rack["verdict"]["collisions"]
    assert any(x["kind"] == "rack" and {x["a"], x["b"]} == {"p3", rack["id"]} for x in json.loads(m.mechanism())["gear_meshes"])


def test_gears_on_a_worm_are_seated_too(lib, analyzer):
    """Two grippers agents designed. In one the two gears face each other across the worm: its thread is half a
    lead further along on the far side, so one gear stands tooth on crest and its jaw goes about half a tooth
    round when seated. In the other the designer staggered the gears a stud along the worm to cancel that: both
    are in the groove as drawn. The worm's shaft is the part to drive; its bushes hold it from sliding."""
    s = Session.open(FIX / "worm_gripper.mpd", lib=lib, analyzer=analyzer)
    m = s.mechanism()
    assert m["degrees_of_freedom"] == 1 and m["motions"][0]["drive"]["part"] == "p22"         # the knob's axle
    assert sorted(r["ratio"] for r in m["motions"][0]["moves"]) == ["-1/24", "1", "1/24"]
    rows = {r["b"]: r for r in m["gear_meshes"]}
    assert all(r["kind"] == "worm" and r["thread"].startswith("right-handed") for r in rows.values())
    assert sorted(r["teeth_as_drawn"] for r in rows.values()) == ["in the thread's groove", "tooth on the thread's crest"]
    did = s.mesh_teeth()
    turn, = did["turned"]
    assert turn["n"] == 3 and 6.0 <= abs(turn["by_deg"]) <= 8.5 and did["were_meshed"] == 1 and "new_collisions" not in did
    assert {r["teeth_as_drawn"] for r in s.mechanism()["gear_meshes"]} == {"in the thread's groove"}
    assert s.check()["ok"]
    s = Session.open(FIX / "worm_gripper_staggered.mpd", lib=lib, analyzer=analyzer)
    m = s.mechanism()
    assert m["degrees_of_freedom"] == 1 and {r["teeth_as_drawn"] for r in m["gear_meshes"]} == {"in the thread's groove"}
    assert s.mesh_teeth()["turned"] == []


def test_bevel_gears_are_seated_and_the_bridge_still_works(lib, analyzer):
    """A drawbridge an agent designed: crank -> two 12-tooth bevels -> worm -> 24-tooth gear on the deck's hinge.
    The bevels are drawn tooth on tooth; seating turns the crank's shaft half a tooth (15 degrees) and changes
    nothing else - the deck still travels 86 degrees and the worm still holds it."""
    s = Session.open(FIX / "drawbridge.mpd", lib=lib, analyzer=analyzer)
    rows = {r["kind"]: r for r in s.mechanism()["gear_meshes"]}
    assert rows["crossed"]["teeth_as_drawn"] == "tooth on tooth" and rows["worm"]["teeth_as_drawn"] == "in the thread's groove"
    did = s.mesh_teeth()
    turn, = did["turned"]
    assert abs(abs(turn["by_deg"]) - 15.0) < 0.5 and "p104" in turn["turned"] and "new_collisions" not in did
    assert {r["teeth_as_drawn"] for r in s.mechanism()["gear_meshes"]} == {"between each other", "in the thread's groove"}
    assert s.check()["ok"]
    t = s.travel("p100")
    deck = next(b for b in t["bodies"] if "p84" in b["parts"])
    assert 84 <= abs(deck["at_the_ends"][0] - deck["at_the_ends"][1]) <= 88 and deck["ratio"] == "1/24"
    assert "a worm holds it" in s.drive("p84", -20)["locked"]


def test_a_planet_gear_spins_as_it_is_carried_round(lib, analyzer):
    """A fixed 24-tooth sun, an arm turning about it, an 8-tooth planet on the arm: one turn of the arm spins the
    planet four times (1 + 24/8) - counted through, though it ends up as it began."""
    s = Session.open(FIX / "planet_gear.ldr", lib=lib, analyzer=analyzer)
    assert s.mechanism()["frame"]["has"][0] == "p1"                    # what stands on the table, not the arm
    d = s.drive("p4", 360)
    assert _row(s.drive("p4", 360, ground="p1"), "p6")["ratio"] == "4"  # the same with the ground named
    planet = _row(d, "p6")
    assert d["reached"] and planet["does"] == "moves" and planet["turned"] == pytest.approx(1440.0, abs=0.5)
    assert planet["ratio"] == "4" and planet["while"] == "its centre is carried round" and planet["centre_moved"] == pytest.approx(80.0, abs=0.5)


def test_a_carousel_seats_its_planets_through_their_linkages_and_tells_each_pole_s_stroke(lib, analyzer):
    """A carousel an agent designed: crank -> worm -> platform at 1/24; two bevels on the platform roll round a
    fixed ring and, by crank and rod, push two poles up and down. One bevel is drawn half a tooth out. Its
    shaft also carries the crank with its rod, so it cannot be turned alone: seating turns it on its bearing
    with crank, rod and pole following. Then each pole's row says how far it slides in its guide."""
    s = Session.open(FIX / "carousel_unseated.mpd", lib=lib, analyzer=analyzer)
    m = s.mechanism()
    assert m["degrees_of_freedom"] == 1 and m["frame"]["parts"] == 29            # the base on the table, not the platform
    assert sorted(r["teeth_as_drawn"] for r in m["gear_meshes"]) == ["between each other", "in the thread's groove", "tooth on tooth"]
    dry = s.mesh_teeth(dry_run=True)
    assert dry["turned"] and "rev" not in dry
    assert any(r.get("teeth_as_drawn") == "tooth on tooth" for r in s.mechanism()["gear_meshes"])    # nothing changed
    did = s.mesh_teeth()
    row, = did["turned"]
    assert abs(abs(row["by_deg"]) - 15.0) < 0.5 and row["n"] >= 15 and "following" in row["how"]
    assert "still_tooth_on_tooth" not in did and "new_collisions" not in did
    assert not any(r.get("teeth_as_drawn") == "tooth on tooth" for r in s.mechanism()["gear_meshes"])
    assert s.check()["ok"]
    d = s.drive("p33", 1728)                                                       # 4.8 turns: one rise and fall
    assert d["reached"] and "stopped" not in d
    poles = [r for r in d["moves"] if r.get("slides_in")]
    assert len(poles) == 2 and all(r["does"] == "moves" and 38.0 <= r["slides_in"]["travel"] <= 41.0 for r in poles)
    assert all(r["slides_in"]["along"] == [0.0, -1.0, 0.0] and r["slides_in"]["against"] for r in poles)


def test_a_bare_parallelogram_is_called_one_and_a_stiff_slider_says_what_would_mend_it(lib, analyzer):
    """Four beams on four pins: one motion, named for what it is. A half-built automaton's pole, in one guide
    far above the push: the factor, and what would bring it down - the push between the guides, guides further
    apart, or a longer link. (The bird's push rod, with 52 LDU of guides, is no longer called stiff: 0.27.)"""
    s = Session.open(FIX / "parallelogram.ldr", lib=lib, analyzer=analyzer)
    m = s.mechanism()
    mo, = m["motions"]
    assert m["degrees_of_freedom"] == 1 and mo["looks_like"].startswith("a four-bar on 4 pin joints")
    s = Session.open(FIX / "flap_bird.mpd", lib=lib, analyzer=analyzer)
    assert "looks_like" not in s.mechanism()["motions"][0]                       # a crank, a rod and a slider: no bare loop
    s = Session.open(FIX / "automaton_one_guide.mpd", lib=lib, analyzer=analyzer)
    t, = s.drive(s.mechanism()["motions"][0]["drive"]["part"], 360)["transmission"]
    fix = t["to_mend"]
    assert 1.3 <= t["jam_factor"] <= 1.45 and fix["with_the_push_between_the_guides"] < 0.3
    assert 120 <= fix["or_guides_at_least_ldu_apart"] <= 140 and fix["now"]["guides_ldu_apart"] == 20.0
    assert fix["or_link_at_least_ldu_long"] > fix["now"]["link_ldu"] == 40.0


def test_a_gear_on_a_rack_is_seated_by_turning_the_gear():
    """A rack laid against a 24-tooth gear where the tool says is in mesh, teeth between teeth. Shifted half a
    tooth along its run it stands tooth on tooth: the report offers the gear's turn or the rack's shift, and
    seating turns the gear's shaft (a rack is never turned)."""
    from brickcad import mcp_server as m
    m.open_model(str(FIX / "geared_arms.ldr"))
    for rid in ("p5", "p6", "p7"):
        m.remove_part(rid)
    p = next(x for x in json.loads(m.gear_places("3743", "p3"))["places"] if x.get("room"))
    rack = json.loads(m.add_part("3743", "71", at=p["at"], rot=p["rot"]))["id"]
    row, = json.loads(m.mechanism())["gear_meshes"]
    assert row["kind"] == "rack" and row["teeth_as_drawn"] == "between each other"
    along = np.array(p["runs_along"], float)
    m.move_part(rack, by=[float(v) for v in along * 3.93])                    # half a tooth: 7.854 / 2
    row, = json.loads(m.mechanism())["gear_meshes"]
    assert row["teeth_as_drawn"] == "tooth on tooth" and "shift the rack" in row["to_mesh"]
    did = json.loads(m.mesh_teeth())
    turn, = did["turned"]
    assert "p3" in turn["turned"] and rack not in turn["turned"] and 6.5 <= abs(turn["by_deg"]) <= 8.0
    assert json.loads(m.mechanism())["gear_meshes"][0]["teeth_as_drawn"] == "between each other"


def test_two_jaws_out_of_mirror_by_half_a_tooth(lib, analyzer):
    """Jaws geared across one worm: mirror images as drawn; seated, one has turned 6.9 degrees - measured against
    the mirror between their two pivots. With the gears staggered a stud along the worm they stay mirrored."""
    s = Session.open(FIX / "worm_gripper.mpd", lib=lib, analyzer=analyzer)
    assert s.mirrored(["p31"], ["p34"])["mirrored"]
    s.mesh_teeth()
    m_ = s.mirrored(["p31"], ["p34"], across=["p29", "p32"])
    assert not m_["mirrored"] and 6.3 <= m_["off_by_deg"] <= 7.5 and abs(m_["about"][1]) > 0.99
    assert 0.5 < s.mirrored(["p31"], ["p34"])["off_by_deg"] < m_["off_by_deg"]      # the two alone show less of it
    s = Session.open(FIX / "worm_gripper_staggered.mpd", lib=lib, analyzer=analyzer)
    s.mesh_teeth()
    assert s.mirrored(["p25"], ["p26"])["mirrored"]


def test_a_linear_actuator_is_a_screw(lib, analyzer):
    """A lever raised by a small linear actuator put in as its three pieces (body, piston, input), a 3-4-5
    triangle to start with. Turning the input sends the piston out 3 LDU a turn and the lever follows by the
    triangle's law of cosines; the other way it is at its end; pushing the lever moves nothing - a lead screw
    holds its load. The input sits in the body (one piece, not a loose part)."""
    s = Session.open(FIX / "actuator_arm.ldr", lib=lib, analyzer=analyzer)
    rep = s.check()
    assert rep["pieces"] == 1 and rep["n_collisions"] == 0
    m = s.mechanism()
    a, = m["actuators"]["actuators"]
    assert m["degrees_of_freedom"] == 1 and (a["input"], a["body"], a["piston"]) == ("p7", "p5", "p6")
    assert (a["ldu_per_turn"], a["out_now_ldu"], a["stroke_ldu"], a["turns_to_full_out"]) == (3.0, 0.0, 60.0, 20.0)
    d = s.drive("p7", -3600)                                                  # ten turns, the way that sends it out
    t = d["through_actuator"]
    assert d["reached"] and t["input_turned_turns"] == 10.0 and t["piston_out_ldu"] == [0.0, 30.0]
    arm = next(r for r in d["moves"] if r["parts"] == ["p9"])
    want = math.degrees(math.acos((2 * 100.0 ** 2 - 150.0 ** 2) / (2 * 100.0 ** 2)) - math.acos((2 * 100.0 ** 2 - 120.0 ** 2) / (2 * 100.0 ** 2)))
    assert arm["does"] == "swings" and abs(abs(arm["turned"]) - want) < 0.1 and abs(want - 23.44) < 0.01
    piston = next(r for r in d["moves"] if "p6" in r["parts"])
    assert piston["slides_in"]["against"] == "p5" and piston["slides_in"]["piston_out_ldu"] == [0.0, 30.0]
    assert "it stays: the screw of the actuator" in d.get("gravity", {}).get("let_go", "it stays: the screw of the actuator") 
    back = s.drive("p7", 3600)                                                # it is fully in already
    assert not back["reached"] and abs(back["done"]) < 10 and "end of its travel" in back["stopped"]["why"]
    held = s.drive("p9", 20)                                                  # push the lever: the screw holds it
    assert held["done"] == 0.0 and held["held_by_actuator"] == dict(input="p7", piston="p6", body="p5")
    thru = s.drive("p9", -20, through_worm=True)                              # (where it would go if it could)
    assert thru["done"] == -20.0 and "back against its screw" in thru["warning"]
    tr = s.travel("p7")
    assert abs(tr["sweep"] - 7200.0) < 15 and all("end of its travel" in e["why"] for e in tr["ends"])
    lever = next(b for b in tr["bodies"] if b["parts"] == ["p9"])
    assert abs(abs(lever["goes_between"][1] - lever["goes_between"][0]) - 54.58) < 0.2    # to 180 LDU: 128.32 - 73.74
    # LDraw's one-part actuator: the same three pieces inside
    one = Session.new("la", lib=lib, analyzer=analyzer)
    one.add("61927-f1.dat", 71, at=[0, 0, 0])
    m1 = one.mechanism()
    a1, = m1["actuators"]["actuators"]
    assert m1["degrees_of_freedom"] == 1 and (a1["ldu_per_turn"], a1["stroke_ldu"]) == (3.75, 100.0)
    assert one.check()["pieces"] == 1


def test_an_official_dump_truck_is_raised_by_its_actuator(lib, analyzer):
    """42023's dump bed: a knob, two gears, a small linear actuator. One turn of the knob raises the bed; the
    bed pushed by hand is held by the screw."""
    path = Path("corpus/omr/42023-1_Dump-Truck.mpd")
    if not path.exists():
        pytest.skip("the OMR corpus is not here")
    s = Session.open(path, lib=lib, analyzer=analyzer)
    m = s.mechanism()
    a, = m["actuators"]["actuators"]
    assert a["ldu_per_turn"] == 3.0 and 0 < a["out_now_ldu"] < a["stroke_ldu"] == 60.0
    d = s.drive("p143.p326", -360, collisions=False)                           # the knob
    bed = max((r for r in d["moves"] if r["does"] == "swings"), key=lambda r: r["n"])
    assert d["reached"] and bed["n"] >= 40 and abs(bed["turned"]) > 5 and d["through_actuator"]["input"] == a["input"]
    assert d["through_actuator"]["piston_went_ldu"] == pytest.approx(5.1, abs=0.11)
    # The other way the bed comes down - as far as the triangle lets it: the piston's eye stands 20 LDU off the
    # line from the actuator's hinge to the bed's and 82.5 from the bed's, so after 14 degrees the three lie in
    # one line and the actuator is as short as it can be, 3.9 LDU shorter than drawn. (A whole turn "reached":
    # where the joints no longer met, the screw was slipped in its nut by what they lacked - the pull back onto
    # the joints took the gears' and the screws' rows for wishes - and the bed was shown at an angle it cannot
    # have. And the piston's travel, added up from the screw's rate along the frames, was 3.8, 3.9 or 4.1 LDU
    # for that one end; it is read off the pose.)
    down = s.drive("p143.p326", 360, collisions=False)
    low = max((r for r in down["moves"] if r["does"] == "swings"), key=lambda r: r["n"])
    assert not down["reached"] and down["done"] == pytest.approx(271.4, abs=0.4) and "stretch" in down["stopped"]["why"]
    assert low["turned"] == pytest.approx(14.0, abs=0.3) and down["through_actuator"]["piston_went_ldu"] == -3.9
    # ... and the reply names the joints that come off a little way further on: the triangle's - the actuator's
    # two ends and what carries them (it said "its parts would have to stretch", and no part)
    off = down["stopped"]["would_stretch"]
    assert {"p142.p253.p259", "p142.p253.p258"} <= {p for r in off for p in r["joint"]}
    assert all(r["at_the_stop"] < 0.001 and 0.002 <= r["off_by"] < 0.3 for r in off) and len(off) <= 4
    # ... and all the way up it is the piston's own stroke that ends it, at the turns mechanism() gives
    up = s.drive("p143.p326", -6000, collisions=False)
    assert "end of its travel (60 LDU" in up["stopped"]["why"] and up["through_actuator"]["piston_out_ldu"] == [21.5, 60.0]
    assert up["through_actuator"]["input_turned_turns"] == pytest.approx(a["turns_to_full_out"], abs=0.06)
    held = s.drive(bed["parts"][0], 10)
    assert held["done"] == 0.0 and held["held_by_actuator"]["piston"] == a["piston"]


def test_a_vehicle_stands_on_its_wheels(lib, analyzer):
    """A dump truck an agent designed, its cab taken off: the bed now has more parts than the chassis under it,
    but the chassis is what the wheels turn on, and so what stands still when the crank is turned."""
    s = Session.open(FIX / "dump_truck.mpd", lib=lib, analyzer=analyzer)
    for rid in ["p101"] + [f"p{k}" for k in range(104, 135)]:
        s.remove(rid)
    m = s.mechanism()
    assert m["frame"]["parts"] == 38 and "p1" in m["frame"]["has"]            # the chassis rail, not the 44-part bed
    t = s.travel("p28")                                                        # the worm's shaft, cranked
    bed = max(t["bodies"], key=lambda b: b["n"])
    assert bed["n"] == 44 and bed["does"] in ("turns", "swings") and "the worm" in t["gravity"]["let_go"]
    ends = [e for e in bed["at_the_ends"] if e is not None]
    assert 80 <= abs(ends[-1] - ends[0]) <= 90                                # the bed's own swing: 87 degrees


def test_what_hangs_stays_plumb(lib, analyzer):
    """The dump truck's tailgate on friction pins is carried shut as the bed tips. On plain pins it hangs: as the
    bed goes up 60 degrees the gate stays plumb - 60 degrees open against the bed - by its weight, not by the
    lag of its inertia (which had swung it into the bed's floor and stopped the crank at once). Coming down it
    closes; the bed's whole travel is longer without the shut gate to meet the tail lights."""
    s = Session.open(FIX / "dump_truck.mpd", lib=lib, analyzer=analyzer)
    d = s.drive("p28", 1440)                                                  # four turns of the worm's shaft
    assert d["reached"] and "hangs" not in d                                  # friction pins: it stays as it is put
    for r in s.models[s.main].refs:
        if r.id in ("p85", "p86"):
            r.name = "3673.dat"                                               # the two pins, without friction
    s._doc_cache = None
    s._mech_cache = None
    d = s.drive("p28", 1440)
    bed = max(d["moves"], key=lambda r: r["n"])
    gate, = d["hangs"]
    assert d["reached"] and bed["n"] == 44 and abs(bed["turned"] - 60.0) < 0.5
    assert gate["n"] == 7 and abs(gate["ends_at"] + 60.0) < 1.5 and gate["off_plumb_deg"] < 1.0
    assert "rests_against" not in gate and all(set(r["parts"]).isdisjoint(gate["parts"]) for r in d["moves"])
    t = s.travel("p28")
    assert t["range"][0] == 0.0 and t["range"][1] > 2500 and t["hangs"][0]["swings"][0] < -100


def test_a_gear_locked_in_a_platform_is_seated_by_turning_the_platform(lib, analyzer):
    """A carousel an agent designed: a worm on the 24-tooth end of a differential housing that turns on a fixed
    axle, and a 16-tooth gear fixed in the platform, in mesh with the housing's 16-tooth end, locks the two
    together. With the platform a few degrees round, that pair stands tooth on tooth - its phase is read from
    the small ring's own tips, not from the housing beside it - and seating turns the platform on its axle when
    the worm and the housing are to stay as drawn (the gear has no bearing of its own)."""
    from brickcad import motion
    s = Session.open(FIX / "carousel_locked_hub.mpd", lib=lib, analyzer=analyzer)
    m0 = s.mechanism()
    rows = {(x["a"], x["b"]): x for x in m0["gear_meshes"]}
    assert rows[("p5", "p22")]["teeth"] == [16, 16] and rows[("p5", "p22")]["teeth_as_drawn"] == "between each other"
    poles = [r for mo in m0["motions"] for r in mo["moves"] if r.get("slides_in")]
    assert len(poles) == 4 and all("travel()" in r["slides_in"]["stroke"] for r in poles)   # which slide, not yet how far
    mech, insts, owners, rep, mname = motion.build(s, None)
    b = mech.body_of(motion._index(owners, "p22"))
    a = math.radians(7.0)
    R = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    assert motion.pose(s, mech, insts, owners, mname, {b: (R, np.zeros(3))})["applied"]
    s._mech_cache = None
    rows = {(x["a"], x["b"]): x for x in s.mechanism()["gear_meshes"]}
    assert rows[("p5", "p22")]["teeth_as_drawn"] == "tooth on tooth"
    got = s.mesh_teeth(keep=["p12", "p5"])
    turn, = got["turned"]
    assert "no bearing of its own" in turn["how"] and turn["n"] > 40 and "p5" not in turn["turned"] and "p12" not in turn["turned"]
    assert "still_tooth_on_tooth" not in got
    assert all(x.get("teeth_as_drawn") in ("between each other", "in the thread's groove") for x in s.mechanism()["gear_meshes"])


def test_a_still_gear_pair_names_what_holds_it(lib, analyzer):
    """A carousel's crank an agent built stood still: the pin of its handle went down into the plate under the
    crank arm, so the crank's axle in its hole and that pin held it to the frame on two lines at once, and
    mechanism() said only "neither can turn as the model stands". It names the joints now - the pin by its
    id - as drive() of the crank does with "part of the frame"; with the pin out the crank turns. A gear on
    an axle in a cross hole is fixed to the frame by the chain of fixed joints, the axle's among them
    (round 33)."""
    s = Session.open(FIX / "crank_pinned_to_its_frame.ldr", lib=lib, analyzer=analyzer)
    row, = s.mechanism()["gear_meshes"]
    held = row["held_by"]
    assert row["still"] and held["part"] == "p4"
    join, = held["joins"]
    assert sorted(tuple(x["parts"]) for x in join["lines"]) == [("p1", "p6"), ("p2", "p1")]
    assert next(x for x in join["lines"] if x.get("by"))["by"] == ["p7"] and "p7 joins p1 to p6" in held["what"]
    d = s.drive("p6", 30)
    assert "part of the frame" in d["error"] and d["held_by"]["joins"] == held["joins"]
    assert "held_by" not in s.drive("p1", 30)                     # (the frame itself: nothing to say)
    s.remove("p7")
    s._mech_cache = None
    m1 = s.mechanism()
    assert m1["motions"] and "still" not in m1["gear_meshes"][0] and "held_by" not in m1["gear_meshes"][0]
    s = Session.open(FIX / "gear_on_an_axle_in_a_cross_hole.ldr", lib=lib, analyzer=analyzer)
    row, = s.mechanism()["gear_meshes"]
    assert row["held_by"]["fixed_by"] == [dict(parts=["p6", "p4"], joint="axle"), dict(parts=["p4", "p2"], joint="axle"),
                                          dict(parts=["p2", "p1"], joint="stud")]
    assert "cross hole" in row["held_by"]["what"]


def test_a_clock_with_two_loose_pieces_on_its_hand_shaft(lib, analyzer):
    """A clock an agent designed: knob and minute hand on one axle, four pairs of gears to a hollow hour shaft,
    twelve to one. The hour hand's two halves sit loose on the minute axle between the hour tube and the
    minute hand: held both ways, they are no freedom of the mechanism, and nothing pushes a dead point. A drive
    that is given no time says so and returns."""
    s = Session.open(FIX / "clock.mpd", lib=lib, analyzer=analyzer)
    m = s.mechanism()
    assert m["degrees_of_freedom"] == 1 and "can_slide_out" not in m
    d = s.drive("p46", 360)                                                   # the hour tube, once round
    by = {tuple(r["parts"][:1]): r for r in d["moves"]}
    assert d["reached"] and "transmission" not in d
    minute = next(r for r in d["moves"] if "p47" in r["parts"])
    assert abs(minute["turned"] - 4320.0) < 0.5 and minute["ratio"] == "12"
    late = s.drive("p47", 4320, budget=0.001)
    assert not late["reached"] and "seconds allowed" in late["stopped"]["why"]


def test_a_one_part_actuator_is_driven_and_taken_apart_when_posed(lib, analyzer):
    """The same lever with LDraw's one-part actuator ("92693c01-f1": body, input and piston in one file). Turning
    "it" turns its input; its travel is the whole stroke; a pose kept with it part of the way out puts its
    three pieces into the model in its place - and the model so saved is the same mechanism, ten turns on."""
    s = Session.open(FIX / "actuator_arm_one_part.ldr", lib=lib, analyzer=analyzer)
    a, = s.mechanism()["actuators"]["actuators"]
    assert a["actuator"] == "p5" and a["stroke_ldu"] == 60.0 and "input" not in a
    d = s.drive("p5", -3600)
    arm = next(r for r in d["moves"] if r["parts"] == ["p7"])
    assert d["reached"] and d["through_actuator"]["piston_out_ldu"] == [0.0, 30.0] and abs(abs(arm["turned"]) - 23.44) < 0.1
    assert abs(s.travel("p5")["sweep"] - 7200.0) < 15
    kept = s.drive("p5", -3600, apply=True)
    new = kept["taken_apart"]["parts"]["p5"]
    names = [s.find(i).name for i in new]
    assert kept["applied"] and names == ["92693c01.dat", "92695.dat", "92696.dat"]
    chk = s.check()
    assert chk["pieces"] == 1 and chk["n_collisions"] == 0
    a2, = s.mechanism()["actuators"]["actuators"]
    assert a2["piston"] == new[2] and a2["out_now_ldu"] == 30.0 and a2["turns_to_full_out"] == 10.0
    s.undo()
    assert s.find("p5").name == "92693c01-f1.dat"


def test_a_block_in_a_trough_is_a_slider_held_by_faces(lib, analyzer):
    """A 2 x 2 brick lying on tiles between two walls with a stop at each end: joined to nothing, yet not simply
    loose - it rests on the tiles, the walls keep it to a line, it runs 80 LDU from stop to stop, and nothing
    holds it down. With one stop taken away it runs out of its guide that way."""
    s = Session.open(FIX / "block_in_a_trough.ldr", lib=lib, analyzer=analyzer)
    row, = s.mechanism()["lies_loose"]["pieces"]
    assert row["parts"] == ["p9"] and row["rests_on"] == ["p4"] and row["slides_along"] == "x"
    assert abs(row["travel_ldu"] - 80.0) < 1.5 and "from p7 to p8" in row["verdict"] and "lifts out" in row["verdict"]
    assert abs(row["free_ldu"]["+x"] - 60.0) < 1.0 and abs(row["free_ldu"]["-x"] - 20.0) < 1.0 and row["free_ldu"]["up"] is None
    s.remove("p7")
    row, = s.mechanism()["lies_loose"]["pieces"]
    assert "travel_ldu" not in row and row["free_ldu"]["-x"] is None and "runs out of its guide" in row["verdict"]


def test_a_crane_an_agent_built_with_a_one_part_actuator(lib, analyzer):
    """A small truck crane: a crank, two bevel gears, LDraw's one-part small actuator under a boom of two long
    beams, and a hook on a free axle through both. The input's travel is the actuator's whole stroke, the boom
    rises 52 degrees and is held by the screw; the hook - carried by two beams that are bodies of their own -
    hangs plumb all the way, 17 degrees from how it was drawn; and the crane stands throughout.
    The two bevels are on back to front, both of them (each has its teeth on one face, turned away from the
    other's axle): the crank turns nothing but itself, and mechanism() says so. When this crane was built the
    mesh test took teeth that reached into each other's space for a mesh, and the run was scored "the crank
    raises the boom"; so the actuator is driven at its own input gear here."""
    s = Session.open(FIX / "crane_actuator.mpd", lib=lib, analyzer=analyzer)
    mech = s.mechanism()
    a, = mech["actuators"]["actuators"]
    assert a["actuator"] == "p14" and a["stroke_ldu"] == 60.0
    assert mech["gear_meshes"] == [] and "turn it round" in mech["nearly_meshing"][0]["off"]
    assert {mech["nearly_meshing"][0]["a"], mech["nearly_meshing"][0]["b"]} == {"p15", "p16"}
    crank = s.drive("p13", 360)
    assert crank["reached"] and [r["parts"] for r in crank["moves"]] == [["p13", "p15", "p17", "p18"]]   # itself only
    up = s.drive("p16", -7300)                                                # the input, to the end of the stroke
    boom = next(r for r in up["moves"] if r["parts"] == ["p64"])
    assert "end of its travel" in up["stopped"]["why"] and abs(abs(up["done"]) - 7187) < 40
    assert boom["does"] == "swings" and abs(abs(boom["turned"]) - 51.7) < 0.5
    hook, = up["hangs"]
    assert hook["parts"] == ["p67", "p68", "p69"] and hook["off_plumb_deg"] < 1.0 and "rests_against" not in hook
    assert abs(hook["swings"][0] + 17.0) < 1.5 and "17 deg" in hook["at_the_start"]
    assert abs((hook["swings"][1] - hook["swings"][0]) - 51.7) < 2.0          # it gives back what the boom turns
    assert up["stands"]["all_the_way"] and abs(up["stands"]["tip_margin_at_the_end_ldu"] - 82.5) < 1.0
    held = s.drive("p64", -10)
    assert held["done"] == 0.0 and held["held_by_actuator"]["piston"] == "p14"
    # its fifteen steps do not quite stand: the boom's two beams and the long pin through them and the
    # actuator's eye go in between the tower's cheeks - with both cheeks there, no straight push gets them in.
    # (The pin's collar goes through no hole, and the cheeks leave the beams no way on along it.) They are
    # put in before the second cheek; the steps planned for that can be built
    chk = s.assembly_check()
    assert chk["in_that_order"] is False and chk["can_be_put_together"] is True
    late = {x["part"]: x["goes_in_if"] for x in chk["out_of_order"]["parts"]}
    assert set(late) == {"p64", "p65", "p66"} and set(late.values()) == {"it is put in before p30 (step 7)"}
    plan = s.plan_steps()
    assert plan["changed"] > 0 and s.assembly_check()["in_that_order"] is True


def test_a_ferris_wheel_whose_cabins_hang(lib, analyzer):
    """A hand-cranked wheel an agent designed: an 8-tooth gear on the crank, a 40-tooth hub, four cabins each on
    two plain pins between the spokes. Five turns of the crank take the wheel once round, and every cabin
    stays plumb all the way, touching nothing: it swings a whole turn against the wheel that carries it. Posed
    by hand the cabins are carried tilted, and let_hang() brings them to rest."""
    s = Session.open(FIX / "ferris_wheel.mpd", lib=lib, analyzer=analyzer)
    d = s.drive("p81", 1800)
    wheel = max((r for r in d["moves"] if r["does"] == "turns"), key=lambda r: r["n"])
    assert d["reached"] and "stopped" not in d and abs(abs(wheel["turned"]) - 360.0) < 0.5 and wheel["ratio"] == "-1/5"
    assert len(d["hangs"]) == 4
    for cabin in d["hangs"]:
        assert cabin["off_plumb_deg"] < 1.0 and "rests_against" not in cabin and "rested_against_something_until" not in cabin
        assert abs(cabin["swings"][1] - cabin["swings"][0] - 360.0) < 3.0
    assert not any(set(r["parts"]) & set(c["parts"]) for r in d["moves"] for c in d["hangs"])
    assert s.let_hang(apply=False)["note"].startswith("everything that hangs")
    s.turn("p40", "p29", 30.0)                                                # the wheel, by hand: cabins carried
    back = s.let_hang()
    assert back["applied"] and len(back["hangs"]) == 4 and all(abs(abs(x["swung_deg"]) - 30.0) < 1.0 for x in back["hangs"])
    chk = s.check()
    assert chk["pieces"] == 1 and chk["n_collisions"] == 0


def test_a_gear_shaft_in_one_hole_and_axles_a_little_close(lib, analyzer):
    """The clock an agent designed: its third shaft turns in one hole of the middle wall with its 16-tooth gear
    half a stud beyond it - the designer's own caveat, now the tool's; and its 16 and 20 teeth on a diagonal are
    0.28 LDU closer than the teeth want. The crane's shafts all run through two holes: nothing to say."""
    s = Session.open(FIX / "clock.mpd", lib=lib, analyzer=analyzer)
    m = s.mechanism()
    weak = {tuple(x["gears"]): x for x in m["shafts_in_one_hole"]["shafts"]}
    assert weak[("p42",)]["held_over_ldu"] == 20.0 and weak[("p42",)]["held_in"] == ["p18"] and weak[("p42",)]["gear_beyond_its_bearing_ldu"] == 10.0
    rows = {(x["a"], x["b"]): x for x in m["gear_meshes"]}
    assert rows[("p42", "p45")]["axles"].startswith("0.28 LDU closer") and "axles" not in rows[("p39", "p40")]
    assert "shafts_in_one_hole" not in Session.open(FIX / "crane_actuator.mpd", lib=lib, analyzer=analyzer).mechanism()


def test_review_says_a_short_bearing_as_the_mechanism_does(tmp_path, monkeypatch):
    """review() called it "gear shafts held in one hole only" beside held_over_ldu 16 - a market's designer read
    the two as a contradiction (its carousel's shaft ran through a plate with holes and a round plate that turns
    with it; round 33): it says what the length measures, as mechanism() does."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "clock.mpd"))
    look = json.loads(m.review())["look_at"]
    row = next(x for x in look if x["what"].startswith("gear shafts whose bearings reach over less than a stud and a half"))
    assert "held_over_ldu: from the first hole's end to the last's" in row["what"] and "one hole only" not in row["what"]
    assert any(x["gears"] == ["p42"] and x["held_over_ldu"] == 20.0 for x in row["shafts"])


def test_a_head_on_a_ball_joint_swivels_any_way(tmp_path, monkeypatch):
    """A socket plate with a plate on it, on the ball of a ball plate that stands on a post: it turns any way
    about the ball's centre - three ways to move, reported as one row - and travel() about a chosen axis says
    where each ends: to the side the ball's neck meets a finger of the socket, about the ball's own stem it
    goes on round, the third way it comes down on the base."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "head_on_a_ball.ldr"))
    mech = json.loads(m.mechanism())
    assert mech["degrees_of_freedom"] == 3 and "turns_freely" not in mech
    rows = mech["swivels_on_a_ball"]["parts"]
    assert len(rows) == 1 and rows[0]["part"] == "p4" and rows[0]["on"] == "p3" and rows[0]["n"] == 2
    assert rows[0]["at"] == [10.0, -28.0, 20.0] and rows[0]["in_a_friction_socket"] is True
    side = json.loads(m.travel("p4", axis=[0, 1, 0]))
    assert side["range"][0] == -side["range"][1] and 30 <= side["range"][1] <= 60
    assert all(e["by"] == [{"a": "p3", "b": "p4"}] for e in side["ends"])          # the socket on the ball's neck
    stem = json.loads(m.travel("p4", axis=[1, 0, 0]))
    assert stem["range"] == [None, None]
    nod = json.loads(m.travel("p4", axis=[0, 0, 1]))
    assert -60 < nod["range"][0] < -15 and nod["ends"][0]["by"][0]["a"] == "p1"     # down onto the base
    # posed: drive() about the axis asked for, turn_joint() the same with toward=
    d = json.loads(m.drive("p4", by=20, axis=[0, 0, 1], apply=True))
    assert d["reached"] and d["driver"]["axis"] == [0.0, 0.0, 1.0] and "on_a_ball" in d["driver"]
    assert json.loads(m.check())["ok"]
    t = json.loads(m.turn_joint("p4", "p3", 10, toward=[0, 1, 0], dry_run=True))
    assert t["turned"] == 10 and t["axis"] == [0.0, 1.0, 0.0] and "on_a_ball" in t
    # an axis is for ball joints only
    m.open_model(str(FIX / "parallelogram.ldr"))
    first = json.loads(m.list_parts())["parts"][1]["id"]
    assert "sits on no ball joint" in json.loads(m.drive(first, by=5, axis=[0, 1, 0])).get("error", "")


def test_a_model_set_down_comes_to_rest(tmp_path, monkeypatch):
    """A long plate on a single 1 x 1 plate under one end: as built it does not stand. settle() tips it about
    the small plate's edge until the long plate's far end is on the floor, and there it rests - on both. A tall
    brick that stands is leaned over with toward= until it lies on its side."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("seesaw")
    m.place_on_grid("3024", "4", cell=[0, 0], level=0)                 # the 1 x 1 plate
    top = json.loads(m.place_on_grid("3034", "71", cell=[0, 0], level=1, turn=90))    # a 2 x 8 plate on it, out to one side
    assert top["verdict"]["joined"] == {"p1": {"stud": 1}}
    assert json.loads(m.physics())["stability"]["stands"] is False
    r = json.loads(m.settle())
    assert r["tips"] and not r["stands"] is False and r["rests_on"] == ["p1", "p2"]
    assert 2.0 < r["turned_deg"] < 15.0 and "dry_run" in r and "does not stand as it is" in r["as_built"]
    done = json.loads(m.settle(apply=True))
    assert "rev" in done and json.loads(m.physics())["stability"]["stands"] is True
    assert json.loads(m.settle())["tips"] == []                         # where it rests, it stays
    m.undo()
    assert json.loads(m.physics())["stability"]["stands"] is False
    m.new_model("post")
    m.add_part("2454", "15", at=[0, 0, 0])                              # a 1 x 2 x 5 brick, standing
    assert json.loads(m.settle())["tips"] == []
    over = json.loads(m.settle(toward=[0, 0, 1]))
    assert len(over["tips"]) >= 1 and over["tips"][0]["leaned"] and abs(over["turned_deg"] - 90.0) < 3.0 and over["stands"]


def test_single_bevel_gears_mesh_across_not_side_by_side(tmp_path, monkeypatch):
    """A 20-tooth and a 12-tooth single bevel on axles that cross in an open frame. A single bevel has its
    teeth on a cone, on one face: it is offered places on crossing axles only (an agent was sent to a parallel
    one), its teeth are told from the crests on that face (they could not be told at all: mesh_teeth() saw no
    pair, and a drive stopped on tooth against tooth), and the pair is seated and turns 5 to 3.
    Where the two stand is the pitch circles' business: each gear the other's pitch radius from the crossing
    (the official models: 799 such meshes, all but one so). Teeth that merely reach into each other used to
    count, and so did a bevel put on back to front - the first fixture of this very test, and two cranes
    agents built, were such. Now that is no mesh, mechanism() says to turn the gear round, and gear_places()
    puts the gear where its pitch circle touches (27 LDU from the crossing, not 20) and says which way round."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "single_bevel_back_to_front.ldr"))
    wrong = json.loads(m.mechanism())
    assert wrong["gear_meshes"] == [] and len(wrong["nearly_meshing"]) == 1
    assert wrong["nearly_meshing"][0]["off"].startswith("p5 has its teeth on one face") and "turn it round" in wrong["nearly_meshing"][0]["off"]
    m.remove_part("p5")
    places = json.loads(m.gear_places("6589", "p4"))["places"]
    assert sorted(p["at"] for p in places) == [[0.0, 0.0, -27.0], [0.0, 0.0, 27.0]]          # 25 + 2, either side
    for p in places:
        assert p["mesh"] == "crossed 20:12" and p["teeth_face"] == [0.0, 0.0, -1.0 if p["at"][2] > 0 else 1.0]
        assert f"align=[[0.0, 0.0, 1.0], {p['teeth_face']}]" in p["how"]
        assert "p4 itself sits 2.0 LDU nearer to this line" in p["note"]           # the 20 is at 15, wants 17
    # the 12 alone, and a second one for it: the crossing 17 LDU in front of its teeth, the new gear 17 from it
    m.new_model("one_bevel")
    ax = json.loads(m.add_part("3706", "0", at=[0, 0, 0]))["id"]
    g12 = json.loads(m.attach("6589", "19", onto=[ax], slide_to=[0, 0, 0]))["id"]
    none = json.loads(m.gear_places("6589", g12))
    need, = none["needs"]
    assert none["places"] == [] and need["teeth"] == [12, 12] and "parallel_axles_apart" not in need
    assert need["axles_at_right_angles"]["new_gear_centre_from_the_crossing"] == 17.0
    assert need["axles_at_right_angles"]["which_is"] == "17.0 LDU from its centre, on the side its teeth face"
    m.open_model(str(FIX / "single_bevels.ldr"))
    places = json.loads(m.gear_places("6589", "p4"))["places"]
    assert places and all(p["mesh"].startswith("crossed") for p in places) and all("note" not in p for p in places)
    mesh = json.loads(m.mechanism())["gear_meshes"]
    assert len(mesh) == 1 and mesh[0]["kind"] == "crossed" and mesh[0]["teeth"] == [20, 12] and "depth" not in mesh[0]
    assert mesh[0]["teeth_as_drawn"] != "between each other"
    dry = json.loads(m.mesh_teeth(dry_run=True))
    assert dry["pairs"] == 1 and dry["were_meshed"] == 0 and abs(abs(dry["turned"][0]["by_deg"]) - 15.0) < 0.5
    m.mesh_teeth()
    assert json.loads(m.mechanism())["gear_meshes"][0]["teeth_as_drawn"] == "between each other"
    d = json.loads(m.drive("p2", by=360))
    assert d["reached"] and "collisions" not in d
    assert {r["ratio"] for r in d["moves"]} == {"1", "-5/3"}
    # two of them on parallel axles are no mesh, and it is said why
    m.new_model("side_by_side")
    beam = json.loads(m.add_part("32524", "71", at=[0, 0, 0]))["id"]
    a1 = json.loads(m.attach("3705", "0", onto=[beam], to=[beam + ":c0"]))["id"]
    g = json.loads(m.attach("32198", "19", onto=[a1]))["id"]
    assert json.loads(m.gear_places("6589", g))["places"] == []


def test_an_actuator_that_is_one_part_says_which_hole_is_its_input(tmp_path, monkeypatch):
    """The old large linear actuator as one part in the file. part_info and connectors say which of its holes
    is the input (an axle there turns the screw), which are the body's (it swings on them: an agent built its
    whole drive on one and had to start again) and which the piston's. In a crane built round it: an axle in
    the input may stand at any turn (no "turned from the cross"), and mesh_teeth() seating the bevel on it
    leaves the actuator the one part it was."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("t")
    pi = json.loads(m.part_info("61927-f1"))
    act = pi["actuator"]
    assert act["input"] == ["c0"] and act["body"] == ["c4", "c5"] and act["piston_end"] == ["c8", "c9"]
    assert act["ldu_per_turn"] == 3.75 and act["stroke_ldu"] == 100.0 and "27 turns" in act["how"]
    rows = {c.split()[0]: c for c in pi["connectors"]}
    assert "THE INPUT" in rows["c0"] and "piston's end" in rows["c8"]
    # the body's two holes are not alike: the cross hole grips its axle (locked in cross holes that holds the
    # actuator stiff - it was taken to swing there, and a lift's designer had to find out by trying), the
    # round one is a pivot
    assert "actuator's body: a cross hole" in rows["c4"] and "holds the actuator stiff" in rows["c4"]
    assert "actuator's body: a round hole" in rows["c5"] and "is a pivot" in rows["c5"] and "drive nothing" in act["how"]
    assert "actuator" not in json.loads(m.part_info("3001"))
    m.open_model(str(FIX / "crane_old_actuator.mpd"))
    placed = {c["name"]: c.get("actuator") for c in json.loads(m.connectors("p10", detail=True))["connectors"]}
    assert placed["c0"] == "input" and placed["c4"] == "body" and placed["c8"] == "piston"
    # the input's axle and the bevel on it, turned 9 degrees by hand about the input's line
    s = m._sess()
    u = np.array([0.0, -0.576, -0.818]); u /= np.linalg.norm(u)
    pt = np.array([0.0, -34.5, -89.1])
    t = np.radians(9.0)
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    R = np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K
    s._snapshot()
    for rid in ("p18", "p19"):
        r = s.find(rid)
        M = r.m.copy()
        M[:3, :3] = R @ M[:3, :3]
        M[:3, 3] = R @ (M[:3, 3] - pt) + pt
        r.m = M
    s._doc_cache = None
    c = json.loads(m.check())
    assert c["ok"] and not c["misaligned"]                              # the input's hole turns with its axle
    mt = json.loads(m.mesh_teeth())
    assert mt["pairs"] == 1 and abs(abs(mt["turned"][0]["by_deg"]) - 9.0) < 0.5
    parts = [p["part"] for p in json.loads(m.list_parts())["parts"]]
    assert len(parts) == 68 and "61927-f1" in parts and "47157" not in parts


def test_close_loop_brings_both_beams_of_a_boom_to_the_piston(tmp_path, monkeypatch):
    """The crane with its boom of two beams: the axle through the piston's end and both beams is taken out and
    the boom lifted 12 degrees off it. close_loop() from the piston's hole to one beam's hole turns the boom
    back - both beams of it, with what is rigid with them - so that one axle goes through all three again.
    Two parts of the boom that are pinned to each other twice are not turned against each other: said so."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "crane_old_actuator.mpd"))
    assert "rigid with each other" in json.loads(m.turn_joint("p25", "p20", 10, dry_run=True))["error"]
    m.remove_part("p34")
    assert json.loads(m.drive("p20", by=12, apply=True))["done"] == 12.0
    r = json.loads(m.close_loop("p10:c8", "p20:c13", solution=0))
    assert r["off_axis"] < 0.1 and not r["verdict"]["collisions"]
    s = m._sess()
    a, b, c = (np.asarray(s.conn_row(x)["at"], float) for x in ("p20:13", "p21:13", "p10:8"))
    assert np.allclose(a[1:], c[1:], atol=0.2) and np.allclose(b[1:], c[1:], atol=0.2)     # on one line along x
    back = json.loads(m.attach("3706", "0", to=["p10:c8", "p20:c13", "p21:c13"], to_all=True))
    assert {"p10", "p20", "p21"} <= set(back["verdict"]["joined"]) and json.loads(m.check())["ok"]


def test_a_lever_lifts_a_rod_through_its_hole(tmp_path, monkeypatch):
    """A rod with a small arm on its top stands in a beam's hole; a lever pinned beside it swings up under its
    lower end. A shaft's slide along its hole is held still as play - but what is pushed along it gives that
    way (a cam's follower): with push=True the lever lifts the rod 10 LDU through the hole instead of
    stopping against it, the rod is said to fall back by its weight (a gram or two is weight enough), and
    the pose written back has it lifted."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "lever_under_a_rod.ldr"))
    plain = json.loads(m.drive("p5", by=15, ground="p1"))
    assert plain["reached"] is False and plain["stopped"]["by"] == [{"a": "p2", "b": "p5"}] and plain["done"] <= 5.0
    d = json.loads(m.drive("p5", by=15, ground="p1", push=True))
    assert d["reached"] is True and "stopped" not in d
    row = d["pushed"][0]
    assert row["parts"] == ["p2", "p3"] and row["pushed_by"] == ["p5"] and row["falls_back"] is True
    assert abs(row["slides"][1] - 10.0) <= 1.5 and row["ends_at"] == row["slides"][1] and 2.0 <= row["from_"] <= 6.0
    up = json.loads(m.drive("p5", by=15, ground="p1", push=True, apply=True))
    assert up["applied"] is True
    at = {p["id"]: p["at"] for p in json.loads(m.list_parts())["parts"]}
    assert abs(at["p2"][1] + 10.0) <= 1.5 and abs(at["p3"][1] - at["p2"][1] + 40.0) < 0.1      # rod and arm, lifted together
    assert json.loads(m.check())["n_collisions"] == 0


def test_poses_of_a_crane_whose_actuator_is_one_part(tmp_path, monkeypatch):
    """A crane with LDraw's one-part actuator. Driven and applied, the actuator is in the model as its body,
    input and piston (the one part cannot show a piston part of the way out) - and the input is seated on the
    axle in it, so the model still checks. A pose kept before that names the one part: shown again, the three
    pieces go and the part is back under its id; the pose kept with it drawn out brings the pieces back under
    theirs; and so on through a save and a reopening. (The pieces used to stay where the last pose had them
    while everything round them went back: collisions, a loose piston, and a file saved in that state.)"""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "crane_old_actuator.mpd"))
    ids = lambda: {p["id"]: p["part"] for p in json.loads(m.list_parts())["parts"]}
    whole = ids()
    assert whole["p10"] == "61927-f1" and json.loads(m.check())["ok"]
    m.keep_pose("down")
    up = json.loads(m.drive("p10", by=3000, apply=True))
    pieces = up["taken_apart"]["parts"]["p10"]
    assert up["applied"] and len(pieces) == 3 and "p10" not in ids()
    assert json.loads(m.check())["ok"]                      # (the input's cross was 20 degrees off its axle)
    m.keep_pose("up")
    down = json.loads(m.show_pose("down"))
    assert "one part again" in down["actuators"]["p10"] and "parts_no_longer_there" not in down
    assert ids() == whole and json.loads(m.check())["ok"]
    again = json.loads(m.show_pose("up"))
    assert "drawn out" in again["actuators"]["p10"] and "parts_added_since" not in again
    assert set(pieces) <= set(ids()) and "p10" not in ids() and json.loads(m.check())["ok"]
    # driven again from the one part, the pieces take the ids they had: the pose kept with them still fits
    m.show_pose("down")
    assert json.loads(m.drive("p10", by=1500, apply=True))["taken_apart"]["parts"]["p10"] == pieces
    path = str(tmp_path / "crane.mpd")
    m.save_model(path)
    m.open_model(path)
    assert json.loads(m.show_pose("down"))["actuators"]["p10"].startswith("one part again") and ids() == whole
    assert "drawn out" in json.loads(m.show_pose("up"))["actuators"]["p10"] and json.loads(m.check())["ok"]
    book = json.loads(m.make_instructions(out_dir=str(tmp_path / "book")))
    assert book["pose_pages"] == ["down", "up"] and len(ids()) == len(whole) + 2      # the model as it stood


def test_a_rod_beside_its_crank_pushes_across_its_pins(tmp_path, monkeypatch):
    """An automaton an agent designed: a crank, a 3-hole rod on two pins, a cross block on a pole that slides in
    round holes, a parrot on the pole. Half built, the pole had one guide far above the push: it jams, and
    drive() says so - with the rod's angle taken across its pins (30 degrees for a 20 LDU crank and a 40 LDU
    rod; the line between the two joints, which sit a stud apart along the pins, gave 51 and "57 LDU long",
    and the factor did not come down when the guide was mended). Finished, with three guides and the push
    between them, the handle goes round both ways with nothing to remark, and the pole rises 40 LDU."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "automaton_one_guide.mpd"))
    d = json.loads(m.drive("p47", by=360))
    t, = d["transmission"]
    assert d["reached"] and t["link"] == "p18" and t["pushes"] == "p20" and t["on"] == "a slider"
    assert abs(t["angle_off_the_slide"] - 30.0) < 1.5 and t["to_mend"]["now"]["link_ldu"] == 40.0
    assert t["jam_factor"] >= 1.0 and t["verdict"].startswith("it jams") and t["overhang_ldu"] > 40
    assert t["to_mend"]["with_the_push_between_the_guides"] < 0.3          # what the second guide then gave
    m.open_model(str(FIX / "automaton_bird.mpd"))
    for by in (360, -360):
        d = json.loads(m.drive("p21", by=by, watch=[["p59", "p1"]]))
        assert d["reached"] and "transmission" not in d and "collisions" not in d and "stopped" not in d
        bird, = d["watched"]                                # the parrot above the floor plate: up 39 LDU and back
        assert bird["gap_at_start"]["ldu"] == bird["gap_at_end"]["ldu"] == bird["least"]["ldu"]
        assert abs(bird["most"]["ldu"] - bird["least"]["ldu"] - 39.0) < 1.0 and abs(abs(bird["most"]["at"]) - 180.0) < 6.0
    half = json.loads(m.drive("p21", by=180))
    pole = next(r for r in half["moves"] if r["does"] == "slides")
    assert "p59" in pole["parts"] and pole["along"] == [0.0, -1.0, 0.0] and pole["between"] == [0.0, 40.0]


def test_where_an_actuator_goes_to_swing_a_boom(tmp_path, monkeypatch):
    """A linear actuator is the third side of a triangle: pivot to the hole its body turns in, pivot to the hole
    its piston's end holds, and its own length between the two. On a crane an agent built (its actuator one part
    in the file, hinged by a bracket on the crank's axle): as it is attached the triangle gives the boom 59.8
    degrees over the stroke - travel() finds 60.2 by moving it - with a lever arm of 121 LDU at the bottom and
    64 at the top. The boom's free holes nearer its pivot are listed for what they are: the piston could not
    come out there (pivot and holes come into line), and the last of the stroke would have no leverage. With the
    actuator taken out and a smaller one asked for by its part name, both ends are looked for: places that use
    the whole stroke with leverage to spare come first, and each says how the boom would have to stand for a
    one-part actuator (drawn with its piston in) to go in."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "crane_old_actuator.mpd"))
    r = json.loads(m.actuator_places("p25", "p10"))
    now = r["as_it_is_attached_now"]
    boom = next(b for b in json.loads(m.travel("p10"))["bodies"] if "p25" in b["parts"])
    assert abs(now["swings_deg"] - (boom["goes_between"][1] - boom["goes_between"][0])) < 1.0 and now["pushing_out"] == "lifts it"
    assert now["as_drawn"] == "goes in as the model stands, piston in" and now["from_how_it_is_drawn_deg"][0] == 0.0
    assert abs(now["leverage_ldu"][0] - 121.2) < 1.0 and abs(now["leverage_ldu"][1] - 63.5) < 1.0
    assert r["pivot"]["along"] == [-1.0, 0.0, 0.0] and r["actuator"] == dict(placed="p10", stroke_ldu=100.0, between_its_holes_piston_in_ldu=[220.0, 240.0])
    assert r["places"] and all(p["piston_end"] in ("p10:c8", "p10:c9") and "on_frame" not in p for p in r["places"])
    near = [p for p in json.loads(m.actuator_places("p25", "p10", limit=200))["places"] if p["from_pivot_ldu"]["swinging_hole"] <= 120.0]
    assert near and all("note" in p and "weak" in p for p in near)          # the boom's holes nearer its pivot
    assert all(p["as_drawn"].startswith("does not go in as the model stands: the two holes are too near") for p in near)
    m.remove_part("p10")
    r = json.loads(m.actuator_places("p25", "92693c01-f1", limit=40))
    assert r["actuator"]["part"] == "92693c01-f1" and r["actuator"]["stroke_ldu"] == 60.0 and r["more"] > 50
    good = [p for p in r["places"] if "note" not in p and "weak" not in p]
    assert good and r["places"][:len(good)] == good                     # the sound ones first
    for p in r["places"]:
        a0, a1 = p["from_how_it_is_drawn_deg"]
        assert abs((a1 - a0) - p["swings_deg"]) < 0.11 and p["on_swinging_part"] and p["on_frame"]
        assert p["carried_by"]["piston_end"] == "c8" and min(p["from_pivot_ldu"].values()) >= 15.0
    top = good[0]
    assert top["swings_deg"] >= 45 and top["pushing_out"] == "lifts it" and min(top["leverage_ldu"]) >= 8.0
    assert "turn the swinging part" in top["as_drawn"] or top["as_drawn"].startswith("goes in")
    # the large actuator by name: on its own holes and on its bracket's ears - and among the first few places is
    # the one the crane was built with: the piston's end on the axle through the boom's two beams, the bracket
    # on the crank's own axle (a shaft that turns in the frame is a line of the frame), 59.8 degrees
    r = json.loads(m.actuator_places("p25", "61927-f1", limit=5, want_deg=45))
    assert r["actuator"]["between_its_holes_piston_in_ldu"] == [161.2, 181.1, 201.0, 220.0, 240.0]
    assert all(p["swings_deg"] >= 45 and "note" not in p and "weak" not in p for p in r["places"])
    assert all(p["as_drawn"] == "goes in as the model stands, piston in" for p in r["places"][:3])
    built = next(p for p in r["places"][:3] if p["on_swinging_part"] == ["p34:c0"] and p["on_frame"] == ["p7:c0"])
    assert "61904 bracket" in built["carried_by"]["body_hole"] and built["carried_by"]["piston_end"] == "c8"
    assert abs(built["swings_deg"] - 59.8) < 0.3 and built["leverage_ldu"] == now["leverage_ldu"]
    # by lengths alone; and what it cannot answer
    r = json.loads(m.actuator_places("p25", closed=180, stroke=100, limit=3))
    assert len(r["places"]) == 3 and "carried_by" not in r["places"][0]
    assert "part of the frame" in json.loads(m.actuator_places("p1", "61927-f1"))["error"]
    assert "no one-part linear actuator" in json.loads(m.actuator_places("p25", "3001"))["error"]
    assert "name the actuator" in json.loads(m.actuator_places("p25"))["error"]


def test_a_cam_lifts_a_rod_and_lets_it_fall(tmp_path, monkeypatch):
    """A Technic cam on a shaft under a rod that stands in a beam's hole, a bush on the rod resting on the beam
    and a small arm on its top. Without push the cam stops against the rod's foot at 135 degrees. With push the
    cam goes all the way round, either way: from 140 degrees on it lifts the rod (and what is on it) 18 LDU
    through the hole, and the rod comes down again by its weight as the cam turns away - where it started,
    the bush on the beam."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "cam_under_a_rod.ldr"))
    assert json.loads(m.check())["n_collisions"] == 0
    stop = json.loads(m.drive("p6", by=360, ground="p1"))
    assert stop["reached"] is False and abs(stop["done"] - 135.0) <= 3.0 and stop["stopped"]["by"] == [{"a": "p2", "b": "p7"}]
    for by in (360, -360):
        d = json.loads(m.drive("p6", by=by, ground="p1", push=True))
        row, = d["pushed"]
        assert d["reached"] is True and "stopped" not in d and row["parts"] == ["p2", "p3", "p4"] and row["pushed_by"] == ["p7"]
        assert row["falls_back"] is True and row["ends_at"] == 0.0 and row["slides"][0] == 0.0
        assert 16.0 <= row["slides"][1] <= 20.0 and 120.0 <= abs(row["from_"]) <= 150.0


def test_a_cam_toy_turned_a_step_at_a_time(tmp_path, monkeypatch):
    """A cam toy in one piece: a cam on a cranked shaft in an upright frame, a rod standing in the hole above it
    with a bush that rests on the frame. One whole turn with push lifts the rod 28 LDU once and sets it down
    where it was. Turned 30 degrees at a time with every step applied - how a designer poses it for a picture -
    the rod goes up with the cam and comes down with it again: what stands on a moving part as a motion begins
    is let down with it (it used to stay in the air), a push on the rod's own end slides it and does not spin
    it (the first table tried was a 28 degree spin), and a pair that merely touches as built is watched like
    any other (left out as "overlapping as built", the cam went through the rod on the next step)."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "cam_toy.ldr"))
    d = json.loads(m.drive("p5", by=360, push=True))
    row, = d["pushed"]
    assert d["reached"] and row["parts"] == ["p2", "p3", "p4"] and row["pushed_by"] == ["p6"] and row["times"] == 1
    assert row["slides"] == [0.0, 28.0] and row["ends_at"] == 0.0 and row["falls_back"] is True
    y = lambda: round(next(p for p in json.loads(m.list_parts())["parts"] if p["id"] == "p2")["at"][1], 1)
    ys = []
    for _ in range(12):
        st = json.loads(m.drive("p5", by=30, push=True, apply=True))
        assert st["reached"] and st["applied"]
        ys.append(y())
    assert ys[:3] == [0.0, 0.0, 0.0] and min(ys) == -28.0 and ys[5] == -28.0 and ys[-3:] == [0.0, 0.0, 0.0]
    assert all(a >= b for a, b in zip(ys[:6], ys[1:6])) and all(a <= b for a, b in zip(ys[5:], ys[6:]))   # up, then down
    assert json.loads(m.check())["ok"]


def test_a_bevel_facing_away_is_told_what_to_do(tmp_path, monkeypatch):
    """The old large actuator in its bracket, a short axle in its input and a 12-tooth bevel on that axle with
    its teeth turned away from the bracket's ears - where the hinge axle with the second bevel will go. There
    is no place for the second gear, and gear_places() says why and what to do: the ears' line crosses the
    first gear's axis behind its teeth - turn it round on its shaft and slide it 3 LDU, its centre then 17 LDU
    from that line, the new gear 17 from the crossing. (An agent turned gears until the tools stopped
    complaining and ended with both back to front.) The ears' thin holes count as pin holes for this."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("t")
    la = json.loads(m.add_part("61927-f1", "71", at=[0, 0, 0]))["id"]
    br = json.loads(m.attach("61904", "72", onto=[la], seat=0))["id"]
    ears = [c for c in json.loads(m.connectors(br))["connectors"] if c.startswith(("c0 ", "c1 "))]
    assert len(ears) == 2 and all("pin hole" in c for c in ears)
    ax = json.loads(m.attach("4519", "0", to=[br + ":c9", la + ":c0"], to_all=True, slide_to=[0, 0, -10]))["id"]
    g1 = json.loads(m.attach("6589", "71", onto=[ax], slide_to=[0, 0, -36]))["id"]
    r = json.loads(m.gear_places("6589", g1))
    assert r["places"] == [] and r["needs"][0]["axles_at_right_angles"]["cross_its_axis_at"] == [0.0, 0.0, -19.0]
    row = next(x for x in r["nearly"] if set(x["on"]) == {br + ":c0", br + ":c1"})
    assert row["crosses_its_axis_at"] == [0.0, 0.0, -50.0] and row["its_centre_then"] == [0.0, 0.0, -33.0]
    assert row["to_mesh_on_it"].startswith(f"turn {g1} round on its shaft") and "slide" in row["to_mesh_on_it"] and "3.0 LDU" in row["to_mesh_on_it"]
    assert row["new_gear_centre_then"].startswith("17.0 LDU")
    # done as told: the first gear the other way round at z = -33, a hinge axle through the ears, the second gear
    m.remove_part(g1)
    g1 = json.loads(m.attach("6589", "71", onto=[ax], slide_to=[0, 0, -33], align=[[0, 0, 1], [0, 0, -1]]))["id"]
    hinge = json.loads(m.attach("3706", "0", to=[br + ":c0", br + ":c1"], to_all=True))["id"]
    p = next(x for x in json.loads(m.gear_places("6589", g1))["places"] if x.get("room"))
    assert p["on"][0].startswith(hinge) and abs(abs(p["at"][0]) - 17.0) < 0.05 and "note" not in p and "align=" in p["how"]
    import re
    al = json.loads(re.search(r"align=(\[\[.*?\]\])", p["how"]).group(1))
    g2 = json.loads(m.attach("6589", "71", onto=[hinge], slide_to=p["at"], align=al))
    assert g2["verdict"]["ok"] and "crossed 12:12" in json.dumps(g2["verdict"].get("in_mesh_with", ""))
    mesh, = json.loads(m.mechanism())["gear_meshes"]
    assert mesh["kind"] == "crossed" and mesh["teeth"] == [12, 12] and "depth" not in mesh


def test_a_crank_that_sweeps_under_the_table(tmp_path, monkeypatch):
    """A crane an agent built, scored as working: its crank's arm reaches 48 LDU from an axle that is 38 above
    the table. drive() and travel() say that a moving part goes lower than what the model stands on, by how
    much and where on the way; review() lists it under must_fix for a part that goes all the way round (two
    later designers found the same in their own first designs by arithmetic, and named a floor in the checks
    first among what they missed). Wheels that turn, and steer, are what a model stands on: nothing is said
    of them; nor of a crank that clears the table by more than a finger's room."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "crane_crank_under_the_table.mpd"))
    d = json.loads(m.drive("p17", by=360))
    assert d["reached"] and d["table"]["part"] == "p22" and abs(d["table"]["goes_below_by_ldu"] - 10.0) < 0.6
    assert 80 <= d["table"]["at"] <= 100 and "cannot move there" in d["table"]["what"]
    t = json.loads(m.travel("p17"))["table"]
    assert t["part"] == "p22" and abs(t["goes_below_by_ldu"] - 10.0) < 0.6
    r = json.loads(m.review())
    item = next(x for x in r["must_fix"] if "sweeps below what the model stands on" in x["what"])
    assert r["ok"] is False and item["parts"][0]["part"] == "p22" and item["parts"][0]["when"].startswith("p17 is turned to")
    m.open_model(str(FIX / "steer_car.mpd"))
    assert "table" not in json.loads(m.drive("p19", by=25))            # the steered wheels stay on the floor
    m.open_model(str(FIX / "cam_toy.ldr"))
    assert "goes_below_by_ldu" not in json.loads(m.drive("p5", by=360, push=True)).get("table", {})
    assert not any("stands on" in x["what"] for x in json.loads(m.review())["must_fix"])


def test_a_flap_that_meets_its_stop_does_not_sweep_under_the_table(tmp_path, monkeypatch):
    """A flap on one pin, a stop under its hinge: it lies on the stop and opens over the top, 238 degrees from
    stop to stop, never lower than its hinge. It turns freely 30 degrees one way - and the review took it all
    the way round through its stop, 39 LDU below the table: a must-fix. (A car's scissor door that opens 105
    degrees "swept 71 LDU below the table at 294 degrees"; the designer called it a false alarm, and the car's
    review was not ok.) What dips below the table through its stops is followed with what it meets."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    path = tmp_path / "flap.ldr"
    path.write_text("\n".join([
        "0 flap",
        "1 0 0 60 0 0 1 0 0 0 1 1 0 0 32524.dat",              # a post
        "1 4 20 0 80 0 1 0 -1 0 0 0 0 1 40490.dat",            # the flap, hinged on the post's top hole
        "1 0 20 60 0 0 1 0 0 0 1 1 0 0 32316.dat",             # the stop, its end a stud under the hinge
        "1 0 10 0 0 1 0 0 0 0 -1 0 1 0 2780.dat",
        "1 0 10 40 0 1 0 0 0 0 -1 0 1 0 2780.dat",
        "1 0 10 80 0 1 0 0 0 0 -1 0 1 0 2780.dat"]) + "\n")
    m.open_model(str(path))
    t = json.loads(m.travel("p2"))
    assert -35 <= t["range"][0] <= -20 and 200 <= t["range"][1] <= 215 and "goes_below_by_ldu" not in (t.get("table") or {})
    through = m._sess().drive("p2", 360.0, collisions=False)                      # through its stop it would
    assert through["reached"] and through["table"]["goes_below_by_ldu"] > 30
    r = json.loads(m.review())
    assert not any("stands on" in x["what"] for x in r["must_fix"] + r["look_at"]), r["must_fix"]


def test_planning_an_actuator_before_anything_is_built():
    """Where the hinge stands from the pivot and how far along the boom the piston's end goes, for a boom that
    starts about level and rises 55 degrees: the triangle on the stud lattice, no model needed. An actuator 220
    LDU between its holes with 100 of stroke, hinged 60 forward of the pivot and 200 below it, its end 140 along
    the boom: 2.0 degrees with the piston in (acos 0.2531 = 75.3 at the pivot, the hinge 73.3 below level),
    58.8 with it out. Every plan keeps the start and the rise asked for and a lever arm of a stud and more."""
    import math
    from brickcad import mcp_server as m
    m.new_model("plan")
    r = json.loads(m.actuator_plan(closed=220, stroke=100, want_deg=55, start_deg=[0, 5], limit=200))
    assert r["found"] == len(r["plans"]) > 5 and r["asked"] == dict(starts_within_deg=[0.0, 5.0], rises_at_least_deg=55.0)
    row = next(p for p in r["plans"] if p["hinge_from_the_pivot"] == dict(forward_ldu=60.0, below_ldu=200.0)
               and p["piston_end_along_the_swinging_part_ldu"] == 140.0)
    assert row["swinging_part_deg"] == [2.0, 58.8] and row["swings_deg"] == 56.8
    for p in r["plans"]:
        hx, hy, rb = p["hinge_from_the_pivot"]["forward_ldu"], p["hinge_from_the_pivot"]["below_ldu"], p["piston_end_along_the_swinging_part_ldu"]
        for L, th in ((220.0, p["swinging_part_deg"][0]), (320.0, p["swinging_part_deg"][1])):
            bx, by = rb * math.cos(math.radians(th)), rb * math.sin(math.radians(th))
            assert abs(math.hypot(bx - hx, by + hy) - L) < 0.6          # the actuator's length between its two holes
        assert 0.0 <= p["swinging_part_deg"][0] <= 5.0 and p["swings_deg"] >= 55.0 and min(p["leverage_ldu"]) >= 8.0
    levs = [min(p["leverage_ldu"]) for p in r["plans"]]
    assert levs[0] >= levs[-1]                                          # the most leverage first
    big = json.loads(m.actuator_plan("61927-f1", want_deg=50, limit=40))
    assert big["actuator"]["between_its_holes_piston_in_ldu"] == [161.2, 181.1, 201.0, 220.0, 240.0]
    assert any("61904 bracket" in p["carried_by"]["body_hole"] for p in big["plans"])
    assert json.loads(m.actuator_plan("61927-f1", want_deg=170))["plans"] == []
    assert "name the actuator" in json.loads(m.actuator_plan())["error"]
    # the large one: no slide is drawn between its body and its piston, the way it goes is the table's (a mobile
    # crane's designer was told it was no actuator the tables know - in a list that named it, round 33)
    large = json.loads(m.actuator_plan("40918-f1", want_deg=45))
    assert large["actuator"]["between_its_holes_piston_in_ldu"] == [240.8, 260.8, 280.7] and large["plans"]
    assert large["actuator"]["stroke_ldu"] == 160.0


def test_a_hook_block_of_several_bodies_hangs_as_one(tmp_path, monkeypatch):
    """A crane an agent built on the tools as they stood after ten rounds: a handle, a 24-tooth gear on an
    8-tooth one, two 12-tooth double bevels (each 20 LDU from where their axles cross), the large actuator on
    its bracket, a boom of two long beams - and at its tip a hook block: two thin 7-hole links side by side
    on the tip's axle, a second axle through their lower ends with a belt wheel on it. Each link is a body of
    its own with joints on two lines, so nothing in the block hung by the old rule (one body, one line): it
    was carried stiffly with the boom and came out 48 degrees off plumb. Cut at the line they hang on, the
    four parts are joined to nothing else: they swing as one, 57 degrees against the boom as it rises 57, and
    end plumb. The handle really turns the actuator here (9 turns), and its grip clears the table.
    The handle's travel ends at 3188 degrees, the actuator's whole stroke - not past 3300, as it once seemed:
    the piston's eye turns on the boom by 1.3 degrees in two turns of the handle, that passed for standing
    still and the joint was held, and every step then pulled the handle itself back a little (it had really
    turned 3204 degrees when the reply said 3300)."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "crane_hook_block.mpd"))
    mesh = {tuple(x["teeth"]): x for x in json.loads(m.mechanism())["gear_meshes"]}
    assert set(mesh) == {(12, 12), (8, 24)} and mesh[(12, 12)]["kind"] == "crossed" and "depth" not in mesh[(12, 12)]
    d = json.loads(m.drive("p28", by=-3300, budget=300))
    assert not d["reached"] and -3195 < d["done"] < -3180 and "end of its travel" in d["stopped"]["why"]
    assert "goes_below_by_ldu" not in (d.get("table") or {})
    boom = next(r for r in d["moves"] if "p33" in r["parts"])
    assert 55.0 < abs(boom["turned"]) < 60.0
    block, = d["hangs"]
    assert block["parts"] == ["p79", "p81", "p84", "p83"] and block["hangs_on"] == "p77" and block["off_plumb_deg"] < 1.0
    assert abs(abs(block["ends_at"]) - abs(boom["turned"])) < 2.0             # it gives back what the boom turns
    up = json.loads(m.drive("p28", by=-3150, budget=300, apply=True))
    assert up["reached"] and up["applied"] and json.loads(m.check())["n_collisions"] == 0
    assert json.loads(m.let_hang(dry_run=True))["hangs"] == []                 # it hangs where it was left


def test_a_half_built_crane_whose_crank_hangs_lowest(tmp_path, monkeypatch):
    """A crane's skeleton, no wheels yet: the two sides of its chassis tied only by axles in round holes (three
    parts each, bodies of their own), the actuator on its bracket, and the crank's shaft - six parts with gear,
    bushes, handle and grip, the handle hanging lower than anything else. The shaft was taken for what the
    model stood on ("p25 is part of the frame"), and mechanism() showed the chassis turning about it. A body on
    one joint line is the base only when it is also the bulkier one: the crank is free again, and with the
    body that is taken holding 5 of the 41 parts mechanism() says that it is a guess and how to name another.
    Named, the handle's whole travel is found - and that it sweeps under where the wheels will stand."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "crane_skeleton.mpd"))
    fr = json.loads(m.mechanism())["frame"]
    assert "p25" not in fr["has"] and "p22" not in fr["has"]                 # not the crank's shaft
    assert "of the 41 parts" in fr["note"] and "ground=" in fr["note"]
    t = json.loads(m.travel("p25", ground="p1"))
    assert "error" not in t and t["range"][0] == 0.0 and t["range"][1] > 9000   # 27 turns: the actuator's stroke
    assert "note" not in json.loads(m.mechanism(ground="p1"))["frame"]


def test_a_cranes_hoist_is_wound_by_its_crank_not_by_its_turntable(tmp_path, monkeypatch):
    """A harbour's crane on a turntable, its hoist line on a reel whose axle carries the crank (round 33):
    mechanism() said the line was wound by drive() of the turntable - the slewing carries the drum round with
    everything on the deck, and winds nothing. The drive named turns the drum on its own axle."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "harbour_crane.mpd"))
    st, = json.loads(m.mechanism())["strings"]
    assert st["wound_on"] == "p96" and st["wound_by"].startswith("drive('p95')")
    assert "62.8 LDU of string for a turn of p95" in st["wound_by"]


def test_a_winch_winds_a_load_up_on_its_string(tmp_path, monkeypatch):
    """A reel on a cranked axle, an axle above with a bush for the string to run over, and a loose bush for a
    load. Three cranes agents designed ended "the hook is decorative: no winch or rope" - a string is no part
    in the file. Noted with add_string(), it is followed: the load is put plumb under the bush it runs over,
    one turn of the reel takes in the hub's circumference (62.8 LDU on a 61510), the motion ends where the
    load comes up against the bush, let out the load stands on the table with the string slack - and the
    string is kept in the file."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "winch.ldr"))
    r = json.loads(m.add_string("hoist", "p3", "p8", over=["p6"]))
    assert r["carries"] == "p8" and r["load"] == ["p8"] and r["load_put_plumb"] and abs(r["per_turn_of_the_drum_ldu"] - 62.8) < 0.3
    assert r["load_moved_ldu"] > 0 and "warning" not in r                    # (how far it went, into nothing)
    at = next(p["at"] for p in json.loads(m.list_parts())["parts"] if p["id"] == "p8")
    assert abs(at[0] - 120.0) < 0.5 and abs(at[2] + 20.0) < 0.5               # under the bush on the upper axle
    mech = json.loads(m.mechanism())
    assert mech["strings"][0]["wound_on"] == "p3" and "drive('p2')" in mech["strings"][0]["wound_by"]
    assert mech["turns_freely"][0]["winds_the_string"] == "hoist" and "lies_loose" not in mech
    # the load on its string is held by it: no loose piece, and its weight counts where it hangs
    c = json.loads(m.check())
    assert c["ok"] and c["pieces"] == 1 and c["isolated"] == [] and c["on_strings"] == [{"string": "hoist", "parts": ["p8"]}]
    rv = json.loads(m.review())
    assert rv["must_fix"] == [] and not any("one joint line" in x["what"] for x in rv["look_at"])
    # ... and nothing holds it: a crank straight on the drum is run back by the load
    assert any("nothing holds what hangs on a string" in x["what"] and
               x["strings"] == [{"string": "hoist", "wound_on": "p3", "wound_by": "p2"}] for x in rv["look_at"])
    assert json.loads(m.physics())["stability"]["floating"] == []
    # a brick drawn in the string's way: no collision check sees a string - mechanism() and review() say it
    assert "runs_through" not in json.loads(m.mechanism())["strings"][0]
    brick = json.loads(m.add_part("3003", "14", at=[120, 40, -20]))
    assert brick["verdict"]["collisions"] == []
    assert json.loads(m.mechanism())["strings"][0]["runs_through"] == [brick["id"]]
    assert any("passes through parts" in x["what"] for x in json.loads(m.review())["look_at"])
    m.undo()
    d = json.loads(m.drive("p2", by=360))
    st, = d["strings"]
    assert d["reached"] and abs(st["load_rises_ldu"] - 62.8) < 0.5 and abs(st["drum_turned_deg"] - 360.0) < 0.5
    assert d["gravity"]["counts_what_hangs_on"] == ["hoist"] and "run back" in d["gravity"]["let_go"]
    up = json.loads(m.drive("p2", by=1080))
    assert not up["reached"] and 360 < up["done"] < 390                         # the load is up against the bush
    assert 60.0 < up["strings"][0]["load_rises_ldu"] < 68.0
    down = json.loads(m.drive("p2", by=-360))
    assert down["reached"] and "stands on the table" in down["strings"][0]["slack"]
    assert down["strings"][0]["lowest_ldu"] < -15.0
    t = json.loads(m.travel("p2"))
    assert t["range"][0] is None and 360 < t["range"][1] < 390 and t["strings"][0]["name"] == "hoist"
    assert -130 < t["works_between"]["range"][0] < -110                        # where the load comes to stand on the table
    ap = json.loads(m.drive("p2", by=270, apply=True))
    assert ap["applied"]
    at2 = next(p["at"] for p in json.loads(m.list_parts())["parts"] if p["id"] == "p8")
    assert abs((at[1] - at2[1]) - 47.1) < 0.6                                  # the load went up with it
    assert json.loads(m.bom())["strings"]["rows"][0]["string"] == "hoist"
    ins = json.loads(m.make_instructions(out_dir=str(tmp_path / "ins")))
    assert "hoist: about" in ins["strings_page"][0] and "(p3)" in ins["strings_page"][0]
    out = tmp_path / "winch_string.ldr"
    m.save_model(str(out))
    assert "0 !BRICKCAD STRING hoist auto +d p3 p6 p8" in out.read_text()
    m.open_model(str(out))
    assert [x["name"] for x in json.loads(m.mechanism())["strings"]] == ["hoist"]
    assert json.loads(m.remove_string("hoist"))["strings"] == []
    assert "strings" not in json.loads(m.mechanism())
    # a hook block the string runs down to and back up from: half the lift for the same turn
    two = json.loads(m.add_string("hoist", "p3", "p8", over=["p6"], falls=2))
    assert two["falls"] == 2 and two["load_moves_per_ldu_of_string"] == 0.5
    half = json.loads(m.drive("p2", by=90))["strings"][0]              # (a quarter turn: 15.7 LDU of string)
    assert abs(half["load_rises_ldu"] - 7.85) < 0.4 and half["falls"] == 2


def test_a_string_holds_up_a_deck_that_swings_on_its_hinge(tmp_path, monkeypatch):
    """A drawbridge in small: a beam nine long on an axle at the foot of a frame, a reel on a cranked axle at
    its top, a string from the reel to the beam's far end. The deck hangs on one free hinge line, and its
    weight keeps the string taut: wound in, the string lifts it - until it has pulled the deck up against the
    reel; let out, the deck goes down until it hangs plumb and the string is slack. Moved by hand instead,
    the deck goes up (the string slack) but not down. And the hand on the crank holds the deck's weight."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "drawbridge_string.ldr"))
    r = json.loads(m.add_string("chain", "p4", "p6:c2"))
    assert r["holds"] == "p6" and r["hinged_on"] == "p1" and "carries" not in r
    assert json.loads(m.let_hang(dry_run=True))["hangs"] == []                 # held by its string: nothing falls
    d = json.loads(m.drive("p3", by=360))
    deck, = d["hangs"]
    assert d["reached"] and deck["parts"] == ["p6"] and deck["held_by_string"] == ["chain"]
    assert -50.0 < deck["ends_at"] < -42.0                                      # it rises 46 degrees for the turn
    assert d["strings"][0]["taut"] == "all the way" and d["gravity"]["counts_what_hangs_on"] == ["chain"]
    up = json.loads(m.drive("p3", by=1080))
    assert not up["reached"] and 480 < up["done"] < 530 and "pulled p6 up against" in up["stopped"]["why"]
    down = json.loads(m.drive("p3", by=-1080))
    assert down["reached"] and abs(down["hangs"][0]["ends_at"] - 90.0) < 1.0 and down["hangs"][0]["off_plumb_deg"] < 1.0
    assert down["strings"][0]["taut"].startswith("from 0.0 to -3") and "slack" in down["strings"][0]
    assert "held_by_string" not in down["hangs"][0]
    by_hand = json.loads(m.drive("p6", by=20))
    assert by_hand["reached"] and by_hand["strings"][0]["slack_ldu"][1] > 20.0
    held = json.loads(m.drive("p6", by=-20))
    assert held["done"] == 0.0 and "the string chain is taut" in held["stopped"]["why"]


def test_a_gate_on_two_rails_lifted_by_a_string(tmp_path, monkeypatch):
    """A castle gate in small: a thin beam with an axle fixed in each end (cross holes), the two axles running
    in the round holes of a frame's top and bottom, and a reel on a shaft through the frame's corner. Two parts
    on two parallel shafts count as one piece - what they could slide along the shafts is taken for play - so
    the gate was rigid with its frame. Named as a string's load it is a body of its own that slides: wound in,
    the string lifts it 65 LDU, until it has pulled the gate up against the frame's top; let out, the gate goes
    down 25 LDU and lies on the frame's bottom, the string slack from there. mechanism() says which way round
    the shaft winds it in ("+" in add_string: a positive `by` on the drum's own part - whichever way the reel
    was put on its shaft; kept by the hole's axis, the first strings had it the other way round for a reel
    put on turned)."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "gate_on_rails.ldr"))
    assert json.loads(m.mechanism())["bodies"] == 2                           # frame with gate and rails; the reel's shaft
    r = json.loads(m.add_string("chain", "p6", "p4"))
    assert r["holds"] == "p4" and r["slides_on"] == ["p1"] and "slides on its rails" in r["how"]
    mech = json.loads(m.mechanism())
    assert mech["bodies"] == 3 and mech["frame"]["has"] == ["p1"]             # the gate is not what stands still
    assert "a positive `by` winds it in, 62.8 LDU" in mech["strings"][0]["wound_by"]
    up = json.loads(m.drive("p5", by=360))
    assert not up["reached"] and 205 < up["done"] < 240 and "pulled p4 up against p1" in up["stopped"]["why"]
    st, = up["strings"]
    assert st["lifts"] == "p4" and 60.0 < st["it_rises_ldu"] < 68.0 and st["taut"] == "all the way"
    far = json.loads(m.drive("p5", by=1440))                                  # in bigger steps: the same end, the same reason
    assert abs(far["done"] - up["done"]) < 20 and "pulled p4 up against p1" in far["stopped"]["why"]
    down = json.loads(m.drive("p5", by=-360))
    st, = down["strings"]
    assert down["reached"] and -27.0 < st["lowest_ldu"] < -24.0 and st["rests_on"] == ["p1"] and "slack" in st
    assert st["taut"].startswith("from 0.0 to -1")
    ap = json.loads(m.drive("p5", by=180, apply=True))
    assert ap["applied"] and json.loads(m.check())["n_collisions"] == 0
    assert json.loads(m.remove_string("chain"))["strings"] == [] and json.loads(m.mechanism())["bodies"] == 2


def test_planning_an_end_stop(tmp_path, monkeypatch):
    """A drawbridge an agent built (crank, bevels, worm, a 24-tooth gear on the deck's axle): its deck goes on
    past upright to 115 degrees, where it lies back on the shore, and the designer missed "a way to plan an end
    stop". stop_places() follows the motion as it goes now and tries the seats a stop part has on what stands
    still near its path: a 1 x 2 brick on the base plate under the deck's tail would end the motion with the
    deck at about 69 degrees - and put there, it does."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "drawbridge_worm.mpd"))
    r = json.loads(m.stop_places("p58", stop="3004", by=2700, want=2160))
    assert r["goes_now"] == 2700.0 and r["places"] and "none" not in r
    row = r["places"][0]
    assert row["joins"] == ["p1"] and row["met_by"].startswith("p124.") and 60.0 < row["by_then_it_has_turned_deg"] < 75.0
    assert 1550 < row["stops_it_at"] < 1700 and row["as_many_more_seats_beside_it"] >= 3
    a = json.loads(m.add_part("3004", "72", at=row["at"], rot=row["rot"]))
    assert a["verdict"]["joined"] == {"p1": {"stud": 2}} and a["verdict"]["collisions"] == []
    t = json.loads(m.travel("p58"))
    assert abs(t["range"][1] - row["stops_it_at"]) < 60 and t["ends"][1]["by"][0]["b"] == a["id"]
    nothing = json.loads(m.stop_places("p58", stop="3004", by=2700, onto=["p125"]))     # only on the new stop itself
    assert nothing["places"] == [] and "none" in nothing


def test_a_rack_carriage_on_two_rails(tmp_path, monkeypatch):
    """A carriage of two Technic bricks on two axles that run through the round holes of a brick at each end,
    a rack on top of it and an 8-tooth pinion over the rack on a shaft in its own bearings. Two parts on two
    parallel shafts count as one piece (what they could slide is taken for play), so the carriage was rigid
    with its frame and the mesh "neither can turn as the model stands". A rack in mesh with a gear is meant to
    run: the carriage is a body of its own that slides along its rails - 62.8 LDU for a turn of the pinion,
    two studs each way until it meets the end bricks."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "rack_carriage.ldr"))
    mech = json.loads(m.mechanism())
    assert mech["bodies"] == 3 and mech["degrees_of_freedom"] == 1 and "p1" in mech["frame"]["has"]
    mesh, = mech["gear_meshes"]
    assert mesh["kind"] == "rack" and "still" not in mesh
    mo, = mech["motions"]
    car = next(r for r in mo["moves"] if "p11" in r["parts"])
    assert car["does"] == "slides" and abs(car["ldu_per_turn"] - 62.83) < 0.1 and {"p6", "p7", "p10"} <= set(car["parts"])
    d = json.loads(m.drive("p18", by=180))
    assert d["reached"] and abs(next(r for r in d["moves"] if "p11" in r["parts"])["moved"] - 31.42) < 0.2
    t = json.loads(m.travel("p18"))
    assert -245 < t["range"][0] < -220 and 220 < t["range"][1] < 245
    assert {t["ends"][0]["by"][0]["a"], t["ends"][0]["by"][0]["b"]} == {"p4", "p6"}
    # the carriage is exactly as wide as the room between the two posts of the pinion's shaft: no play
    tight = json.loads(m.drive("p18", by=200, clearance=True))["clearance"]["no_play_between"]["rows"]
    assert tight == [{"moving": ["p6"], "between": ["p12", "p15"], "across": "x"}]


def test_a_rubber_belt_round_two_pulleys(tmp_path, monkeypatch):
    """Two axles in a frame, a half bush on one for a small pulley and a wedge belt wheel on the other. A rubber
    belt is no part in the file, like a string: add_belt() notes it in the model and the two wheels are coupled
    rim to rim - where the belt lies is read off each part's shape (the bottom of the wheel's groove, 27.5 LDU;
    the bush's waist, 6.8), so the wheel makes 0.246 turns for one of the bush, the same way round; put on
    crossed, the other way. It is kept in the file and drawn in the pictures."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "belt_pulleys.ldr"))
    assert json.loads(m.mechanism())["gear_meshes"] == []
    r = json.loads(m.add_belt("drive", "p10", "p9"))
    assert r["round"] == ["p10", "p9"] and r["lies_at_radius_ldu"] == [6.8, 27.5] and "the same way round" in r["turns"]
    assert abs(r["axles_apart_ldu"] - 80.0) < 0.1 and 10.0 < r["belt_length_cm"] < 12.0 and "out_of_line" not in r
    mesh, = json.loads(m.mechanism())["gear_meshes"]
    assert mesh["kind"] == "belt" and mesh["belt"] == "drive" and "still" not in mesh
    d = json.loads(m.drive("p5", by=360))
    big = next(x for x in d["moves"] if "p9" in x["parts"])
    assert d["reached"] and abs(big["turned"] - 88.4) < 0.5 and abs(big["turns_per_turn"] - 0.2456) < 0.002
    assert r["band_relaxed_cm"][0] < r["belt_length_cm"] and json.loads(m.bom())["belts"]["rows"][0]["belt"] == "drive"
    ins = json.loads(m.make_instructions(out_dir=str(tmp_path / "ins")))        # the booklet's last page: the belt
    assert ins["strings_page"][0].startswith("belt drive: a rubber band round the 32123b (p10)")
    out = tmp_path / "belt.ldr"
    m.save_model(str(out))
    assert "0 !BRICKCAD BELT drive p10 p9" in out.read_text()
    m.open_model(str(out))
    assert json.loads(m.mechanism())["gear_meshes"][0]["belt"] == "drive"
    assert json.loads(m.remove_belt("drive"))["belts"] == []
    x = json.loads(m.add_belt("drive", "p10", "p9", crossed=True))
    assert "the other way round" in x["turns"]
    big = next(y for y in json.loads(m.drive("p5", by=360))["moves"] if "p9" in y["parts"])
    assert abs(big["turned"] + 88.4) < 0.5
    assert "picture" in json.loads(m.render_model(name="belt.png"))
    assert "error" in json.loads(m.add_belt("no", "p10", "p10"))


def test_a_trolley_hauled_out_and_back_by_two_strings(tmp_path, monkeypatch):
    """A carriage on two level rails and a cranked shaft over it; one string from the shaft over the brick at
    one end of the rails to the carriage, a second, wound the other way, over the brick at the other end. On
    level rails nothing brings a load back but another string: turned one way the shaft takes one in and lets
    the other out, and the carriage stands where the two balance (they never agree to the tenth of an LDU -
    one runs steeper than the other - and a little give is allowed them). It is hauled 9.7 LDU for a quarter
    turn, either way, and stops where it is pulled up against the end bricks."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "trolley_two_strings.ldr"))
    a = json.loads(m.add_string("out", "p20", "p6", over=["p4"], winds="+"))
    b = json.loads(m.add_string("back", "p20", "p7", over=["p5"], winds="-"))
    assert a["slides_on"] == b["slides_on"] and "level rails" in a["how"] and abs(a["drum_radius_ldu"] - 6.0) < 0.1
    one = json.loads(m.drive("p20", by=90))
    assert one["reached"] and [(x["name"], x["hauls"]) for x in one["strings"]] == [("out", "p6"), ("back", "p7")]
    assert all(abs(x["it_moves_ldu"] + 9.7) < 0.6 for x in one["strings"])
    other = json.loads(m.drive("p20", by=-90))
    assert all(abs(x["it_moves_ldu"] - 9.7) < 0.6 for x in other["strings"])
    t = json.loads(m.travel("p20"))
    assert -380 < t["range"][0] < -340 and 340 < t["range"][1] < 380
    assert "pulled p6 up against p4" in t["ends"][1]["why"] and "pulled p6 up against p5" in t["ends"][0]["why"]


def test_a_car_steered_by_rack_and_pinion(tmp_path, monkeypatch):
    """A roadster an agent built: a steering wheel, two 8-tooth gears, an upright shaft, a pair of bevels, a
    shaft to a 16-tooth pinion on the 1 x 7 rack (teeth over its middle 50 LDU only), the rack pinned between
    the arms of two steering knuckles, and a 1 x 4 plate that the arms meet at 49 degrees of the wheel either
    way. Its designer had to work three things out by hand, and each is said now: which way the wheels go for
    which way the hand turns (`steering`: the first version steered the wrong way round); that without the
    stop the pinion runs to the rack's last tooth (`rack_ends`); and that one plate stops both ways
    (stop_places(both_ways=True) finds the place it was put)."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "steer_roadster.mpd"))
    d = json.loads(m.drive("p57", by=-20))
    st = d["steering"]
    assert "p57 turned clockwise" in st["hand"] and st["wheels"] == ["p7", "p8"] and st["wheels_turn"].startswith("clockwise seen from above")
    assert st["says"].startswith("the wheels follow the hand") and "rack_ends" not in d
    # (driven by a shaft between, or by an arm of the linkage, the report is still the steering wheel's:
    # each shaft on the way turns its own way round)
    for between in ("p36", "p2"):
        via = json.loads(m.drive(between, by=20))["steering"]
        assert via["driven_here_through"] == between and via["hand"].startswith("p57 ") and via["says"] == st["says"]
    t = json.loads(m.travel("p57"))
    assert [round(abs(x)) for x in t["range"]] == [49, 49] and t["steering"]["says"].startswith("the wheels follow the hand")
    rack = next(b for b in t["bodies"] if "87761" in b["what"])
    assert rack["does"] == "moves" and rack["at_the_ends"][0] > 15 and "middle" in rack["at_the_ends_means"]
    m.remove_part("p41")                                  # the stop plate
    free = json.loads(m.travel("p57"))
    assert [round(abs(x)) for x in free["range"]] == [77, 77] and free["rack_ends"][0]["rack"] == "p6"
    assert free["rack_ends"][0]["teeth_left_ldu"] < 4.0 and "last tooth" in free["rack_ends"][0]["what"]
    assert any("last tooth of its rack" in x["what"] and x["racks"][0]["rack"] == "p6" for x in json.loads(m.review())["look_at"])
    both = json.loads(m.stop_places("p57", stop="3710", by=80, want=50, both_ways=True))
    row = both["places"][0]
    assert row["at"] == [0.0, 8.0, -10.0] and row["joins"] == ["p1"] and row["met_by"] == ["p3", "p2"]
    assert -52 < row["stops_it_at"][0] < -44 and 44 < row["stops_it_at"][1] < 52


def test_a_hook_follows_the_trolley_it_hangs_from(tmp_path, monkeypatch):
    """A tower crane an agent built: a trolley on two axles under the jib, hauled out and back by two strings
    wound opposite ways on one cranked shaft, and the hoist's string from a worm winch up the tower, over its
    top and over the trolley down to the hook. Driving the trolley's crank moved the trolley and left the hook
    where it was (it was hung before the trolley was moved; its string was left out of the reply): the strings
    that slide a load are followed first. The hook now goes with the trolley - and rises as the trolley runs
    out, the string's way having grown by what the trolley went."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "tower_crane.mpd"))
    mech = json.loads(m.mechanism())
    names = {x["name"]: x for x in mech["strings"]}
    assert set(names) == {"hoist", "trolley_in", "trolley_out"} and names["trolley_in"]["slides_on"] == names["trolley_out"]["slides_on"]
    assert "a negative `by` winds it in" in names["hoist"]["wound_by"] and "runs_through" not in names["hoist"]
    out = json.loads(m.drive("p88", by=-360))
    rows = {x["name"]: x for x in out["strings"]}
    assert out["reached"] and abs(rows["trolley_in"]["it_moves_ldu"] - 44.2) < 1.5 and rows["trolley_out"]["hauls"] == "p78"
    assert 30.0 < rows["hoist"]["load_rises_ldu"] < 45.0                         # the hook comes up as the trolley runs out
    back = json.loads(m.drive("p88", by=360))
    assert -45.0 < {x["name"]: x for x in back["strings"]}["hoist"]["load_rises_ldu"] < -25.0
    t = json.loads(m.travel("p88"))
    assert t["range"][0] is not None and t["range"][1] is not None and 1000 < t["range"][1] - t["range"][0] < 1300


def test_a_differential_is_named_and_its_law_given(tmp_path, monkeypatch):
    """A differential in its frame: the casing (28 teeth, turned by a 20-tooth pinion) carries one bevel between
    the bevels of two half-shafts. Two freedoms: mechanism() lists the second with the first one's driver
    held (one side against the other - it used to show the whole axle going round a second time), and
    `differentials` names the carrier, what it carries, the two sides and the law between the three, found
    by holding one and turning another. drive() shows the two sides going alike and says that this is one
    way of sharing (`through_a_differential`); with a side or the pinion held the other ways follow."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "differential.ldr"))
    assert json.loads(m.check())["ok"]
    mech = json.loads(m.mechanism(ground="p1"))
    assert mech["degrees_of_freedom"] == 2 and len(mech["motions"]) == 2
    d = mech["differentials"][0]
    assert d["carrier"] == "p2" and d["carries"] == ["p5"] and d["between"] == ["p6", "p7"]
    assert d["with_the_carrier_held"] == "p7 turns -1 for each turn of p6" and "mean of the two sides" in d["law"]
    assert d["carrier_turned_by"] == {"part": "p8", "teeth": [20, 28]} and d["says"].startswith("a differential")
    first, second = mech["motions"]
    assert "with_held" not in first["drive"] and second["drive"]["with_held"] == [first["drive"]["part"]]
    by = lambda mo, p: next(r for r in mo["moves"] if p in r["parts"])
    assert by(first, "p2")["ratio"] == "1" and by(first, "p8")["ratio"] == "-7/5"
    assert by(second, "p2")["ratio"] == "1/2" and by(second, "p8")["ratio"] == "-7/10"
    row = lambda out, p: next(r for r in out["moves"] if p in r["parts"])
    out = json.loads(m.drive("p8", by=360, ground="p1"))
    assert row(out, "p6")["ratio"] == "-5/7" and row(out, "p7")["ratio"] == "-5/7"
    assert out["through_a_differential"][0]["between"] == ["p6", "p7"] and "alike" in out["through_a_differential"][0]["shown"]
    out = json.loads(m.drive("p8", by=360, ground="p1", hold=["p7"]))
    assert row(out, "p6")["ratio"] == "-10/7" and "through_a_differential" not in out
    out = json.loads(m.drive("p6", by=360, ground="p1", hold=["p8"]))
    assert row(out, "p7")["ratio"] == "-1" and "through_a_differential" not in out


def test_which_way_a_fan_blows(tmp_path, monkeypatch):
    """A hand-cranked fan an agent built (crank, rubber belt, a three-blade propeller): its designer could
    not tell from the tools which way it would blow. The blades' set is read off the part's shape - the
    mean of (n.t)(n.a) over the faces that lie askew to both the axis and their way round it, half the sine
    of twice the blade angle - and drive() says which way the air goes for the way it is turned."""
    import numpy as np
    from brickcad import mcp_server as m
    from brickcad.motion import blade_pitch
    # one flat blade, 20 to 40 LDU out along +x, set at 30 degrees to the plane it turns in (about z): turning
    # by the right hand about +z its leading face looks toward +y and +z, and sends the air along +z
    b = math.radians(30)
    lead = np.array([0.0, math.cos(b), -math.sin(b)])              # along the blade's chord
    tris = []
    for i in range(8):                                             # (in strips: a blade reaches out from its hub)
        x0, x1 = 20.0 + 2.5 * i, 22.5 + 2.5 * i
        quad = [np.array([x0, 0, 0]) - 8 * lead, np.array([x1, 0, 0]) - 8 * lead,
                np.array([x1, 0, 0]) + 8 * lead, np.array([x0, 0, 0]) + 8 * lead]
        tris += [[quad[0], quad[1], quad[2]], [quad[0], quad[2], quad[3]]]
    tris = np.array(tris)
    pitch, area = blade_pitch(tris, [0, 0, 0], [0, 0, 1])
    assert pitch == pytest.approx(0.5 * math.sin(2 * b), abs=0.02) and area == pytest.approx(320.0, abs=1.0)
    assert blade_pitch(tris[:, ::-1], [0, 0, 0], [0, 0, 1])[0] == pytest.approx(pitch)       # either winding
    # (like a screw's hand it does not depend on which end the axis is named from - the air goes with
    # sign(pitch x turn) along that axis either way - and the mirror image has the other hand)
    assert blade_pitch(tris, [0, 0, 0], [0, 0, -1])[0] == pytest.approx(pitch)
    assert blade_pitch(tris * np.array([1.0, 1.0, -1.0]), [0, 0, 0], [0, 0, 1])[0] == pytest.approx(-pitch)
    flat = tris * np.array([1.0, 1.0, 0.0])                        # the same blade laid flat in its plane
    assert blade_pitch(flat, [0, 0, 0], [0, 0, 1]) == (0.0, 0.0)
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "belt_fan.mpd"))
    out = json.loads(m.drive("p14", by=360))
    assert out["blows"][0]["part"] == "p24" and out["blows"][0]["blows"] == "toward +z"
    assert 15 <= out["blows"][0]["blades_set_at_deg"] <= 30
    assert json.loads(m.drive("p14", by=-360))["blows"][0]["blows"] == "toward -z"
    # (nothing of the kind where no fan turns)
    m.open_model(str(FIX / "steer_roadster.mpd"))
    assert "blows" not in json.loads(m.drive("p57", by=20))


def test_a_table_lying_in_a_channel_under_its_pinion(tmp_path, monkeypatch):
    """A plate with a rack on it, lying on two tiles between two walls, a pinion over the rack and a brick
    across each end of the channel: no connector joins the table to anything. The rack in mesh makes it one
    of the model's motions (the pinion's travel ends where the table meets the end bricks), and it is still
    a piece that lies loose - `lies_loose` says how the faces round it hold it (the pinion it meshes with is
    no wall to it), and review() takes a piece shut in on all sides for what it is: a slider in its guide,
    noted, not a fault to mend."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "table_in_a_channel.ldr"))
    c = json.loads(m.check())
    assert c["pieces"] == 2 and c["loose"] == [["p6", "p7"]] and c["n_collisions"] == 0
    mech = json.loads(m.mechanism())
    row = mech["lies_loose"]["pieces"][0]
    assert row["parts"] == ["p6", "p7"] and row["slides_along"] == "x" and 39.0 <= row["travel_ldu"] <= 42.0
    assert row["verdict"].startswith("a slider held by faces only") and "above keeps it in" in row["verdict"]
    assert "a rack in mesh" in row["moved_by"] and row["rests_on"] == ["p2", "p3"]
    t = json.loads(m.travel("p9"))
    assert [round(abs(x)) for x in t["range"]] == [117, 117] and {e["by"][0]["b"] for e in t["ends"]} == {"p11", "p12"}
    table = next(b for b in t["bodies"] if "3795" in b["what"])
    assert table["does"] == "slides" and abs(table["at_the_ends"][0]) == pytest.approx(20.4, abs=0.3)
    r = json.loads(m.review())
    assert not any("pieces" in x["what"] for x in r["must_fix"])
    note = next(x for x in r["look_at"] if "joined to nothing, shut in by the faces" in x["what"])
    assert note["pieces"][0]["parts"] == ["p6", "p7"]
    # without the bricks at the ends it runs out of its guide: that is a fault again
    m.remove_part("p11")
    r = json.loads(m.review())
    fix = next(x for x in r["must_fix"] if "pieces" in x["what"])
    assert "runs out of its guide" in fix["how_each_lies"][0]["verdict"]


def test_a_knob_turns_a_differential_all_the_way_round(tmp_path, monkeypatch):
    """A rear-drive car an agent built: a knob at the tail, a shaft, a 20-tooth bevel on the 28-tooth ring of a
    differential, two half-shafts with a wheel each. As the files draw the two gears their teeth run up to
    1.2 LDU into each other at some point of the turn, where 0.9 counts as a clash: the knob was stopped
    after 15 degrees "by" the gear it drives, and check() called the pair a collision once turned. Teeth in
    mesh are let 1.5 LDU into each other. The part's sheet says where the side gears go (no connector of the
    housing does), where a crossing axle goes as a point, and how much room the housing needs to turn."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "diff_car.mpd"))
    row = lambda out, p: next(r for r in out["moves"] if p in r["parts"])
    for by in (360, -360):
        out = json.loads(m.drive("p20", by=by))
        assert out["reached"] and "stopped" not in out
        assert row(out, "p9")["turned"] == pytest.approx(row(out, "p14")["turned"], abs=0.2) and abs(row(out, "p9")["turned"]) > 250
        assert out["through_a_differential"][0]["carrier"] == "p5"
    held = json.loads(m.drive("p9", by=90, hold=["p20"]))
    assert row(held, "p14")["turned"] == pytest.approx(-90.0, abs=0.2)
    json.loads(m.drive("p20", by=15, apply=True))                    # where the teeth are deepest into each other
    c = json.loads(m.check())
    # (the pair was listed as "tight" while the band the housing's teeth are looked for in lay about the pin of
    # its inner bevels; about its own axle every contact of the two gears is in their teeth - a mesh)
    assert c["ok"] and c["n_collisions"] == 0
    info = json.loads(m.part_info("62821"))
    assert info["turning_room"]["about_each_axle"][0]["radius"] == 36.0
    assert info["gear"]["crossing_axle_at"] == {"12_teeth": [0.0, 0.0, 10.0], "20_teeth": [0.0, 0.0, 0.0]}
    assert info["takes_inside"]["side_gears_at"] == [[0.0, 0.0, 17.0], [0.0, 0.0, -17.0]]


def test_a_scissor_lift_goes_the_whole_stroke_of_its_actuator(tmp_path, monkeypatch):
    """A two-stage scissor lift an agent built: a crank on a linear actuator, the lower arms' feet on its
    piston, under the deck a rail with one cross block fixed and one sliding. One long drive of the crank
    "could go no further: its parts would have to stretch" at -8785 degrees, travel() said -9460, two drives
    one after the other got there - and the place moved with the step size. The joint rows of a slider took
    each body's speed at its own point of the joint: once the block had gone 90 LDU along the rail those two
    points were 90 LDU apart, the slope the pull-back worked with was off by that much times the turning,
    and it ran away. Both speeds are taken at one point now: the lift goes the whole 100 LDU of the screw,
    the deck 192 LDU straight down from where it is drawn, level all the way."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "scissor_lift.mpd"))
    t = json.loads(m.travel("p12"))
    assert t["range"][1] == 0.0 and -9600.5 <= t["range"][0] <= -9580.0
    assert all("end of its travel (100 LDU" in e["why"] for e in t["ends"])
    deck = next(b for b in t["bodies"] if "3028" in b["what"])
    assert deck["does"] == "slides" and abs(deck["along"][1]) == 1.0                 # straight up and down: level
    assert abs(deck["at_the_ends"][0]) == pytest.approx(191.8, abs=0.5)
    # ... which is what Pythagoras gives for two stages of 200-LDU arms whose feet go from 80 LDU apart to
    # 80 + the piston's way: the solver's answer to a hundredth of an LDU
    piston = 3.75 * abs(t["range"][0]) / 360.0
    paper = 2 * (math.sqrt(200 ** 2 - 80 ** 2) - math.sqrt(200 ** 2 - (80 + piston) ** 2))
    assert abs(deck["at_the_ends"][0]) == pytest.approx(paper, abs=0.05)
    assert t["stands"]["all_the_way"] and "screw of the actuator" in t["gravity"]["let_go"]
    out = json.loads(m.drive("p12", by=-9460))
    assert out["reached"] and "stopped" not in out and out["through_actuator"]["piston_went_ldu"] == pytest.approx(98.5, abs=0.2)
    beam = next(x["id"] for x in json.loads(m.list_parts())["parts"] if x["part"] == "32525")
    arm = json.loads(m.drive(beam, by=5))                                             # an arm, pushed by hand
    assert arm.get("locked") and "held_by_actuator" in arm


def test_a_wiper_linkage_and_an_excavator_arm(tmp_path, monkeypatch):
    """Two designs agents built on the tools of 2 December. A wiper: a crank that goes all the way round, a
    rod to an L-shaped lever, a beam joining two levers into a parallelogram - both arms sweep the same 91.7
    degrees, to and fro. An excavator arm: boom and stick each on a mini linear actuator hung on the axle
    that also drives it through a pair of bevels; the input inside each actuator, with its bevel, is part
    of the actuator and no piece that "lies loose and would fall"."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "wiper.mpd"))
    mech = json.loads(m.mechanism())
    assert mech["degrees_of_freedom"] == 1 and len(mech["motions"]) == 1
    out = json.loads(m.drive(mech["motions"][0]["drive"]["part"], by=360))
    assert out["reached"] and "stopped" not in out
    arms = [r for r in out["moves"] if r["does"] == "swings" and "11478" in r["what"]]
    assert len(arms) == 2 and all(abs(r["between"][1] - r["between"][0]) == pytest.approx(91.7, abs=0.5) for r in arms)
    assert arms[0]["between"] == arms[1]["between"]
    m.open_model(str(FIX / "excavator_arm.mpd"))
    mech = json.loads(m.mechanism())
    assert "lies_loose" not in mech and len(mech["actuators"]["actuators"]) == 2 and mech["degrees_of_freedom"] == 2
    sweeps = []
    for mo in mech["motions"]:
        t = json.loads(m.travel(mo["drive"]["part"]))
        assert all("end of its travel" in e["why"] for e in t["ends"]) and t["stands"]["all_the_way"]
        bucket = next(b for b in t["bodies"] if "24120" in b["what"])
        sweeps.append(abs(bucket["at_the_ends"][1] - bucket["at_the_ends"][0]))
    assert sorted(round(x) for x in sweeps) == [52, 60]


def test_an_arm_on_one_pin_between_two_faces_does_not_flap(lib, analyzer):
    """A beam on one smooth pin in the side of a brick, lying along it under a plate that reaches out over it
    and on the studs of a plate that comes out under it. By its joint alone it would swing on the pin; the
    faces hold it both ways (an official hot rod's steering arm lies so between its axle and its track rod,
    and taken to flap there, its steering stood still at 0 degrees). mechanism() lists it as held, with what is
    in its way each way; it is no longer something that turns freely; driving it says why it stays. With the
    plate over it gone it swings up and over, down to the lower plate from the other side."""
    s = Session.open(FIX / "arm_between_faces.ldr", lib=lib, analyzer=analyzer)
    m = s.mechanism()
    row, = m["held_by_faces"]["parts"]
    assert row["parts"] == ["p5"] and row["hangs_on"] == "p1" and row["in_the_way"] == [["p2"], ["p3"]]
    assert m["degrees_of_freedom"] == 0 and not m.get("turns_freely")
    d = s.drive("p5", 20)
    assert d["done"] == 0.0 and "the parts in its way" in d["locked"]
    assert d["held_by_faces"]["in_the_way"] == [["p2"], ["p3"]]
    s.remove("p2")
    m = s.mechanism()
    assert "held_by_faces" not in m and [r["part"] for r in m["turns_freely"]] == ["p5"]
    t = s.travel("p5")
    assert t["range"][0] < -170 and t["range"][1] <= 2.0


def test_a_gear_drawn_a_step_off_its_axle_is_on_it(lib, analyzer):
    """Two axles between two beams, an 8-tooth gear on one and a 24-tooth gear on the other - drawn 2 LDU off
    its axle, as 42082's file has the gear that carries its one motor's whole lower path (and a second in the
    slewing train): no joint was found, the gear turned free in the air, and the motor reached neither the
    outriggers nor the slewing ring - with nothing said. The joint is found and listed as misaligned, 2.0 off
    and not holding (a builder's own model has to be put right); the mechanism reads the gear as on its axle
    and about the axle's line, so that the axle turns a third of a turn for one of the other - not the 126
    degrees a gear going round off its centre gives - and says which gears it read so."""
    s = Session.open(FIX / "gear_drawn_off_its_axle.ldr", lib=lib, analyzer=analyzer)
    c = s.check()
    assert [(j["a"], j["b"], j["kind"], j["off"], j["holds"]) for j in c["approximate_joints"]] == [("p2", "p5", "axle", 2.0, False)]
    assert [(r["a"], r["b"], r["off"]) for r in c["misaligned"]] == [("p2", "p5", 2.0)]
    m = s.mechanism()
    assert m["read_as_on_their_shafts"]["parts"] == ["p5"] and "assumed" not in m and m["degrees_of_freedom"] == 1
    d = s.drive("p3", 360, collisions=False)
    row = _row(d, "p2")
    assert "p5" in row["parts"] and row["ratio"] == "-1/3" and row["turned"] == pytest.approx(-120.0, abs=0.01)
    # put right (snap), it is the same train with nothing left to say
    s.snap("p5")
    c = s.check()
    assert not c.get("approximate_joints") and not c.get("misaligned")
    m = s.mechanism()
    assert "read_as_on_their_shafts" not in m and m["degrees_of_freedom"] == 1
    assert _row(s.drive("p3", 360, collisions=False), "p2")["ratio"] == "-1/3"


def test_a_small_piece_joined_to_nothing_stops_no_motion(lib, analyzer, tmp_path, monkeypatch):
    """The same arm with the plate over it drawn two studs out - on no stud of the brick, joined to nothing. An
    official file has such pieces by the dozen (a bush with no axle through it, a part whose connectors are
    not known), and each was a wall: 42043's bed tipped 0.8 degrees of 59 and stopped against a loose bush
    inside it, 42110's bonnet "could not swing" for its own top. A small loose piece holds nothing by its faces
    and ends no travel; what the motion went through is listed with where it was first met. A large one (over
    30 parts; over 3 here, for a stack of 4 plates) stands where it is drawn, stops the arm, and is named as
    joined to nothing."""
    from brickcad import motion
    base = (FIX / "arm_between_faces.ldr").read_text().splitlines()
    i2 = base.index("0 !BRICKCAD ID p2") + 1
    assert base[i2].startswith("1 72 0 -8 10 ")
    base[i2] = base[i2].replace("1 72 0 -8 10 ", "1 72 0 -8 30 ")
    small = tmp_path / "small.ldr"
    small.write_text("\n".join(base) + "\n")
    s = Session.open(small, lib=lib, analyzer=analyzer)
    assert "p2" in {p for piece in s.check()["loose"] for p in (piece if isinstance(piece, list) else [piece])}
    m = s.mechanism()
    assert "held_by_faces" not in m and [r["part"] for r in m["turns_freely"]] == ["p5"]
    t = s.travel("p5")
    assert t["range"][0] < -170 and t["range"][1] <= 2.0
    met = t["ends"][0]["through_loose_parts"]
    assert [r["part"] for r in met] == ["p2"] and met[0]["met_by"] == "p5" and "Plate" in met[0]["what"]
    d = s.drive("p5", -90)
    assert d["reached"] and "stopped" not in d
    assert d["through_loose_parts"]["n"] == 1 and "no joint ties" in d["through_loose_parts"]["what"]
    # a stack of 4 plates standing in the arm's way further round (and two more plates under the frame, which
    # is the larger assembly then: what the model is looked at against is no loose piece, whatever its size)
    monkeypatch.setattr(motion, "LOOSE_SMALL", 3)
    rows = base[:base.index("0 STEP")]
    for i in range(4):
        rows += [f"0 !BRICKCAD ID p{10 + i}", f"1 14 -60 {-60 - 8 * i} 30 1 0 0 0 1 0 0 0 1 3022.dat"]
    for i in range(2):
        rows += [f"0 !BRICKCAD ID p{20 + i}", f"1 72 0 {32 + 8 * i} 10 1 0 0 0 1 0 0 0 1 3020.dat"]
    large = tmp_path / "large.ldr"
    large.write_text("\n".join(rows + ["0 STEP", "0 NOFILE", ""]))
    s = Session.open(large, lib=lib, analyzer=analyzer)
    d = s.drive("p5", -200)
    assert not d["reached"] and -140 < d["stopped"]["at"] < -90
    by = {r["a"] for r in d["stopped"]["by"]} | {r["b"] for r in d["stopped"]["by"]}
    stack = {f"p{10 + i}" for i in range(4)}
    assert "p5" in by and by - {"p5"} <= stack and by & stack
    note = d["stopped"]["a_piece_joined_to_nothing"]
    assert "4 parts" in note and sorted(by & stack)[0] in note
    assert [r["part"] for r in d["through_loose_parts"]["parts"]] == ["p2"]


def test_a_step_of_the_analysis_that_fails_is_named_in_the_reply(lib, analyzer, monkeypatch):
    """The steps that read the faces of the parts are each left out when they fail, so that one fault does
    not take the whole reply with it - and one did fail, unseen, on every model in which a body has two
    joints of a kind to another: nothing said that the bodies the faces hold had not been looked for. A
    step left out is named in the reply, with its error, and the rest is as without that step."""
    from brickcad import motion
    s = Session.open(FIX / "arm_between_faces.ldr", lib=lib, analyzer=analyzer)

    def broken(*a, **k):
        raise ValueError("no such thing")
    monkeypatch.setattr(motion, "_held_by_faces", broken)
    m = s.mechanism()
    assert "held_by_faces" not in m and [r["part"] for r in m["turns_freely"]] == ["p5"]
    assert m["not_looked_at"]["steps"] == [{"step": "bodies held by faces", "error": "ValueError('no such thing')"}]
    assert "fault of the tool" in m["not_looked_at"]["what"]


def test_what_faces_hold_on_a_turning_axle_stays_while_the_axle_turns(lib, analyzer):
    """A beam on an axle by a round hole, between the same two plates: the axle (with a gear for a knob) turns in
    the brick and in the beam. The beam is held against the frame, not against the axle it hangs on - the axle
    goes on round, the beam stays (a tower clock's dial, held in its wall, with the hands' shaft through it:
    made one piece with the shaft, it stopped the clock)."""
    s = Session.open(FIX / "beam_on_a_turning_axle.ldr", lib=lib, analyzer=analyzer)
    m = s.mechanism(ground="p1")
    row, = m["held_by_faces"]["parts"]
    assert row["parts"] == ["p5"] and row["against"] == "the frame" and row["in_the_way"] == [["p2", "p3"], ["p2", "p3"]]
    assert m["degrees_of_freedom"] == 1 and [r["part"] for r in m["turns_freely"]] == ["p4"]
    t = s.travel("p6", ground="p1")
    assert t["range"] == [None, None] and [b["parts"] for b in t["bodies"]] == [["p4", "p6", "p7"]]
    d = s.drive("p5", 20, ground="p1")
    assert d["done"] == 0.0 and d["held_by_faces"]["against"] == "the frame"


def test_a_shock_absorber_placed_as_two_parts_is_a_strut(lib, analyzer):
    """The old shock absorber's piston rod and cylinder standing in a model as two parts, the rod in its tube
    6 LDU in from fully out: no connector joins them, and each flapped on its own pin. Found by the complete
    part LDraw has of the two, they slide in each other - 6 LDU back out, 14 further in. Out of line they do
    not."""
    from brickcad import motion
    s = Session.new("strut", lib=lib, analyzer=analyzer)
    cyl = s.add("4255", 71, m=_m([0, 0, 0]))
    pis = s.add("4254", 0, m=_m([0, 104, 0]))
    mech, insts, owners, _, _ = motion.build(s)
    r, = [r for r in mech.rels if r.kind == "pri"]
    assert {owners[r.pa], owners[r.pb]} == {cyl, pis} and r.lim == pytest.approx((-6.0, 14.0))
    assert owners[r.pa] == pis and np.allclose(r.u, [0, -1, 0])               # the piston goes in toward the cylinder
    s.move(pis, m=_m([0, 104, 8]))
    assert not [r for r in motion.build(s)[0].rels if r.kind == "pri"]


def test_a_rack_its_joints_do_not_guide_slides_where_the_faces_keep_it(tmp_path, monkeypatch):
    """The table in its channel again, with a block on its end and a beam hung on a pin in the block: now the
    rack's body is joined to something - a beam that guides nothing - and is no longer "held by nothing",
    which is how official steering racks are drawn (a link on a ball at either end, the rack lying between
    beams). By its joints it could lift and yaw; the pinion turned 6 degrees and the table, askew, was
    against a wall. The faces behind it and on both sides are in its way within 2 LDU: it slides along its
    length against the frame, and the pinion's travel ends where the beam meets the end brick one way and
    the pin reaches the pinion the other."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "rack_with_a_beam_in_a_channel.ldr"))
    assert json.loads(m.check())["n_collisions"] == 0
    mech = json.loads(m.mechanism())
    row = mech["racks_on_faces"]["racks"][0]
    assert mech["racks_on_faces"]["n"] == 1 and row["rack"] == "p7" and row["against"] == "the frame"
    assert row["along"] == [1.0, 0.0, 0.0] and row["in_the_way"]["behind"] == ["p2", "p3"]
    assert {"side", "other_side"} <= set(row["in_the_way"])
    assert mech["degrees_of_freedom"] == 2 and len(mech["motions"]) == 1
    assert [x["part"] for x in mech["turns_freely"]] == ["p16"]
    t = json.loads(m.travel("p10"))
    assert t["range"][0] == pytest.approx(-117, abs=2) and t["range"][1] == pytest.approx(162, abs=3)
    assert [{e["by"][0]["a"], e["by"][0]["b"]} for e in t["ends"]] == [{"p11", "p16"}, {"p10", "p14"}]
    table = next(b for b in t["bodies"] if "3795" in b["what"])
    assert table["does"] == "slides" and table["at_the_ends"] == pytest.approx([20.4, -28.3], abs=0.4)
    # with a wall gone the faces keep it on one side only and behind: still its guide (two of the three)
    m.remove_part("p5")
    assert json.loads(m.mechanism())["racks_on_faces"]["n"] == 1
    # with the tiles under it gone as well nothing but one wall is left: no guide is claimed
    m.remove_part("p2"); m.remove_part("p3")
    assert "racks_on_faces" not in json.loads(m.mechanism())


def test_a_rack_in_its_housing_slides_in_it(tmp_path, monkeypatch):
    """An outrigger's rack in its housing, a pinion on its teeth. The part data joins the two by a square bar
    in a square sleeve, sliding and locked against turning: read like an axle in its cross hole they were one
    piece - in an official set the housing also carries the pinion's bearings, the pinion could not move the
    rack, and the two went round together until the housing met the frame. A square bar in a square sleeve is
    a slider: the pinion drives it a pitch circle's length per turn, and it is not a shaft come loose."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "rack_in_its_housing.ldr"))
    assert json.loads(m.check())["n_collisions"] == 0
    mech = json.loads(m.mechanism())
    sl = mech["slides_in_a_sleeve"]
    assert sl["n"] == 1 and sl["pairs"][0]["bar"] == "p2" and sl["pairs"][0]["sleeve"] == "p1"
    assert "racks_on_faces" not in mech and "can_slide_out" not in mech
    assert mech["degrees_of_freedom"] == 1 and len(mech["motions"]) == 1
    mo = mech["motions"][0]
    assert mo["drive"]["part"] == "p3"
    rack = next(b for b in mo["moves"] if b["parts"] == ["p2"])
    assert rack["does"] == "slides" and abs(abs(rack["ldu_per_turn"]) - 94.25) < 0.1
    t = json.loads(m.travel("p3"))
    assert abs(t["range"][0] + 14.0) <= 1.5                          # the rack's shoulder meets the housing
    assert {t["ends"][0]["by"][0]["a"], t["ends"][0]["by"][0]["b"]} == {"p1", "p2"}
    assert next(b for b in t["bodies"] if b["parts"] == ["p2"])["does"] == "slides"
    # without its pinion the rack stays where it is put, and can be slid by hand
    m.remove_part("p3")
    mech = json.loads(m.mechanism())
    assert mech["degrees_of_freedom"] == 0 and "can_slide_out" not in mech
    assert mech["slides_in_a_sleeve"]["pairs"][0]["nothing_stops_it_toward"] == [[-1.0, 0.0, 0.0]]
    d = json.loads(m.drive("p2", by=-30, slide=True))
    assert d["reached"] and d["moves"][0]["does"] == "slides"


def test_a_worm_lying_along_a_rack_runs_it_out_and_holds_it(tmp_path, monkeypatch):
    """A telehandler's boom, a loader's counterweight, an outrigger: a rack in its housing with a worm lying
    along it, the thread in the rack's teeth. One turn of the worm moves the rack one tooth (7.85 LDU), and
    the rack cannot be pushed: the worm holds it. (No such mesh was known: with the rack free in its sleeve
    half an official model slid loose along it.)"""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "rack_run_out_by_a_worm.ldr"))
    mech = json.loads(m.mechanism())
    mesh = mech["gear_meshes"][0]
    assert (mesh["a"], mesh["b"], mesh["kind"], mesh["teeth"]) == ("p3", "p2", "worm", ["worm", "rack"])
    assert "moves the rack 7.85 LDU" in mesh["thread"] and "still" not in mesh and "jammed" not in mesh
    assert mech["degrees_of_freedom"] == 1 and mech["motions"][0]["drive"]["part"] == "p3"
    rack = next(b for b in mech["motions"][0]["moves"] if b["parts"] == ["p2"])
    assert rack["does"] == "slides" and abs(abs(rack["ldu_per_turn"]) - 7.854) < 0.01
    d = json.loads(m.drive("p3", by=720))
    assert d["reached"] and abs(abs(next(x for x in d["moves"] if x["parts"] == ["p2"])["moved"]) - 15.71) < 0.05
    d = json.loads(m.drive("p2", by=-20, slide=True))
    assert d["done"] == 0.0 and "a worm holds it" in d["locked"] and "its rack: p2" in d["locked"]
    assert d["held_by_worm"] == {"worm": "p3", "gear": "p2"}
    t = json.loads(m.travel("p3"))                          # several turns each way, to where the rack ends
    assert t["range"][0] < -1800 and t["range"][1] > 3600
    ends = next(b for b in t["bodies"] if b["parts"] == ["p2"])["at_the_ends"]
    assert ends[0] > 40 and ends[1] < -90
    # what turns ON the rack is not held by the worm: a lever on a pin of the rack is on the rack's side of it,
    # and moves without asking the worm to turn (an official wheel loader's steering, in the chassis its worm
    # runs out along a rack, was "held by a worm")
    pin = json.loads(m.attach("2780", "Black", onto=["p2"]))["id"]
    lever = json.loads(m.attach("32316", "Red", onto=[pin]))["id"]
    d = json.loads(m.drive(lever, by=30))
    assert d["reached"] and d["done"] == 30.0 and not d.get("locked")
    assert "warning" not in json.loads(m.drive(lever, by=30, through_worm=True))
    d = json.loads(m.drive("p2", by=-20, slide=True))                   # the rack itself: held as before
    assert d["done"] == 0.0 and "a worm holds it" in d["locked"]


def test_a_part_joined_to_nothing_that_sits_on_a_body_goes_with_it(tmp_path, monkeypatch):
    """A trim blade on the stud end of a half pin: the part has no connector data, so nothing joins it to the
    pin it sits on. Left standing where it was drawn, it was in the way of the very body it sits on - an
    official wheel loader's sliding rear body "rested against" the twelve blades on its own wheels and went
    nowhere. A single part joined to nothing, with the faces of one body round it, goes with that body - and
    is still said to be joined to nothing."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("t")
    frame = json.loads(m.add_part("32524", "Black", at=[0, 0, 0]))["id"]
    pin = json.loads(m.attach("2780", "Black", onto=[frame]))["id"]
    arm = json.loads(m.attach("32316", "Red", onto=[pin]))["id"]
    half = json.loads(m.attach("4274", "Light_Bluish_Grey", onto=[arm]))
    Mp = np.eye(4)
    Mp[:3, :3], Mp[:3, 3] = np.array(json.loads(m.inspect_part(half["id"]))["rot"]), half["at"]
    rel = np.eye(4)                                    # how the blade 28220 sits on a half pin's end
    rel[:3, :3], rel[:3, 3] = [[0.0, 0.0, -1.0], [-0.5, 0.866, 0.0], [0.866, 0.5, 0.0]], [-2.0, 0.0, 0.0]
    Ms = Mp @ rel
    blade = json.loads(m.add_part("28220", "Red", at=[round(float(v), 3) for v in Ms[:3, 3]],
                                  rot=[round(float(v), 4) for v in Ms[:3, :3].reshape(-1)]))
    assert blade["verdict"]["joined"] == {} and not blade["verdict"]["collisions"]
    mech = json.loads(m.mechanism(ground=frame))
    assert mech["carried_along"]["parts"] == [{"part": blade["id"], "on": half["id"]}]
    assert "lies_loose" not in mech and "assemblies" not in mech
    t = json.loads(m.travel(arm, ground=frame))                        # nothing of its own is in the arm's way
    assert t["range"] == [None, None]
    d = json.loads(m.drive(arm, by=40, ground=frame, apply=True))
    assert d["reached"] and d["applied"]
    at_half, at_blade = json.loads(m.inspect_part(half["id"]))["at"], json.loads(m.inspect_part(blade["id"]))["at"]
    assert abs(at_half[0]) > 5 and abs(at_blade[0] - at_half[0]) < 0.01 and abs(at_blade[2] - at_half[2]) < 0.01
    assert json.loads(m.check())["pieces"] == 2                        # (joined to nothing all the same)
    # a loose part with nothing round it stays where it is, and is said to lie loose
    far = json.loads(m.add_part("3001", "Blue", at=[300, 0, 300]))["id"]
    mech = json.loads(m.mechanism(ground=frame))
    assert [r["part"] for r in mech["carried_along"]["parts"]] == [blade["id"]]
    assert any(far in p["parts"] for p in mech["lies_loose"]["pieces"])


def test_travel_goes_the_longer_way_only_when_the_short_one_found_no_stop(monkeypatch):
    """travel() of a pinion looks one turn each way, and follows a rack that runs further than that to its end -
    but only when nothing stopped the first turn. (With all six turns swept from the start, a sweep on which
    parts are pushed aside is looked at every 24 degrees: an official truck's steering, which ends 8 degrees
    from where it stands, was said to end at once.)"""
    from brickcad import motion
    calls, stops = [], {}

    def fake(s, part, by, **kw):
        calls.append(by)
        head = dict(driver=dict(part=part, mode="turn"), unit="degrees")
        moves = [dict(parts=["p1"], n=1, what="rack", does="slides", ldu_per_turn=62.832, slid=0.0),
                 dict(parts=["p2"], n=1, what="pinion", does="turns", turns_per_turn=1.0, turned=by)]
        st = None if kw.get("collisions") is False else stops.get((1 if by > 0 else -1, abs(by)))
        if st is None:
            return dict(head, moves=moves, reached=True, done=by)
        return dict(head, moves=moves, done=st, stopped=dict(at=st, by=[dict(a="p1", b="p9")]))
    monkeypatch.setattr(motion, "drive", fake)
    # stopped within the first turn both ways: the six turns are never asked for
    stops.update({(-1, 360.0): -8.0, (1, 360.0): 8.0})
    t = motion.travel(None, "p2")
    assert t["range"] == [-8.0, 8.0] and calls == [1.0, -360.0, 360.0]
    # nothing in the first turn one way: on to the six turns that way, and where that ends is the end
    calls.clear(); stops.clear(); stops.update({(-1, 360.0): -8.0, (1, 2160.0): 1000.0})
    t = motion.travel(None, "p2")
    assert t["range"] == [-8.0, 1000.0] and calls == [1.0, -360.0, 360.0, 2160.0]
    # the long way, looked at more coarsely, ends short of where the short one went clear: it ends where the
    # short one got to, by what the long one met; the other way nothing stops it in all six turns
    calls.clear(); stops.clear(); stops.update({(1, 2160.0): 336.0})
    t = motion.travel(None, "p2")
    assert t["range"] == [None, 360.0] and t["ends"][1]["by"] == [{"a": "p1", "b": "p9"}]
    assert t["ends"][0]["free"].startswith("no stop in 6 turns")
    assert calls == [1.0, -360.0, -2160.0, 360.0, 2160.0]


def test_joints_are_compared_as_objects():
    """One joint is one object. Compared field by field, two joints of the same two bodies and kind went on to
    compare their points - arrays - and `joint in a_list` raised, inside a step that was left out whole when it
    failed: every body the faces hold was lost in a model in which one body had two axles to another."""
    from brickcad.gears import Mesh
    from brickcad.kinematics import Rel, Screw
    a = Rel(1, 2, "cyl", np.zeros(3), np.array([1.0, 0.0, 0.0]), 5, 6)
    b = Rel(1, 2, "cyl", np.zeros(3), np.array([1.0, 0.0, 0.0]), 5, 6)
    assert a != b and a in [b, a] and b not in [a] and [b, a].index(a) == 1
    assert len({a, b}) == 2
    for cls in (Rel, Screw, Mesh):
        assert cls.__eq__ is object.__eq__


def test_a_rack_carried_on_two_levers_is_not_put_on_a_straight_line(tmp_path, monkeypatch):
    """A steering rack on two equal levers - the arms of a parallelogram - lying on a frame, a beam beside it.
    Against the frame its joints leave it one motion: along its length, swinging a little toward the levers'
    pivots as it goes. The faces under it and beside it are within 2 LDU, and when the frame itself can move
    (here: on one pin over the beam that is said to stand still; in an official wheel loader, a chassis that
    a worm runs out) the rack has more than one freedom in all - so it was taken to slide on a straight line
    against the frame, which it cannot: its pinion stood at "a dead point" after one degree (after 5 in the
    set, of a steering that goes 67 either way). A rack its joints leave a single freedom against the body
    in its way is guided already, whatever that body does."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "rack_on_two_levers.ldr"))
    c = json.loads(m.check())
    assert c["n_collisions"] == 0 and c["pieces"] == 1
    for ground in ("", "p20"):                  # the frame stands still; then the beam pinned under it does
        mech = json.loads(m.mechanism(ground=ground))
        assert "racks_on_faces" not in mech and mech["degrees_of_freedom"] == 2
        assert [(g["a"], g["b"], g["kind"]) for g in mech["gear_meshes"]] == [("p15", "p8", "rack")]
        t = json.loads(m.travel("p15", ground=ground))
        assert t["range"] == pytest.approx([-29.0, 29.0], abs=2.0)
        # either way it ends where the rack, drawn toward the pivots, meets the beam they stand on
        assert [{e["by"][0]["a"], e["by"][0]["b"]} for e in t["ends"]] == [{"p2", "p8"}, {"p2", "p8"}]
        rack = next(b for b in t["bodies"] if "p8" in b["parts"])
        assert rack["does"] == "moves" and rack["at_the_ends"] == pytest.approx([7.7, 7.7], abs=0.6)
        levers = [b for b in t["bodies"] if b["parts"] in (["p9"], ["p12"])]
        assert len(levers) == 2 and all(b["does"] == "swings" for b in levers)
        assert all(b["at_the_ends"] == pytest.approx([-22.3, 22.3], abs=2.0) for b in levers)


def test_a_driving_ring_holds_the_gear_it_stands_in(tmp_path, monkeypatch):
    """A two-speed gearbox: a driving ring on the output shaft between a 16-tooth and a 20-tooth clutch gear,
    each in mesh with a gear fixed on the input shaft (16 and 12 teeth). The ring turns with its shaft, the
    two gears free on it - so with the ring in the middle, where the official files mostly draw it, a gearbox
    passes nothing on, and that was all the tool could say of 46 official models: the engine of a car never
    turned with its wheels. shift() notes the gear a ring stands in (nothing in the drawing moves); that gear
    then turns with the shaft."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "gearbox_two_speed.ldr"))
    c = json.loads(m.check())
    assert c["n_collisions"] == 0 and c["pieces"] == 1
    k = json.loads(m.mechanism())
    ring = k["driving_rings"]["rings"][0]
    assert k["driving_rings"]["n"] == 1 and ring["ring"] == "p6" and ring["holds"] is None
    assert ring["can_hold"] == {"p7": "16 teeth", "p8": "20 teeth"} and ring["stands"].startswith("in the middle")
    assert isinstance(ring["moved_by"], str)                    # (no changeover catch in this model: said)
    assert k["degrees_of_freedom"] == 2
    # the input turns the two gears on the output shaft, not the shaft
    moves = {tuple(x["parts"]): x.get("ratio") for x in k["motions"][0]["moves"]}
    assert moves[("p7",)] == "-1" and moves[("p8",)] == "-3/5"
    assert [x["part"] for x in k["turns_freely"]] == ["p9"]

    def out_ratio():
        k_ = json.loads(m.mechanism())
        mv = next(x for mo in k_["motions"] for x in mo["moves"] if "p9" in x["parts"])
        return k_["degrees_of_freedom"], mv.get("ratio")
    r = json.loads(m.shift("p6", "p7"))
    assert r["holds"] == "p7" and "noted by shift()" in r["stands"] and r["was"] == "as drawn"
    assert out_ratio() == (1, "-1")
    assert json.loads(m.shift("p6", "p8"))["was"] == "p7"
    assert out_ratio() == (1, "-3/5")
    # saved with the model, and read again
    f = tmp_path / "in_gear.ldr"
    m.save_model(str(f))
    assert "0 !BRICKCAD SHIFT p6 p8" in f.read_text()
    m.open_model(str(f))
    assert json.loads(m.mechanism())["driving_rings"]["rings"][0]["holds"] == "p8"
    # back in the middle: as drawn, nothing is left to note
    assert json.loads(m.shift("p6"))["holds"] is None
    assert json.loads(m.mechanism())["degrees_of_freedom"] == 2
    m.save_model(str(f))
    assert "SHIFT" not in f.read_text()
    m.shift("p6", "p7")
    m.undo()
    assert json.loads(m.mechanism())["driving_rings"]["rings"][0]["holds"] is None
    # what is no ring, and what a ring cannot hold
    assert "no driving ring" in json.loads(m.shift("p5", "p7"))["error"]
    assert "cannot hold p14" in json.loads(m.shift("p6", "p14"))["error"]


def test_a_gearbox_table_goes_through_every_position_of_its_rings(tmp_path, monkeypatch):
    """Two driving rings on one output shaft, four clutch gears (24, 20, 16, 16 teeth) in mesh with gears fixed
    on the input shaft (8, 12, 16, 16). gear_ratios() gives what the output does for a turn of the input in
    each of the nine combinations, noting none: four drive (1/3, 3/5 and twice 1), one is neutral, and the
    four with both rings in a gear hold two ratios at once - nothing turns."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "gearbox_two_rings.ldr"))
    c = json.loads(m.check())
    assert c["n_collisions"] == 0 and c["pieces"] == 1
    g = json.loads(m.gear_ratios("p20", "p13"))
    assert (g["positions"], g["drives"], g["neutral"], g["locked"]) == (9, 4, 1, 4)
    assert g["rings"] == ["p6", "p10"] and g["speeds"] == [0.33333, 0.6, 1.0]
    row = lambda a, b: next(r for r in g["table"] if r["rings"] == {"p6": a, "p10": b})
    assert row("p7", "middle")["ratio"] == "-1/3" and row("p8", "middle")["ratio"] == "-3/5"
    assert row("middle", "p11")["ratio"] == "-1" and row("middle", "p12")["turns_per_turn"] == -1.0
    assert row("middle", "middle")["result"] == "neutral" and row("middle", "middle")["as_it_stands"]
    assert all(row(a, b)["result"] == "locked" for a in ("p7", "p8") for b in ("p11", "p12"))
    assert json.loads(m.mechanism())["degrees_of_freedom"] == 2            # (nothing was noted)
    # one ring only; the other stays as it stands
    m.shift("p10", "p12")
    g1 = json.loads(m.gear_ratios("p20", "p13", rings=["p6"]))
    assert g1["positions"] == 3 and [r["result"] for r in g1["table"]] == ["drives", "locked", "locked"]
    assert next(r for r in g1["table"] if r.get("as_it_stands"))["rings"] == {"p6": "middle"}
    # both rings in a gear: said in the mechanism's reply
    m.shift("p6", "p7")
    k = json.loads(m.mechanism())
    assert k["degrees_of_freedom"] == 0 and k["driving_rings"]["locked"]["rings"] == ["p6", "p10"]
    assert "the rings are" in json.loads(m.gear_ratios("p20", "p13", rings=["p7"]))["error"]
    assert "one rigid piece" in json.loads(m.gear_ratios("p20", "p21"))["error"]


def test_a_ring_drawn_in_a_gear_and_a_gear_turned_the_wrong_way(tmp_path, monkeypatch):
    """A ring drawn half a stud toward one of its gears - as some official files draw theirs (42056, 42110,
    42115) - holds that gear without any note. And the old 16-tooth clutch gear has its clutch on one face
    only: drawn with its smooth face toward the ring it is held all the same (half of those in the official
    files are drawn so), and the builder is told to turn it round."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    src = (FIX / "gearbox_two_rings.ldr").read_text()
    ring2 = "1 4 50 0 0 0 0 1 0 1 0 -1 0 0 18947.dat"
    assert src.count(ring2) == 1
    f = tmp_path / "drawn_in_gear.ldr"
    f.write_text(src.replace(ring2, ring2.replace("1 4 50 0 0", "1 4 40 0 0")))
    m.open_model(str(f))
    k = json.loads(m.mechanism())
    r2 = next(r for r in k["driving_rings"]["rings"] if r["ring"] == "p10")
    assert r2["holds"] == "p11" and r2["stands"].endswith("(as drawn)") and k["degrees_of_freedom"] == 1
    back = json.loads(m.shift("p10"))
    assert back["holds"] is None and "the ring is drawn in a gear" in back["stands"]
    assert json.loads(m.mechanism())["degrees_of_freedom"] == 2
    # the two 16-tooth gears of the second ring as the old one-faced kind, both turned the same way: one shows
    # the ring its clutch, the other its smooth face. (The clutch is the recess in the part's +z face: slid half
    # a stud in, the ring's teeth clear the gear only that way round - the table had it the other way, and all
    # four gears of 8880's gearbox, drawn right, were "to be turned round")
    old = src.replace("0 0 1 0 1 0 -1 0 0 18946.dat", "0 0 1 0 1 0 -1 0 0 6542b.dat")
    assert old.count("6542b.dat") == 2
    f2 = tmp_path / "one_faced.ldr"
    f2.write_text(old)
    m.open_model(str(f2))
    r2 = next(r for r in json.loads(m.mechanism())["driving_rings"]["rings"] if r["ring"] == "p10")
    assert "turn the gear round" in r2["can_hold"]["p12"] and r2["can_hold"]["p11"] == "16 teeth"
    assert json.loads(m.shift("p10", "p12"))["holds"] == "p12"
    assert json.loads(m.gear_ratios("p20", "p13"))["positions"] == 9


def test_a_ball_drawn_out_of_the_middle_of_its_socket_is_still_the_joint(tmp_path, monkeypatch):
    """A four-bar: two cranks on a brick, a towball pin on each, a link between the balls - drawn 2 LDU longer
    than the balls are apart, as the steering links of 8880 are (the pose of a linkage is drawn by eye; 42056's
    selector link is 1.6 LDU off). A joint that far off does not hold as drawn, and check() says so. Left out of
    the mechanism as well, the link was no link, the touch of the ball on its socket an end stop, and the
    car's steering "did not move at all". The mechanism reads the ball as in its socket, and says which."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "link_drawn_too_long.ldr"))
    assert any("p7-p8 ball joint is 2.0 LDU off: it does not hold" in h for h in json.loads(m.check())["hints"])
    k = json.loads(m.mechanism(ground="p1"))
    assert k["balls_drawn_off"]["joints"] == [{"a": "p7", "b": "p8", "off_ldu": 2.0}]
    for by in (30, -30):
        d = json.loads(m.drive("p4", by=by, ground="p1"))
        assert d["reached"] and "stopped" not in d and _row(d, "p5")["does"] == "swings"


def test_the_grooved_ball_in_the_large_hub_bends_and_carries_the_turn_over(tmp_path, monkeypatch):
    """The grooved ball 2907 on a shaft, in the large wheel hub 2999 - the constant-velocity joint of the cars
    of the 1990s, what lets 8880 drive, steer and spring the same wheel. Its part data gives a ball socket that
    holds fast: hub and shaft were one rigid piece, the suspension of the car locked and its wheels turned
    about the inboard universal joint. The hub is a body of its own that turns with the shaft, one for one -
    and, with nothing else to hold it here, tilts two ways on the ball."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "grooved_ball_in_a_hub.ldr"))
    k = json.loads(m.mechanism(ground="p1"))
    assert k["bodies"] == 3 and k["degrees_of_freedom"] == 3
    d = json.loads(m.drive("p2", by=90, ground="p1"))
    hub = _row(d, "p4")
    assert d["reached"] and hub["parts"] == ["p4"] and hub["turns_per_turn"] == 1.0


def test_the_housing_of_a_differential_is_not_what_stands_still(tmp_path, monkeypatch):
    """A differential in a 5 x 7 frame, seven parts. The frame has its two shafts in one line; the housing has
    that line and its planet's pin - and "the body joined on more than one line" was the housing: the frame
    turned freely round it, no differential was named and the two wheels ran against each other. A body that
    is nothing but toothed parts is not what a model stands on."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "differential_in_a_frame.ldr"))
    k = json.loads(m.mechanism())
    assert k["frame"]["has"] == ["p1"] and k["differentials"][0]["carrier"] == "p4"
    assert k["differentials"][0]["between"] == ["p2", "p3"]
    d = json.loads(m.drive("p2", by=90))
    assert d["reached"] and _row(d, "p3")["turns_per_turn"] == 1.0 and _row(d, "p4")["turns_per_turn"] == 1.0


def test_a_sticker_is_no_solid(tmp_path, monkeypatch):
    """A sticker drawn 4 LDU clear of its tile - as the official files draw some - was a part joined to
    nothing, a loose piece that "would fall", and what stopped 8880's pop-up headlights after one degree. It
    is in the parts list and in the pictures; it holds nothing, lies loose on nothing and is in nothing's way."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    r = json.loads(m.open_model(str(FIX / "sticker_off_its_tile.ldr")))
    c = json.loads(m.check())
    assert c["pieces"] == 1 and not c["isolated"] and c["n_collisions"] == 0 and c["ok"]
    assert "003238a" in [row["part"] for row in m._sess().bom()]
    assert "lies_loose" not in json.loads(m.mechanism())


def test_the_time_of_a_drive_is_for_the_motion(tmp_path, monkeypatch):
    """Reading a model's joints comes before any motion can be followed; on 2,600 parts it takes a minute and
    more. Counted against the drive's budget it left the first drive of a session nothing: "0.0 degrees done,
    the 90 seconds ran out" for every function of a crane. The time is for the motion: half of it at the least
    is still there when the mechanism is."""
    import time
    from brickcad import mcp_server as m, motion
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "gearbox_two_speed.ldr"))
    real = motion.build

    def slow(*a, **k):
        time.sleep(2.5)
        return real(*a, **k)
    monkeypatch.setattr(motion, "build", slow)
    d = json.loads(m.drive("p13", by=90, budget=2.0))
    assert d["reached"] and "stopped" not in d


def test_where_the_time_ran_out_is_no_end_of_the_travel(tmp_path, monkeypatch):
    """travel() gave the place where a drive's time ran out as the end of the travel: "range [-11.3, 11.3]",
    both ends a time-out. Such an end is not found, and the range says so."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "gearbox_two_speed.ldr"))
    t = json.loads(m.travel("p13", budget=1e-6))
    assert t["range"] == [None, None] and "not found" in t["range_means"]
    assert all("not_found" in e and "followed_to" in e for e in t["ends"])
    free = json.loads(m.travel("p13"))
    assert free["range"] == [None, None] and free["range_means"].startswith("it turns freely")


def test_a_shift_with_a_turn_in_its_last_digits_is_a_slide():
    """A body that goes straight, with the last digits of a turn in its velocity, has its "axis" kilometres
    off: it was described as turning and shifting about an axis through (-572680, 9.5e10, 1.4e10). And a rate
    too small for four decimals was printed as 0.0 beside "turns"."""
    from brickcad.kinematics import describe_twist
    from brickcad.motion import _now
    d = describe_twist(np.array([0.0, 0.0, 1e-6]), np.array([1.0, 0.0, 0.0]), np.zeros(3))
    assert d[0] == "slides" and np.allclose(d[1], [1.0, 0.0, 0.0])
    assert describe_twist(np.array([0.0, 0.0, 1e-2]), np.array([1.0, 0.0, 0.0]), np.zeros(3))[0] == "turns"
    r = _now((np.array([0.0, 0.0, 2.3e-5]), np.zeros(3), np.zeros(3)), "turn")
    assert r["does"] == "turns" and r["turns_per_turn"] == 2.3e-05


def test_a_cv_joint_passes_the_turn_on_about_its_own_shafts(tmp_path, monkeypatch):
    """The small constant-velocity joint, 92906 on 32494, between two shafts in a frame. The ball's connector
    in the part data lies across the shaft, and the spin was passed on about that line: nothing behind the
    joint turned - the steering wheel of 42056 moved no rack, its rear wheels no differential, its paddles no
    selector. The shafts are read off each half's own axle; with them the car's steering goes 72 degrees
    either way for 11.3 LDU of rack and 16.4 degrees at the wheels, as counted by hand."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "cv_joint_in_a_frame.ldr"))
    c = json.loads(m.check())
    assert c["pieces"] == 1 and c["n_collisions"] == 0
    d = json.loads(m.drive("p5", by=90, ground="p1"))
    assert d["reached"] and _row(d, "p7")["turns_per_turn"] == 1.0 and _row(d, "p6")["parts"] == ["p6", "p7"]


def test_a_shaft_on_a_cv_joint_bends_two_ways_and_takes_the_other_round(tmp_path, monkeypatch):
    """A shaft with a free end on a constant-velocity joint: it bends two ways about the joint's middle, and
    turned about itself it takes the other shaft with it. Three freedoms, each with a way to drive it (the
    two bends had none: one freedom was told of three)."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "cv_joint_with_a_free_end.ldr"))
    assert json.loads(m.mechanism(ground="p1"))["degrees_of_freedom"] == 3
    bent = json.loads(m.drive("p4", by=20, ground="p1", axis=[1, 0, 0]))
    assert bent["reached"] and [r["parts"] for r in bent["moves"]] == [["p3", "p4"]]
    assert "constant-velocity" in bent["driver"]["on_a_ball"]
    spun = json.loads(m.drive("p4", by=20, ground="p1", axis=[0, 0, 1]))
    assert spun["reached"] and _row(spun, "p2")["turned"] == 20.0


def test_the_8mm_cv_joint_has_its_cup(tmp_path, monkeypatch):
    """The 8 mm constant-velocity joint, the ball 77590 in the cup 52730, between two shafts in a frame. The
    part data gave the cup its axle and no cup: the ball was joined to nothing, the shaft behind it hung loose -
    in 42131 the drive shaft to the blade's tilt, which whatever the blade's actuators moved "met at once".
    With the cup (brickcad's own, overlay/technic.dat) the turn is passed on, one to one."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "cv_joint_8mm_in_a_frame.ldr"))
    c = json.loads(m.check())
    assert c["pieces"] == 1 and c["n_collisions"] == 0
    d = json.loads(m.drive("p5", by=90, ground="p1"))
    assert d["reached"] and _row(d, "p6")["turns_per_turn"] == 1.0 and _row(d, "p7")["turns_per_turn"] == 1.0


def test_an_axle_slides_in_a_sliding_axle_hole_between_its_ends(tmp_path, monkeypatch):
    """A telescopic drive shaft: an axle 8 in the sliding axle hole of the ball 77590, the ball in its cup. The
    axle was one piece with its sleeve (an axle in an axle hole), so a shaft had one length: the blade of 42131,
    whose tilt is driven through two such shafts, could not be lifted at all. It slides - in to the hole's
    closed end, out to where 10 LDU of it are left in - and turns with its sleeve; mechanism() lists it."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "telescopic_shaft.ldr"))
    c = json.loads(m.check())
    assert c["pieces"] == 1 and c["n_collisions"] == 0
    sh, = json.loads(m.mechanism(ground="p1"))["telescopic_shafts"]["shafts"]
    assert (sh["axle"], sh["sleeve"]) == ("p4", "p3") and sh["can_go_ldu"] == dict(further_in=30.0, further_out=30.0)
    assert json.loads(m.drive("p5", by=20, slide=True, ground="p1"))["reached"]
    for by in (40, -60):
        d = json.loads(m.drive("p5", by=by, slide=True, ground="p1"))
        assert not d["reached"] and abs(d["done"]) == 30.0 and "end of its travel (60 LDU" in d["stopped"]["why"]
    d = json.loads(m.drive("p2", by=90, ground="p1"))
    assert d["reached"] and _row(d, "p5")["turns_per_turn"] == 1.0 and _row(d, "p3")["turns_per_turn"] == 1.0


def test_two_sides_that_creep_apart_as_they_go_do_not_bind(tmp_path, monkeypatch):
    """The ripper of 42131 on its two actuators, one a side, geared to one input. The two sides are drawn a hair
    out of line with each other (sub-models posed with rounded numbers), and as the actuators go the joints
    come off in step with the way gone: a tilt of 0.010 LDU at the ripper's pivot after two turns of the input -
    the whole tolerance of a model that fits as drawn, so the drive ended there, "its parts would have to
    stretch", after 7 of the 100 LDU. What comes off in step with the way gone from the very start is the
    play of real parts, and may go on at that rate (kinematics.CREEP): four turns asked are four turns gone."""
    from brickcad import mcp_server as m
    path = Path("corpus/omr/42131-1.mpd")
    if not path.exists():
        pytest.skip("the OMR corpus is not here")
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(path))
    d = json.loads(m.drive("p1.p210.p3444", by=1440, budget=200))
    assert d["reached"] and d["done"] == 1440.0, {k: d.get(k) for k in ("done", "stopped", "error")}


def test_an_arm_is_moved_against_its_shock_absorber(tmp_path, monkeypatch):
    """An arm on a frame with a shock absorber between them. The spring holds the arm where it stands - the
    suspension is no motion of its own, only the shock's piston was - and the arm itself answered "held
    rigid". Asked for, it is moved against the spring, and what ends its travel is the shock's stroke."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "arm_on_a_shock_absorber.ldr"))
    t = json.loads(m.travel("p2", ground="p1"))
    # (32.4 degrees, where the piston is back at the end it is drawn at - not the last whole degree before it)
    assert t["range"] == [0.0, 32.4] and all("end of its travel (20 LDU" in e["why"] for e in t["ends"])
    assert t["driver"]["against_springs"]["pistons"] == [{"piston": "p6", "cylinder": "p6"}]
    # ... and the same end whatever the step
    assert m._sess().drive("p2", 40, ground="p1", step=0.25)["done"] == 32.4


def test_the_ends_of_a_spring_drawn_by_ldcad_are_parts(tmp_path, monkeypatch):
    """LDCad draws a sprung shock absorber as a spring with two ends: the cylinder and the piston rod, in a
    generated file - 47 official models have theirs so. Generated content is drawn stuff, a hose's segments;
    the two ends went with it, and no car had a strut: its wishbones swung through where the shock is. They
    are parts. Here the shock stands in line with its arm's pivot, so the arm is free for an instant and
    held by the spring a degree on: it goes 16 degrees either way, to the ends of the shock's stroke."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "shock_drawn_as_a_spring.ldr"))
    c = json.loads(m.check())
    assert c["parts"] == 7 and c["pieces"] == 1 and c["n_collisions"] == 0
    t = json.loads(m.travel("p2", ground="p1"))
    # (16.2 degrees: the end is found, not the last whole step before it - and not a twentieth of an LDU past
    # it either, which steps of a quarter degree made 16.3)
    assert t["range"] == [-16.2, 16.2] and all("end of its travel (20 LDU" in e["why"] for e in t["ends"])
    assert t["driver"]["against_springs"]["pistons"] == [{"piston": "p6.p8", "cylinder": "p6.p7"}]
    assert [m._sess().drive("p2", 20, ground="p1", step=st)["done"] for st in (1.0, 0.25)] == [16.2, 16.2]


def test_a_pinion_a_plate_over_its_rack_turns_and_is_said(tmp_path, monkeypatch):
    """An 8-tooth gear on a shaft, drawn a plate too high over a rack (the rear steering of the 8880 is drawn
    so). Nothing is in mesh: the shaft turns freely. It was "held rigid" - a gear this small is as slim as a
    bush, and its spin was set aside with those that do nothing - and nothing said that the two nearly mesh."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "pinion_a_plate_over_its_rack.ldr"))
    k = json.loads(m.mechanism(ground="p1"))
    assert k["degrees_of_freedom"] == 1 and [r["part"] for r in k["turns_freely"]] == ["p6"]
    assert "idle_spins_ignored" not in k and k["gear_meshes"] == []
    near = k["nearly_meshing"]
    assert [(n["a"], n["b"]) for n in near] == [("p2", "p7")] and near[0]["off"].startswith("+8.0 LDU from the rack")
    assert "a plate's height" in near[0]["off"]
    d = json.loads(m.drive("p6", by=90, ground="p1"))
    assert d["reached"] and d["done"] == 90.0 and "locked" not in d


def test_a_gearbox_an_agent_designed_four_speeds_and_a_lever_at_its_ring(tmp_path, monkeypatch):
    """The four-speed gearbox of a design run (88 parts): two driving rings in series, each between a 16- and
    a 20-tooth clutch gear, each moved by a lever with a changeover catch. The table of all nine positions:
    four drive - 1, 5/3, 25/9, 125/27 - five are neutral, none locks. A lever is stopped by its catch at the
    ring: built, that is where the ring is pushed; the reply says so and names the ring."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "gearbox_four_speed_with_levers.mpd"))
    r = json.loads(m.gear_ratios("p17", "p81"))
    assert (r["positions"], r["drives"], r["neutral"], r["locked"]) == (9, 4, 5, 0)
    assert r["speeds"] == [1.0, 1.66667, 2.77778, 4.62963]
    assert sorted(row["ratio"] for row in r["table"] if row["result"] == "drives") == ["-1", "-125/27", "-25/9", "-5/3"]
    rings = {x["ring"]: x for x in json.loads(m.mechanism())["driving_rings"]["rings"]}
    assert rings["p21"]["moved_by"] == ["p61"] and set(rings["p21"]["can_hold"]) == {"p22", "p19"}
    d = json.loads(m.drive("p61", by=25))
    assert not d["reached"] and d["stopped"]["by"] == [{"a": "p21", "b": "p61"}]
    assert d["stopped"]["shifts"].startswith("a changeover catch against its driving ring p21")
    assert "push=True pushes it" in d["stopped"]["shifts"]


def test_a_lever_pushes_its_driving_ring_into_a_gear(tmp_path, monkeypatch):
    """The same gearbox, shifted by its levers. A driving ring slides on its joiner, half a stud either way from
    the middle; the catch in its groove pushes it (push=True), the ring alone - its shaft stands - and the
    reply says the gear it then holds (`shifted`). The catch's blade lifts out of the groove a little before
    the ring is home: the ridges of the joiner take it the rest of the way. Applied, the ring is drawn in its
    gear, the next mechanism reads it there, and the train turns with that gear held: both rings in, the
    output makes 5/3 turns. The lever back takes the ring to the middle again; a short push leaves it between
    two notches, and that is said."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "gearbox_four_speed_with_levers.mpd"))
    assert json.loads(m.mechanism())["degrees_of_freedom"] == 5
    d = json.loads(m.drive("p61", by=30, push=True, apply=True))
    sh = d["shifted"][0]
    assert d["reached"] and d["applied"] and sh["ring"] == "p21" and sh["holds"] == "p19" and sh["stands_ldu"] == -10.0
    assert sh["was"] == "in the middle" and sh["now"].startswith("in p19: that gear now turns with the ring's shaft")
    assert -9.5 <= sh["pushed_ldu"] <= -7.5 and "its_notch_took_it" in sh
    assert d["pushed"][0]["parts"] == ["p21"] and d["pushed"][0]["pushed_by"] == ["p61"]      # the ring, not its shaft
    d = json.loads(m.drive("p65", by=-30, push=True, apply=True))
    assert d["shifted"][0]["ring"] == "p32" and d["shifted"][0]["holds"] == "p33" and d["shifted"][0]["stands_ldu"] == 10.0
    k = json.loads(m.mechanism())
    stands = {x["ring"]: x["stands"] for x in k["driving_rings"]["rings"]}
    assert stands["p21"] == "in p19: that gear turns with the shaft (as drawn)" and stands["p32"].startswith("in p33")
    assert k["degrees_of_freedom"] == 3 and json.loads(m.check())["ok"]
    t = json.loads(m.drive("p17", by=360))
    assert t["reached"] and _row(t, "p50")["ratio"] == "-5/3"
    # back: into the middle again, and nothing is left out of place
    d = json.loads(m.drive("p61", by=-30, push=True, apply=True))
    assert d["shifted"][0]["was"] == "in p19" and d["shifted"][0]["now"] == "in the middle: it holds no gear"
    assert json.loads(m.mechanism())["degrees_of_freedom"] == 4 and json.loads(m.check())["ok"]
    # a short push: the ring between two notches (nothing is applied here)
    d = json.loads(m.drive("p61", by=14, push=True))
    assert d["shifted"][0]["now"].startswith("short of a gear") and "no notch holds it" in d["shifted"][0]["now"]
    assert "not_moved_in_the_drawing" in d["shifted"][0]


def test_one_shaft_turns_the_two_lift_actuators_of_a_boom(tmp_path, monkeypatch):
    """The wheel loader of a design run (628 parts): one cross shaft, a bevel gear at each end, turns the
    inputs of the two linear actuators that raise the boom - the commonest arrangement there is. Each screw was
    asked on its own whether the driver could move "with the piston standing still and the screw let go": with
    one piston still the boom cannot move, so the other screw cannot turn, so the shaft cannot - "locked: an
    actuator's screw holds it", and the designer could not raise the boom of its own model. The screws of a
    motion are let go together. The boom itself still cannot be pushed up: nothing turns the inputs then.
    And the third actuator - the bucket's, its knob held - swings along as the boom rises, its input rolling
    a hundredth of a turn on the gear that is held: listed, not a lock."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "loader_twin_actuators.mpd"))
    d = json.loads(m.drive("p39", by=720, hold=["p79"], ground="p1"))
    ta = d["through_actuator"]
    assert d["reached"] and (ta["input"], ta["piston"], ta["input_turned_turns"], ta["piston_went_ldu"]) == ("p41", "p43", 2.0, 7.5)
    assert (ta["also"][0]["input"], ta["also"][0]["piston"], ta["also"][0]["piston_went_ldu"]) == ("p49", "p51", 7.5)
    assert ta["also"][1]["piston"] == "p83" and ta["also"][1]["input_turned_turns"] <= 0.05
    assert -5.0 < _row(d, "p58")["turned"] < -3.5                      # the boom's arm goes up
    b = json.loads(m.drive("p58", by=20, ground="p1"))
    assert "an actuator's screw holds it" in b["locked"] and b["held_by_actuator"]["piston"] == "p43"
    # the bucket's own knob, the lift shaft held
    t = json.loads(m.drive("p79", by=720, hold=["p39"], ground="p1"))
    assert t["reached"] and t["through_actuator"]["piston"] == "p83" and t["through_actuator"]["piston_went_ldu"] == 7.5
    assert "also" not in t["through_actuator"]


def test_a_ring_is_pushed_on_a_shaft_that_is_itself_moving(tmp_path, monkeypatch):
    """42056's selector is geared to the gearbox it shifts: turning the catch turns the ring's own shaft with
    it, and a ring that the motion carried was never asked to give way - "a changeover catch against its
    driving ring, which can go no further", two degrees on. The ring's place along its shaft is laid over
    wherever the motion takes the shaft, and what pushes it is whatever moves against that shaft. Shown the
    other way round on the four-speed gearbox: its lever held still and the box swung about it is the same
    shift as the lever swung in the box."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "gearbox_four_speed_with_levers.mpd"))
    a = json.loads(m.drive("p61", by=30, push=True))
    b = json.loads(m.drive("p59", by=-30, push=True, ground="p61"))
    for d in (a, b):
        assert d["reached"] and d["pushed"][0]["parts"] == ["p21"] and d["pushed"][0]["pushed_by"] == ["p61"]
        assert (d["shifted"][0]["holds"], d["shifted"][0]["stands_ldu"]) == ("p19", -10.0)
        assert "its_notch_took_it" in d["shifted"][0]
    assert abs(a["shifted"][0]["pushed_ldu"] - b["shifted"][0]["pushed_ldu"]) <= 0.5
    c = json.loads(m.drive("p59", by=30, push=True, ground="p61"))
    assert (c["shifted"][0]["holds"], c["shifted"][0]["stands_ldu"]) == ("p22", 10.0)


def test_a_gear_lever_goes_along_its_gate(tmp_path, monkeypatch):
    """The four-speed shift lever (6549) with its ball in the gate (6543), a cone on its top - as in 8880. From
    the middle it goes to either side and not fore and aft; leaned into a lane it goes fore and aft there, 18
    degrees each way to the lane's ends. A ball joint leaves the two turns across the axis asked for free, and
    the motion of least energy with "a degree about z" in it was a twist of the leaned lever about its own
    length: its top went 1.8 LDU where the swing takes it 14, the lane was "40 degrees" long, and the lever's
    foot never pushed the driving ring. axis= means that axis and no other."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "gear_lever_in_its_gate.ldr"))
    assert json.loads(m.check())["ok"]
    assert json.loads(m.travel("p2", axis=[1, 0, 0], ground="p1"))["range"] == [-29.0, 29.0]
    assert json.loads(m.travel("p2", axis=[0, 0, 1], ground="p1"))["range"] == [0.0, 0.0]
    assert json.loads(m.drive("p2", by=28, axis=[1, 0, 0], ground="p1", apply=True))["reached"]
    assert json.loads(m.travel("p2", axis=[0, 0, 1], ground="p1"))["range"] == [-18.0, 18.0]
    a = json.loads(m.inspect_part("p3"))["at"]
    assert json.loads(m.drive("p2", by=10, axis=[0, 0, 1], ground="p1", apply=True))["reached"]
    b = json.loads(m.inspect_part("p3"))["at"]
    assert 13.5 < b[0] - a[0] < 14.5 and abs(b[2] - a[2]) < 0.1         # 80.3 LDU above the ball: 80.3 sin 10


def test_the_spindle_driver_in_the_portal_hub_drives_the_wheel(tmp_path, monkeypatch):
    """A steered, driven wheel of the 2010s: the hub 92909 in its bearing 23801, the wheel spindle's driver 32494
    in the hub's socket, an axle in the driver (an audit's own four parts). The part data gives a plain ball in
    a socket: the wheels of 42110 turned freely on their drive shafts, no wheel drove the engine, and the
    driver "met" the hub 39 degrees round - its three lugs in the hub's slots, which are the drive. It is a
    constant-velocity joint: the shaft bends in the hub, and its spin is the hub's."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "spindle_driver_in_a_portal_hub.ldr"))
    d = json.loads(m.drive("p4", by=90, axis=[0, 0, 1], ground="p1"))
    assert d["reached"] and _row(d, "p2")["turns_per_turn"] == 1.0
    assert "cannot turn" in json.loads(m.drive("p4", by=90, axis=[0, 0, 1]))["locked"]      # (the hub held)
    b = json.loads(m.drive("p4", by=20, axis=[0, 1, 0], ground="p1"))
    assert b["reached"] and not any("p2" in r_["parts"] for r_ in b["moves"])


def test_a_cam_lifts_a_piston_that_is_an_axle_between_two_bushes(tmp_path, monkeypatch):
    """The engine of 42110 in one cylinder (an audit's own eight parts): a two-hole beam on the crank is the
    cam, and the piston an axle 3 in a round hole with a bush below and a half bush above - 10 LDU of room, the
    half bush resting on the hole's rim. Slim, the piston was taken for an axle that only turns in its holes and
    made one piece with the frame: the cam met it 43 degrees round and the engine "jammed". It is a body of
    its own that slides between its stops: pushed up by the cam and let fall again, once a turn."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "cam_under_a_sliding_piston.ldr"))
    k = json.loads(m.mechanism())
    f = k["slides_between_stops"]["shafts"]
    assert len(f) == 1 and f[0]["parts"] == ["p6", "p7", "p8"] and f[0]["room_ldu"][1] - f[0]["room_ldu"][0] >= 9.0
    assert k["degrees_of_freedom"] == 1 and not k["motions"]            # (the crank alone: no motion of its own)
    d = json.loads(m.drive("p3", by=360))
    assert not d["reached"] and "push=True" in d["stopped"]["gives_way"]
    d = json.loads(m.drive("p3", by=360, push=True))
    assert d["reached"] and d["done"] == 360.0
    row = d["pushed"][0]
    assert row["parts"] == ["p6", "p7", "p8"] and row["pushed_by"] == ["p4"] and row["falls_back"]
    assert 8.0 <= row["slides"][1] <= 10.5 and abs(row["ends_at"]) < 0.5


def test_a_piston_drawn_standing_on_its_cam_goes_down_with_it(tmp_path, monkeypatch):
    """One of 42110's six pistons is drawn lifted, on its cam at the top of its stroke: held from above by the
    block and from below by the cam, it was a shaft "held between its stops" - one piece with the frame, and
    it stayed in the air while the other five went up and down. An upright shaft that stands on a part of
    another body, with room in what it rides in, is a follower too: it goes down as the cam goes from under
    it, and up again. (The fixture's piston, left on its cam 8 LDU up - neither at a stop nor at the top.)"""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "cam_under_a_sliding_piston.ldr"))
    a = json.loads(m.drive("p3", by=104, push=True, apply=True))
    assert a["reached"] and 7.0 <= a["pushed"][0]["ends_at"] <= 9.0
    k = json.loads(m.mechanism())
    f = k["slides_between_stops"]["shafts"]
    assert len(f) == 1 and f[0]["parts"] == ["p6", "p7", "p8"] and f[0]["room_ldu"][1] - f[0]["room_ldu"][0] >= 9.0
    assert k["degrees_of_freedom"] == 1
    d = json.loads(m.drive("p3", by=360, push=True))
    row = d["pushed"][0]
    assert d["reached"] and row["parts"] == ["p6", "p7", "p8"] and row["pushed_by"] == ["p4"]
    assert row["slides"][0] <= -7.0 and abs(row["ends_at"]) < 0.5


def test_a_ring_inside_a_submodel_is_set_from_the_model_that_places_it(tmp_path, monkeypatch):
    """A ring site drawn in a submodel (an audit's own parts: two axles, joiner, ring, two clutch gears, placed
    as p21) - as every ring of 42082 is. shift() took the ring's id only inside its submodel and noted it
    there, where the model that places it never looked: the ring stayed "in the middle" and no function of the
    set could be driven in any gear. The ring is set by the id mechanism() gives it; a note in the submodel
    holds for every model that places it, unless that model says otherwise."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "ring_site_in_a_submodel.ldr"))
    ring = lambda: json.loads(m.mechanism())["driving_rings"]["rings"][0]
    turned = lambda: {x["parts"][-1]: x["turned"] for x in json.loads(m.drive("p21.p3", by=90, ground="p1", hold=["p2"]))["moves"]}
    assert ring()["ring"] == "p21.p6" and not ring().get("holds")
    assert "p21.p7" not in turned() and "p21.p8" not in turned()
    assert json.loads(m.shift("p21.p6", "p21.p8"))["holds"] == "p21.p8"
    assert turned()["p21.p8"] == 90.0 and "p21.p7" not in turned()
    assert "noted" in json.dumps(json.loads(m.shift("p6", "p7", model="site.ldr")))        # (in its own submodel)
    assert ring()["holds"] == "p21.p8"                                  # (the placing model's note comes first)
    json.loads(m.shift("p21.p6", "middle"))
    assert not ring().get("holds") and "p21.p7" not in turned()
    m.save_model(str(tmp_path / "noted.ldr"))
    m.open_model(str(tmp_path / "noted.ldr"))
    assert not ring().get("holds")


def test_a_gear_embedded_in_the_file_under_a_number_that_has_moved(tmp_path, monkeypatch):
    """Official model files carry copies of some parts ("42082 - 32198.dat", titled "32198"). What the part is
    was read from the library's part of that number - which for 32198 is "~Moved to 32198a" now: the file's
    own 20-tooth bevels were no gears, and the motor of 42082 reached neither its winch nor its boom. (The
    fixture's embedded part is one line, a reference to the library's.)"""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "embedded_gear_that_has_moved.ldr"))
    k = json.loads(m.mechanism())
    assert [x["teeth"] for x in k["gear_meshes"]] == [[12, 20]]
    d = json.loads(m.drive("p3", by=90))
    assert d["reached"] and _row(d, "p2")["ratio"] == "3/5"


def test_a_motor_at_the_head_of_its_cable_is_a_part(tmp_path, monkeypatch):
    """LDCad draws a motor with its cable as one path: the motor is the path's first cap, the plug its last.
    Everything in such a submodel was taken for cable - 42043's motor was joined to nothing and drove nothing.
    The caps are parts; and "drive the motor", fixed in the frame as it is, turns the axle in its output."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    p = tmp_path / "motor.ldr"
    p.write_text("\n".join([
        "0 FILE motor.ldr", "0 motor", "0 Name: motor.ldr", "0 Author: brickcad",
        "1 71 0 0 0 1 0 0 0 1 0 0 0 1 cable.ldr",
        "1 0 0 0 -25 0 0 1 0 1 0 -1 0 0 3705.dat",                  # an axle 4, 15 LDU into the motor's output
        "1 7 0 0 -50 1 0 0 0 1 0 0 0 1 94925.dat",                  # ... with a 16-tooth gear on it
        "0 NOFILE", "0 FILE cable.ldr", "0 cable", "0 Name: cable.ldr",
        "0 !LDCAD CONTENT [type=path] [addFallBack=default] [looped=false]",
        "0 !LDCAD PATH_CAP [group=start] [color=71] [posOri=0 0 0 1 0 0 0 1 0 0 0 1] [part=99499.dat] [extraLen=0mm]",
        "0 !LDCAD GENERATED [generator=LDCad 1.5]",
        "1 71 0 0 0 1 0 0 0 1 0 0 0 1 99499.dat", "0 NOFILE", ""]))
    m.open_model(str(p))
    rows = {r["id"]: r for r in json.loads(m.list_parts(joins=True))["parts"]}
    motor = next(i for i, r in rows.items() if r["part"] == "99499")
    axle = next(i for i, r in rows.items() if r["part"] == "3705")
    assert rows[motor]["joined"] and rows[axle]["joined"], rows[motor]
    d = json.loads(m.drive(motor, by=90, ground=motor))
    assert "motor" in d["motor"] and d["reached"] and _row(d, axle)["turned"] == 90.0


def test_the_changeover_catch_of_2022_sits_on_its_axle(tmp_path, monkeypatch):
    """51149, the changeover catch with a two-toothed axle hole (6641's shape otherwise), has no connector data
    in the shadow library: in 42112 and 42113 each catch was joined to nothing - an assembly of its own, "what
    everything else moves against", so that it could not be driven at all. It has the two holes of 6641."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    f = tmp_path / "catch.ldr"
    f.write_text("0 a catch on its axle\n1 0 0 0 0 1 0 0 0 1 0 0 0 1 51149.dat\n1 7 0 0 -20 1 0 0 0 1 0 0 0 1 3705.dat\n")
    m.open_model(str(f))
    c = json.loads(m.check())
    assert (c["joints"], c["pieces"], c["n_collisions"]) == (1, 1, 0)


def test_a_ring_in_the_clutch_of_an_old_gear_is_no_clash(tmp_path, monkeypatch):
    """The old driving ring (6539) slid half a stud into the old 16-tooth clutch gear (6542a). The gear's
    clutch is the recess in its +z face: turned that face to the ring, the ring's four dogs go in - at whatever
    angle the gear is drawn; the files draw it anyhow, and at some angles the dogs cut 0.9 LDU into the gear's
    between its slots. Built, the gear turns a little and takes them: no collision. The gear's other face is
    solid: a ring drawn into that one is a clash."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    ring = "1 4 0 0 10 1 0 0 0 1 0 0 0 1 6539.dat"
    for name, gear, n in (("clutch", "1 2 0 0 30 1 0 0 0 -1 0 0 0 -1 6542a.dat", 0),
                          ("solid", "1 2 0 0 30 1 0 0 0 1 0 0 0 1 6542a.dat", 1)):
        f = tmp_path / f"{name}.ldr"
        f.write_text(f"0 a ring in a gear\n{ring}\n{gear}\n")
        m.open_model(str(f))
        assert json.loads(m.check())["n_collisions"] == n, name


def test_an_old_shock_absorber_placed_as_two_parts_is_a_strut(lib, analyzer):
    """8880's shock absorbers stand in the file as two parts each - the rod 2910, its square peg in the square
    bore of the cylinder 2909. By the part data that is a bar in its sleeve, which stays where it is put: every
    corner of the car's suspension was locked by its own shock absorbers. The pair is a strut: a slider with
    the stroke of the complete part (40 LDU), one of the model's motions, and no play along a shaft."""
    s = Session.open(FIX / "old_shock_two_parts.ldr", lib=lib, analyzer=analyzer)
    m = s.mechanism(ground="p1")
    assert m["degrees_of_freedom"] == 2 and "slides_in_a_sleeve" not in m
    assert {(d["drive"]["part"], bool(d["drive"].get("slide"))) for d in m["motions"]} == {("p2", False), ("p4", True)}
    assert all(sh["parts"] != ["p4"] for sh in m.get("can_slide_out", {}).get("shafts", []))
    t = s.travel("p4", slide=True, ground="p1")
    assert t["driver"]["against"] == "p3" and "note" not in t["driver"]
    assert t["range"] == [-20.0, 20.0]
    assert all("end of its travel (40 LDU" in e["why"] for e in t["ends"])


def test_a_cylinder_in_another_variant_is_found_with_its_rod(lib, analyzer, tmp_path):
    """The library has the small pneumatic cylinder as an assembly with two ports (2947b and its rod 2944). A
    file that draws the one-port body (2947, now 2947a) with the same rod has the same bore and stroke: found
    as a strut all the same - 42043's grab cylinder was three loose pieces, and the grab could not open."""
    from brickcad import motion
    ext, u_c, stroke, _ = motion._strut_pairs(lib)[("2944.dat", "2947b.dat")]
    at = ext[:3, 3] + 10.0 * np.asarray(u_c, float)                     # the rod drawn 10 LDU in
    row = " ".join(f"{float(x):.4f}" for x in list(at) + list(ext[:3, :3].flatten()))
    p = tmp_path / "grab_cylinder.ldr"
    p.write_text("\n".join(["0 FILE grab_cylinder.ldr", "0 grab_cylinder", "0 Name: grab_cylinder.ldr", "0 Author: brickcad",
                            "0 !LDRAW_ORG Unofficial_Model", "0 !BRICKCAD ID p1", "1 71 0 0 0 1 0 0 0 1 0 0 0 1 2947.dat",
                            "0 !BRICKCAD ID p2", f"1 0 {row} 2944.dat", "0 STEP", "0 NOFILE"]) + "\n")
    s = Session.open(p, lib=lib, analyzer=analyzer)
    mech, insts, owners, _, _ = motion.build(s)
    sl, _ = motion._loose_struts(lib, insts)
    assert [(owners[x[0]], owners[x[1]], round(x[4], 1), round(x[5], 1)) for x in sl] == [("p2", "p1", -10.0, stroke - 10.0)]
    t = s.travel("p2", slide=True, ground="p1")
    assert t["driver"]["against"] == "p1" and t["sweep"] == pytest.approx(stroke, abs=0.6)


def test_a_part_on_a_flexible_axle_stops_what_meets_it(lib, analyzer, tmp_path):
    """A holed brick joined to nothing, in the way of an arm: a small loose piece, passed through and listed.
    The same brick with a flexible axle laid from the frame into its hole is held there - no connector of the
    drawn run says so - and is the arm's stop: 42056's front lid comes to rest on a joiner that two flexible
    axles hold between them, and went on 43 degrees through it. check() still lists the brick as loose."""
    base = (FIX / "arm_between_faces.ldr").read_text().splitlines()
    i2 = base.index("0 !BRICKCAD ID p2") + 1
    base[i2] = "1 72 40 -64 30 1 0 0 0 1 0 0 0 1 3700.dat"
    p = tmp_path / "held.ldr"
    p.write_text("\n".join(base) + "\n")
    s = Session.open(p, lib=lib, analyzer=analyzer)
    t = s.travel("p5")
    assert t["range"][0] < -170 and [r["part"] for r in t["ends"][0]["through_loose_parts"]] == ["p2"]
    s.flex("flex_axle_7", "p1:c5", "p2:c0")
    t = s.travel("p5")
    assert -40.0 < t["range"][0] < -25.0 and t["ends"][0]["by"] == [{"a": "p2", "b": "p5"}]
    assert "flexible axle" in t["ends"][0]["a_piece_on_a_flexible_axle"] and "through_loose_parts" not in t["ends"][0]
    piece = s.mechanism()["lies_loose"]["pieces"][0]
    assert piece["parts"] == ["p2"] and "flexible axle" in piece["verdict"] and "fall" not in piece["verdict"]
    assert ["p2"] in s.check()["loose"]
    saved = tmp_path / "held_saved.ldr"
    s.save(saved)
    assert Session.open(saved, lib=lib, analyzer=analyzer).travel("p5")["range"] == t["range"]


def test_a_fast_part_does_not_pass_through_what_stands_in_its_path(lib, analyzer):
    """A crank, a 24-tooth gear on an 8-tooth one, and on the 8-tooth gear's shaft an arm that goes round
    three times as fast - with a pin standing in its path. A drive looks for collisions at 24 poses of the
    whole way: a turn of 90 degrees stopped after 14, a turn of 360 "went round" (the arm stood on either side
    of the pin at two poses 45 degrees of its own apart). Between two looks nothing goes further than 8 LDU
    unseen now: every length of drive ends where the arm meets the pin, and so does travel()."""
    s = Session.open(FIX / "fast_arm_and_pin.ldr", lib=lib, analyzer=analyzer)
    for by, at in ((90, 14.0), (360, 14.0), (-360, -74.0), (-90, -74.0)):
        d = s.drive("p2", by)
        assert not d["reached"] and d["stopped"]["at"] == at and d["stopped"]["by"] == [{"a": "p6", "b": "p7"}], by
    t = s.travel("p2")
    assert t["range"] == [-74.0, 14.0] and all(e["by"] == [{"a": "p6", "b": "p7"}] for e in t["ends"])


def test_gears_drawn_tooth_on_tooth_do_not_stop_a_drive(lib, analyzer):
    """A differential with a 20-tooth bevel on either side of its ring, all placed on the grid: the pinions are
    tooth on tooth with the ring as drawn. How two gears in mesh stand to each other does not change as they
    turn, so teeth drawn into each other are the drawing and not a stop - 42043's driveline "jammed" after 3
    degrees on exactly this. The drive goes round; mechanism() says how the teeth stand, and with the gears
    turned to where real ones sit they stand between each other.
    (The band a gear's teeth are looked for in lay, for a differential, about the pin its inner bevels sit on
    and not about its own axle: of the two pinions' contacts with the ring one was "in the teeth" and the other
    not - a clash 0.9 LDU deep for check(), and for the drive a pair to name, `teeth_drawn_into_each_other`.
    About the housing's own axle both are what they are, two gears' teeth: no clash, nothing to name.)"""
    s = Session.open(FIX / "differential_two_pinions.ldr", lib=lib, analyzer=analyzer)
    c = s.check()
    assert c["ok"] and not c["collisions"]
    d = s.drive("p5", 360)
    assert d["reached"] and "stopped" not in d and "collisions" not in d
    assert _row(d, "p4")["ratio"] == "-5/7" and _row(d, "p8")["ratio"] == "-1"
    assert {(r["a"], r["b"]): r["teeth_as_drawn"] for r in s.mechanism()["gear_meshes"]} == \
        {("p4", "p6"): "tooth on tooth", ("p4", "p8"): "tooth on tooth"}
    s.mesh_teeth()
    assert all(r["teeth_as_drawn"] == "between each other" for r in s.mechanism()["gear_meshes"])
    d = s.drive("p5", 360)
    assert d["reached"] and "teeth_drawn_into_each_other" not in d


def test_a_tyre_round_a_ball_does_not_come_apart(lib, analyzer):
    """8880's front hubs: a grooved ball inside the hub, the rim and its tyre round both. The part data joins
    the tyre to the ball as to the rim ("tyre": they belong together). The mechanism leaves that out, and what
    a drive reports as come apart leaves it out too: every steering drive said both front joints came apart."""
    s = Session.open(FIX / "ball_in_a_wheel.ldr", lib=lib, analyzer=analyzer)
    d = s.drive("p2", 10, axis=[1, 0, 0], ground="p1")
    assert d["reached"] and "came_apart" not in d


def test_asked_to_slide_a_rod_goes_in_its_cylinder(lib, analyzer):
    """A pneumatic cylinder's rod with an axle through its eye, the body further along: asked to slide, with no
    word against what, the rod goes in its cylinder between the ends of its stroke - not along the axle through
    its eye, which is play (42043's boom cylinder answered with the whole crane slewing)."""
    s = Session.open(FIX / "rod_on_an_axle.ldr", lib=lib, analyzer=analyzer)
    t = s.travel("p1", slide=True, ground="p3")
    assert t["driver"]["against"] == "p4" and t["range"] == [-50.0, 70.0]
    assert all("end of its travel (120 LDU" in e["why"] for e in t["ends"])


def test_rolling_ties_the_wheels_on_the_table_to_it(lib, analyzer, tmp_path, monkeypatch):
    """A rear-drive car: a knob, a 20-tooth bevel on the 28-tooth ring of a differential, a wheel on each
    half-shaft, two more on one axle in front. "Roll the car and watch the engine" is what such a set is for,
    and a differential leaves each wheel free to turn by itself: driven from one rear wheel with the knob
    held, the other goes backwards; on three official cars the engine made half its turns, or none, and a
    gearbox table from a wheel said "neutral" in every row. rolling=True ties the wheels that stand on the
    table to it - they all run on it at one speed: one wheel turned a turn, every wheel turns a turn, the
    differential goes round as a whole and the knob makes its 7/5. Held at the knob the car does not roll."""
    s = Session.open(FIX / "diff_car.mpd", lib=lib, analyzer=analyzer)
    d = s.drive("p9", 360, rolling=True)
    assert d["reached"] and "through_a_differential" not in d
    assert [(w["part"], w["radius_ldu"]) for w in d["rolling"]["wheels"]] == [("p13", 54.0), ("p18", 54.0), ("p26", 54.0)]
    for p in ("p14", "p26", "p5"):
        assert _row(d, p)["turned"] == pytest.approx(360.0, abs=0.2), p
    assert _row(d, "p20")["ratio"] == "-7/5"
    assert s.drive("p9", 90, rolling=True, hold=["p20"]).get("locked")
    free = s.drive("p9", 90, hold=["p20"])                             # (as before, without it)
    assert "rolling" not in free and _row(free, "p14")["turned"] == pytest.approx(-90.0, abs=0.2)
    # the same from the knob: the wheels in front turn too, which nothing but the table ties to it
    d = s.drive("p20", 360, rolling=True)
    assert _row(d, "p26")["turned"] == pytest.approx(_row(d, "p9")["turned"], abs=0.2) and abs(_row(d, "p26")["turned"]) > 250
    assert "p26" not in [p for r in s.drive("p20", 360)["moves"] for p in r["parts"]]
    # the rolling mechanism is kept beside the plain one, and goes when that goes (a ring shifted, a string
    # or a belt noted let go of the plain one only: the car went on rolling in the gear it had been in)
    from brickcad import motion as _motion
    kept = _motion.build(s, rolling=True)[0]
    assert _motion.build(s, rolling=True)[0] is kept
    s._mech_cache = None
    assert _motion.build(s, rolling=True)[0] is not kept
    # a tyre drawn 0.3 LDU off its rim: the wheel is held about its joint's line, not the drawing's (held
    # about a line it cannot turn about, every ratio came out a twentieth of a percent off: -503.8 for -504)
    lines = (FIX / "diff_car.mpd").read_text().splitlines()
    i13 = lines.index("0 !BRICKCAD ID p13") + 1
    assert lines[i13] == "1 0 95 10 80 0 0 1 0 1 0 -1 0 0 44309.dat"
    lines[i13] = "1 0 95 10.3 80 0 0 1 0 1 0 -1 0 0 44309.dat"
    off = tmp_path / "tyre_off.mpd"
    off.write_text("\n".join(lines) + "\n")
    d = Session.open(off, lib=lib, analyzer=analyzer).drive("p9", 360, rolling=True)
    assert d["reached"] and _row(d, "p20")["turned"] == pytest.approx(-504.0, abs=0.02)
    # no wheels, no road: said, by drive() and by the gearbox's table
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "gearbox_two_rings.ldr"))
    assert "no two wheels" in json.loads(m.drive("p20", by=90, rolling=True))["error"]
    assert "no two wheels" in json.loads(m.gear_ratios("p20", "p13", rolling=True))["error"]


def test_what_stands_between_faces_is_no_motion(lib, analyzer):
    """A super car's chassis as an agent designed it from a brief (378 parts). Its front half hangs on the rear
    frame by axles in round holes and nothing else: by the joints alone 210 parts slide along the car as one -
    and stand against the frame at once, both ways. That slide, the gear lever's catch turning as it went,
    stood first in the list of motions and took 90 seconds to be driven nowhere; with it the whole car was one
    group of 89 bodies, every drive of the steering solved with the engine and four corners of suspension
    (45 seconds for the steering's travel). It is held: said under held_between_faces, the car falls into the
    groups it has, a slide asked of it says what holds it - and play along a shaft's holes, held still the
    same way, is still moved when it is asked for by name."""
    from brickcad import motion as _motion
    s = Session.open(FIX / "supercar_chassis.mpd", lib=lib, analyzer=analyzer)
    k = s.mechanism()
    h = k["held_between_faces"]
    assert h["n"] == 1 and len(h["slides"]) == 1
    row = h["slides"][0]
    assert row["n"] == 210 and abs(row["along"][2]) == pytest.approx(1.0, abs=1e-3)
    assert row["stands_against"] == [["p67", "p209"], ["p62", "p182"]] and "p117" in row["would_turn_with_it"]
    assert k["degrees_of_freedom"] == 13
    # the list: the drive train, the steering, the differential, the engine's shaft, four springs, two doors -
    # no motion of half the car, and a spring's motion is its own corner (13 parts, not 30 with the steering)
    by = {x["drive"]["part"]: sum(r.get("n", 1) for r in x["moves"]) for x in k["motions"]}
    assert max(by.values()) <= 40 and by["p38"] == 13 and by["p28"] == 13
    assert [r["part"] for r in k["turns_freely"]][:1] == ["p117"]
    mech = _motion.build(s)[0]
    assert sorted(len(g.bodies) for g in mech.groups())[-2:] == [23, 27]
    d = s.drive("p106", 5, slide=True)
    assert "held between faces" in d["locked"] and d["held_between_faces"]["n"] == 210 and "note" not in d["driver"]
    assert d["held_between_faces"]["stands_against"] == row["stands_against"]
    d = s.drive("p24", 5, slide=True, collisions=False)
    # (3.17 LDU, where the links it moves lie in one line - found, not the last half LDU step before it)
    assert d["done"] == 3.17 and "play along a shaft's holes" in d["driver"]["note"]
    assert s.drive("p24", 5, slide=True, collisions=False, step=0.1)["done"] == 3.17
    # a shock absorber is one part in the file: its piston slides "about" its own cylinder, as the list says
    t = s.travel("p38", about="p38", slide=True)
    assert t["range"] == [-20.0, 0.0]
    assert s.travel("p204")["range"] == [-65.0, 65.0]


def test_a_pose_kept_beside_the_model(lib, analyzer):
    """One motion made and the next begun from where it left the model, with not a line of the file changed
    (the studio's Motion tab: a wheel pushed up stays up while the car is steered). The pose is kept beside
    the model, one matrix for each part as the mechanism lists them - an assembly's pieces each by itself,
    which a file cannot say: a shock absorber pushed half in is its piston 10 LDU down its cylinder. From
    there it has 10 LDU either way, where it had 20 one way as built: the spring goes with the piston and now
    reaches the cylinder's seat, and is not taken to join the two (it made them one body, the stroke gone) -
    the slide with its stroke is what joins them."""
    from brickcad import motion as _motion
    from brickcad.studio.motions import stand_after, stand_rows
    from brickcad.studio.scene import listed
    s = Session.open(FIX / "supercar_chassis.mpd", lib=lib, analyzer=analyzer)
    insts, owners, pieces = listed(s, s.main)
    assert len(insts) == 386 and len(s._instances_of(s.main)[0]) == 378
    ks = [i for i, o in enumerate(owners) if o == "p38"]
    assert [(insts[i].part, pieces[i]) for i in ks] == [
        ("4254.dat", ("76537.dat", 0, 0)), ("4255.dat", ("76537.dat", 1, 16)), ("22977.dat", ("76537.dat", 2, 494))]
    c, note = stand_after(s, "p38", "p38", "slide", -10.0)
    assert note == dict(part="p38", asked=-10.0, done=-10.0)
    at = lambda sess, i: np.asarray(sess._stand[1][i], float)[:3, 3]
    gap = lambda sess: float(np.linalg.norm(at(sess, ks[0]) - at(sess, ks[1])))
    assert float(np.linalg.norm(insts[ks[0]].m[:3, 3] - insts[ks[1]].m[:3, 3])) == pytest.approx(110.0, abs=1e-3)
    assert gap(c) == pytest.approx(100.0, abs=1e-3)
    assert len(stand_rows(s, c)["moved"]) == 14
    # the model itself: as built, in the copy that carries the pose and in the session it was taken from
    assert getattr(s, "_stand", None) is None and s.rev == 0
    assert all(float(np.abs(a.m - b.m).max()) == 0.0
               for a, b in zip(c._instances_of(c.main)[0], s._instances_of(s.main)[0]))
    assert _motion.travel(c, "p38", about="p38", slide=True)["range"] == [-10.0, 10.0]
    # ... and the next motion on top of it: steered 40 degrees, the spring still half in
    c2, note = stand_after(c, "p204", None, "turn", 40.0)
    assert note == dict(part="p204", asked=40.0, done=40.0) and gap(c2) == pytest.approx(100.0, abs=1e-3)
    assert len(stand_rows(s, c2)["moved"]) == 39
    assert _motion.travel(c2, "p204")["range"] == [-105.0, 25.0]
    # a pose of another model's parts is refused, not laid over this one
    c2._stand = (c2.main, c2._stand[1][:-1])
    c2._mech_cache = c2._mech_cache_road = None
    with pytest.raises(ValueError, match="another model's"):
        _motion.build(c2)


def test_a_tyre_stops_a_motion_where_check_says_it_is_into_something(tmp_path, monkeypatch):
    """Rubber gives: check() takes a tyre pressed less than an LDU into something for fine. A drive that ended
    on a tyre was stepped back to half an LDU like two hard parts - the steering of a car with its suspension
    fully in "stopped" at 64 degrees on a tyre against a wheel arch, where a turn of 65 was reached and check()
    there listed nothing; the arches were raised a stud for it. Here an arm swings a wheel round until its tyre
    meets a post, a fifth of an LDU deeper with each degree."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    J = json.loads
    up, flat = [0, -1, 0, 1, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 1, 0, -1, 0]
    m.new_model("t")
    frame = J(m.add_part("32524", "Black", at=[0, 0, 0]))["id"]
    arm = J(m.add_part("43857", "Red", at=[10, -20, -60], rot=[0, 0, 1, 0, 1, 0, -1, 0, 0]))["id"]
    assert J(m.attach("3673", "Tan", to=[f"{frame}:c7", f"{arm}:c0"], to_all=True))["verdict"]["ok"]
    m.add_part("32073", "Black", at=[20, -60, -60], rot=up)                 # the wheel's axle, in the arm's other hole
    m.add_part("56908", "White", at=[20, -70, -60], rot=flat)
    tyre = J(m.add_part("41897", "Black", at=[20, -70, -60], rot=flat))["id"]
    post = J(m.add_part("32073", "Black", at=[0, -40, 20], rot=up))["id"]   # an axle standing in the frame
    c = J(m.check())
    assert c["pieces"] == 1 and c["collisions"] == []
    d = J(m.drive(arm, by=60, ground=frame))
    assert d["reached"] is False and d["stopped"]["by"] == [dict(a=tyre, b=post)]
    at = d["stopped"]["at"]
    assert 15 < at < 30
    into = lambda q: [(r["a"], r["b"]) for r in J(m.check())["collisions"]] if J(m.drive(
        arm, by=q, ground=frame, apply=True, stop_at_contact=False))["done"] == q else None
    assert into(at) == []                                   # where it stopped, check() has nothing to say
    m.undo()
    assert into(at + 1) == [(tyre, post)]                   # a degree further it has
    m.undo()
    assert J(m.drive(arm, by=at, ground=frame))["reached"] is True
    t = J(m.travel(arm, ground=frame))
    assert t["range"][1] == at and t["ends"][1]["by"] == [dict(a=tyre, b=post)]


def test_a_stop_is_met_where_a_drive_meets_it_and_a_longer_part_is_tried(tmp_path, monkeypatch):
    """The door of a car swung 9 degrees past shut. stop_places(stop="2780") found no place - "take a longer
    part" - and the stop was built by hand. Asked with longer parts, it listed an axle "stops it at 0" that the
    door only brushed past (a third of an LDU counted as meeting; a drive is stopped at 0.9) and an axle pin
    two degrees early. Now a stop is met by a drive's own measure - what is listed is where travel() ends with
    the part put there - and where the part named reaches nothing, a longer one of its kind is tried.
    Here an arm swings two layers above its frame: a pin 2 long in the frame ends under it."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    J = json.loads
    m.new_model("t")
    f = J(m.add_part("32524", "Black", at=[0, 0, 0]))["id"]
    g = J(m.add_part("32524", "Black", at=[0, 20, 0]))["id"]
    for c in ("c0", "c2"):
        m.attach("2780", "Blue", to=[f"{f}:{c}", f"{g}:{c}"], to_all=True)
    arm = J(m.add_part("32316", "Red", at=[40, -40, -60], rot=[0, 0, 1, 0, 1, 0, -1, 0, 0]))["id"]
    assert J(m.attach("32556", "Tan", to=[f"{f}:c7", f"{arm}:c0"], to_all=True))["verdict"]["ok"]
    assert J(m.travel(arm))["range"] == [None, None]                      # it goes on round
    st = J(m.stop_places(arm, stop="2780", by=120))
    assert st["places"] == [] and "a_longer_part_would" in st["none"]
    alt = st["a_longer_part_would"]
    assert alt["stop"] == "87083" and alt["what"] == "Technic Axle  4 with Stop" and alt["places"] >= 2
    row = alt["nearest"]
    assert row["met_by"] == arm and row["joins"] == [f, g] and 20 < row["stops_it_at"] < 50
    a = J(m.add_part(alt["stop"], "Blue", at=row["at"], rot=row["rot"]))
    assert a["verdict"]["collisions"] == []
    t = J(m.travel(arm))
    assert t["range"][1] == row["stops_it_at"] and t["ends"][1]["by"] == [dict(a=arm, b=a["id"])]
    m.undo()
    direct = J(m.stop_places(arm, stop="87083", by=120))
    assert direct["places"][0] == row and "a_longer_part_would" not in direct and "none" not in direct
    last = direct["places"][-1]                                            # ... and the place listed last likewise
    assert last["stops_it_at"] > row["stops_it_at"]
    b = J(m.add_part("87083", "Blue", at=last["at"], rot=last["rot"]))
    assert J(m.travel(arm))["range"][1] == last["stops_it_at"] and b["verdict"]["collisions"] == []
    m.undo()
    other = J(m.stop_places(arm, stop="2780", by=-120))                    # the other way round nothing is near
    assert other["places"] == [] and "a_longer_part_would" not in other and "take a longer part" in other["none"]


def test_a_gearbox_table_sees_what_an_actuator_moves():
    """An excavator an agent built: two knobs, two driving rings, and behind them three linear actuators and the
    slewing ring. gear_ratios(knob, stick) read "neutral" in every position - what an actuator moves is carried
    by all that slews and swings under it, so its turning is tied to no one shaft, and in the equations the
    other arms push their screws round. Now, with every piston standing where it is: is the screw of an
    actuator geared to the input, and does that piston, let go alone, give the output a way to move? The
    stick and the bucket are driven each through its own actuator, the slewing is as it was - and the boom is
    not, which is the model: the side beams that carry the boom's pivot and its actuator's hinge are each on
    one pin, and the whole of it - boom, stick, the three actuators, each the length it has - tilts about that
    pin by hand, 28 degrees, until a side beam meets the next. (It was "an actuator's screw holds it" for the
    lower beams, as long as the shafts that stood still at first were held there for the question.)"""
    from brickcad import mcp_server as m
    J = json.loads
    m.open_model(str(FIX / "tracked_excavator.mpd"))
    knob_a, knob_b, stick, boom, bucket, table = "p287", "p293", "p188", "p142", "p196", "p23"
    a = J(m.gear_ratios(knob_a, stick))
    assert (a["positions"], a["drives"], a["neutral"], a["locked"]) == (9, 3, 6, 0)
    rows = [r for r in a["table"] if r["result"] == "drives"]
    assert all(r["rings"]["p286"] == "p283" and r["actuator"] == "p182" for r in rows)
    # (1 : 1, as the train is geared - not the 0.999 of a least motion in which the boom sags a little)
    assert all(r["turns_per_turn"] == 1.0 and r["ratio"] == "1" and r["piston_ldu_per_turn"] == 3.75 for r in rows)
    assert "linear actuator p182" in rows[0]["says"] and a["speeds"] == [1.0] and "screw_signs" in a
    b = J(m.gear_ratios(knob_b, bucket))
    rows = [r for r in b["table"] if r["result"] == "drives"]
    assert len(rows) == 3 and all(r["rings"]["p292"] == "p290" and r["actuator"] == "p191" for r in rows)
    assert all(r["turns_per_turn"] == pytest.approx(1.0, abs=5e-4) for r in rows)
    assert J(m.gear_ratios(knob_a, bucket))["drives"] == 3                 # the bucket goes with the stick it is on
    assert J(m.gear_ratios(knob_b, stick))["drives"] == 0                  # ... not the stick with the bucket
    slew = J(m.gear_ratios(knob_a, table))
    assert slew["drives"] == 3 and slew["speeds"] == [0.13333] and all("actuator" not in r for r in slew["table"])
    assert J(m.gear_ratios(knob_a, boom))["drives"] == 0
    # the boom's own knob: its actuator's piston is driven (named as the output), the boom it should lift is not
    c = J(m.gear_ratios(knob_b, "p340"))
    assert c["drives"] == 3 and all(r["actuator"] == "p339" for r in c["table"] if r["result"] == "drives")
    assert J(m.gear_ratios(knob_b, boom))["drives"] == 0
    t = J(m.travel("p143"))
    assert "locked" not in t and t["range"] == [0.0, 28.0]
    rigid = t["driver"]["actuators_held_by_their_screws"]["actuators"]
    assert {a_["piston"] for a_ in rigid} == {"p182", "p191", "p340"}
    assert all(b_["at_the_ends"] == [0.0, 28.0] for b_ in t["bodies"] if {"p142", "p143", "p105"} & set(b_["parts"]))
    # (the stick's actuator, drawn with its piston in, goes along as a rigid link: its input turns on the
    # shaft the boom is hinged on, and with "the boom's hinge held" for the question it passed for driven -
    # "p182 is at the end of its travel" before the boom had moved)
    by_hand = J(m.drive(boom, by=6))
    assert by_hand["done"] == 6.0 and "locked" not in by_hand and "stopped" not in by_hand


def test_an_actuator_taken_apart_says_where_its_id_went(tmp_path, monkeypatch):
    """A drive applied to the model sends a one-part actuator part of the way out: it is then in the model as
    its input, body and piston under new ids (`taken_apart` in the reply). Asked for by its old id afterwards
    it was "no part 'p191' in any model", and the ids were looked up again by part type. A removal that fails
    leaves no undo step behind either: undo() then takes back the drive, as it was meant to."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    J = json.loads
    m.open_model(str(FIX / "tracked_excavator.mpd"))
    m.shift("p292", "p290")
    d = J(m.drive("p293", by=90, apply=True))
    new = d["taken_apart"]["parts"]["p191"]
    assert len(new) == 3
    for reply in (m.connectors("p191"), m.inspect_part("p191"), m.remove_part("p191")):
        said = J(reply)["error"]
        assert "p191 was an actuator in one part" in said and all(i in said for i in new) and "62271c01" in said
    # ... and from the tools that drive it: a mobile crane's designer drove its luffing actuator by the old id
    # after an applied drive and read "no part 'p208'" from drive() and physics(drive=) (round 33)
    for reply in (m.drive("p191", by=10), m.travel("p191"), m.actuator_stroke("p191")):
        said = J(reply)["error"]
        assert "p191 was an actuator in one part" in said and all(i in said for i in new)
    said = J(m.physics(drive="p191"))["over_the_motion"]["error"]
    assert "p191 was an actuator in one part" in said and all(i in said for i in new)
    assert "no part 'p999'" in J(m.connectors("p999"))["error"]
    u = J(m.undo())
    assert u["restored"] == ["p191"] and sorted(u["removed"]) == sorted(new)
    assert J(m.connectors("p191"))["n"] == 10


def test_a_block_on_two_parallel_axles_slides_along_them(tmp_path, monkeypatch):
    """A mobile crane's outrigger: a block on the ends of two axles that run through round holes of the chassis.
    Driven to slide with ground= a part of the chassis, drive() said "pass ground=<a part that stays still>" -
    the designer had passed one, then another, and was told the same each time (round 33); then that the block
    would slide along the two lines, "which is not simulated". Now it is: the block goes along its shafts until
    it meets the chassis, or until a shaft would come out of its hole (half a stud of it left in) - round 34."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    J = json.loads
    f = tmp_path / "outrigger.ldr"
    f.write_text("0 an outrigger: two axles through a brick's round holes, a connector on their ends\n"
                 "0 Name: outrigger.ldr\n"
                 "1 4 40 -96 -80 0 0 1 0 1 0 -1 0 0 3894.dat\n"
                 "1 0 -10 -86 -120 1 0 0 0 1 0 0 0 1 3706.dat\n"
                 "1 0 -10 -86 -80 1 0 0 0 1 0 0 0 1 3706.dat\n"
                 "1 14 -70 -86 -100 1 0 0 0 0 -1 0 1 0 32184.dat\n")
    m.open_model(str(f))
    # the axles run x -70..50 and the brick's holes x 30..50: out (-x) they leave it after 10 LDU, half a stud
    # left in; in (+x) the block meets the brick after 90
    d = J(m.drive("p4", by=-40, slide=True, ground="p1"))
    sh = d["on_parallel_shafts"]
    assert sh["travel"] == [-10.0, 110.0] and sh["unit"] == "LDU along [1.0, 0.0, 0.0]"
    assert {(x["shaft"], x["hole"]) for x in sh["shafts"]} == {("p2", "p1"), ("p3", "p1")}
    assert d["done"] == -10.0 and not d["reached"] and "would come out of p1's hole" in d["stopped"]["why"]
    d = J(m.drive("p4", by=200, slide=True))                      # (no ground: the same)
    assert d["done"] == 90.0 and d["stopped"]["by"] == [{"a": "p1", "b": "p4"}]
    t = J(m.travel("p4", slide=True, ground="p1"))
    assert t["range"] == [-10.0, 90.0]
    d = J(m.drive("p4", by=60, slide=True, apply=True))           # kept: from there it goes 70 back
    assert d["done"] == 60.0 and J(m.drive("p4", by=-200, slide=True))["done"] == -70.0
    d = J(m.drive("p4", by=30, ground="p1"))                      # (turned, not slid: still one piece)
    assert "one rigid body with the ground given" in d["error"] and "on_parallel_shafts" not in d
    assert J(m.mechanism())["bodies"] == 1                       # (unnamed, what it could slide is play)


def test_a_catch_that_pushed_no_ring_is_named():
    """A shift is simulated by driving the lever with push=True. The excavator's builder had first put the two
    catches (6641) with their cross holes 60 LDU from the rings' axes - the skill's "60" is the part's origin -
    and the lever then turned the catches, no ring moved, and nothing in the reply said so. Now a catch that
    was turned and pushed no ring is named: in its groove with play left, or not in a groove - and where the
    hole belongs (40 LDU from the ring's axis, over the ring's middle).
    And a lever driven without push=True says that nothing was pushed: the designer of a car's body drove
    the gear lever so, saw it travel, and wrote that the fork pushing the ring is not simulated."""
    from brickcad import mcp_server as m
    J = json.loads
    m.open_model(str(FIX / "tracked_excavator.mpd"))
    d = J(m.drive("p336", by=20, push=True))                               # as built: the lever shifts both rings
    assert {r["ring"] for r in d["shifted"]} == {"p286", "p292"} and "catches_that_pushed_nothing" not in d
    assert "nothing_was_pushed" not in d
    d = J(m.drive("p336", by=20))                                          # the same without push: the rings stay
    assert "shifted" not in d and "push=True" in d["nothing_was_pushed"]["what"]
    assert {r["catch"] for r in d["nothing_was_pushed"]["catches"]} == {"p333", "p334"}
    assert {r["ring"] for r in d["nothing_was_pushed"]["catches"]} == {"p286", "p292"}
    assert "nothing_was_pushed" not in J(m.drive("p283", by=90))            # (a knob that turns no catch)
    d = J(m.drive("p336", by=2, push=True))                                # ... and 2 degrees are inside the play
    rows = {r["catch"]: r for r in d["catches_that_pushed_nothing"]}
    assert set(rows) == {"p333", "p334"} and "shifted" not in d
    assert all(r["cross_hole_from_the_rings_axis"] == 40.0 and "in the groove" in r["says"] for r in rows.values())
    at = J(m.inspect_part("p333"))["at"]
    assert J(m.move_part("p333", at=[60.0, at[1], at[2]]))["verdict"]["joined"] == {"p320": {"axle": 1}}
    d = J(m.drive("p336", by=20, push=True))                               # one catch beside its ring
    assert [r["ring"] for r in d["shifted"]] == ["p292"]
    (row,) = d["catches_that_pushed_nothing"]
    assert (row["catch"], row["nearest_ring"], row["cross_hole_from_the_rings_axis"]) == ("p333", "p286", 56.6)
    assert "not in a ring's groove" in row["says"] and "40 LDU from the ring's axis" in row["says"]


def test_an_actuator_body_does_not_turn_in_its_holder():
    """The body of a linear actuator in its holder 61904: the part library has a round peg in a round socket
    there, and the two were joined as a pin in a hole - the body free to turn about its own axis. It is keyed:
    turned 2 degrees the body is in the holder's cheeks, and at 90 and 180 as well. With that freedom in the
    equations a motion was shared out to it and stopped at once on that very contact: on the excavator the
    stick's knob and the boom's both "stopped at 0.0 by p339 and p178" - of four functions two could not be
    simulated with contact on, and the builder worked their ranges out by hand."""
    from brickcad import mcp_server as m
    J = json.loads
    m.open_model(str(FIX / "tracked_excavator.mpd"))
    assert J(m.mechanism())["degrees_of_freedom"] == 19                    # (20 with the body turning)
    m.shift("p286", "p283")                                                # ring A in the stick's gear
    d = J(m.drive("p287", by=180))
    assert d["done"] == 180.0 and d["reached"] and "stopped" not in d
    stick = next(r for r in d["moves"] if "p188" in r["parts"])
    assert stick["does"] == "swings" and 1.5 < abs(stick["turned"]) < 3.5
    assert d["through_actuator"]["input"] == "p182" and d["through_actuator"]["input_turned_turns"] == pytest.approx(0.5, abs=0.02)
    # ... and the fact itself: the body turned 5 degrees about its own axis is in its holder
    i = J(m.inspect_part("p339"))
    R, a = np.array(i["rot"], float), np.array([0.0, 0.248, 0.969])
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    t = math.radians(5.0)
    Rn = (np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K) @ R
    assert J(m.check())["n_collisions"] == 0
    m.move_part("p339", at=i["at"], rot=[float(v) for v in Rn.reshape(-1)])
    assert [(c["a"], c["b"]) for c in J(m.check())["collisions"]] == [("p339", "p178")]


def test_a_velocity_that_only_jumps_is_not_halved_for_ever(monkeypatch):
    """A step across which the velocity changes much is taken in halves: a linkage near a dead point is
    followed so. A velocity that is as far apart in the thousandth of a step as in the whole one is not
    growing - a pin with a ball on its end a hair off its own line, turning 30 times one way and 23 the
    other a twentieth of a degree on: four steps of a truck's steering were 385, and a minute. After
    ROUGH_MOST halvings for that alone in one step the sweep takes its steps as they come; a short look
    along a motion (rough=False) takes them so from the start."""
    from brickcad import kinematics, motion
    s = Session.open(str(FIX / "actuator_arm.ldr"))
    mech = motion.build(s, None, None)[0]
    (g,) = [g_ for g_ in mech.groups() if g_.tied]
    drv = next(iter(g.motions()))[0]
    n = []
    orig = kinematics.Group._midpoint
    monkeypatch.setattr(kinematics.Group, "_midpoint", lambda self, *a, **k: (n.append(1), orig(self, *a, **k))[1])
    frames, why = g.sweep(drv, -math.radians(8), math.radians(2))
    assert (len(frames), why, len(n), g._no_rough) == (5, "", 4, False)
    monkeypatch.setattr(kinematics.Group, "_rough", staticmethod(lambda V, Vm, h: Vm is not None))
    del n[:]
    jumpy, why = g.sweep(drv, -math.radians(8), math.radians(2))
    assert (len(jumpy), why, g._no_rough) == (5, "", True) and len(n) < 4 * kinematics.ROUGH_MOST
    assert all(a[0] == b[0] for a, b in zip(frames, jumpy))
    del n[:]
    quick, why = g.sweep(drv, -math.radians(8), math.radians(2), rough=False)
    assert (len(quick), why, len(n)) == (5, "", 4)


def test_what_a_motion_holds_it_does_not_slide_in():
    """Each pose of a sweep is pulled back onto its joints, and that pull knows nothing of a joint the motion
    holds - a shaft held along its hole for not being needed there, the piston of an actuator nobody turns:
    after 24 degrees a pose stood two or three hundredths of an LDU along such a joint, and a short look along
    the motion listed it as a slide, 21 of them in one motion of a crane. What is held does not slide."""
    from brickcad import motion
    s = Session.open(str(FIX / "actuator_arm.ldr"))
    mech, insts, owners, rep, mname = motion.build(s, None, None)
    (g,) = [g_ for g_ in mech.groups() if g_.tied]
    r = next(r_ for r_ in g.rels if r_.kind in ("cyl", "pri") and r_.a in g.col and r_.b in g.col)
    I3, far = np.eye(3), [0.0, 0.01, 0.02, 0.03]
    frames = [(0.1 * i, {r.a: (I3, r.u * d_)}, np.zeros(g.n)) for i, d_ in enumerate(far)]
    summ = {r.a: dict(kind="moves"), r.b: dict(kind="moves")}
    assert [x["travel"] for x in motion._slides(mech, owners, g, frames, summ, 0.02).values()] == [0.0]
    g.locks.append(("slide", r))
    try:
        assert motion._slides(mech, owners, g, frames, summ, 0.02) == {}
    finally:
        g.locks.pop()


def test_a_pivot_whose_stack_is_full_is_no_piston_on_a_cam():
    """A tongue in a fork on an upright axle with a stop, a bush under it. An axle with a bush on it, in round
    holes only, that is held from both sides by what it does not ride in was taken for "a piston drawn
    standing on its cam" - a shaft made to slide, 20 LDU up and 21 down: the pivot was a slider, the fork had
    a second freedom along it, and on a dozer (42131-1, the four pivots of its push arms) the lift of the
    blade went into that slide - the arm rose 0.7 LDU along its pivot for each radian of the knob and met the
    beam its fork stands round at once. A shaft whose stack is full - the fork's cheeks between its stop and
    its bush - goes nowhere along its holes: it is the pin of a hinge."""
    from brickcad import mcp_server as m
    from brickcad import motion
    J = json.loads
    m.open_model(str(FIX / "fork_on_an_axle_with_stop.ldr"))
    c = J(m.check())
    assert (c["pieces"], c["n_collisions"]) == (1, 0)
    r = J(m.mechanism())
    assert r["degrees_of_freedom"] == 1 and "slides_between_stops" not in r      # (2, and "room_ldu": [-20, 21])
    s = m._sess()
    mech, insts, owners, rep, mname = motion.build(s, None, None)
    k = {o: i for i, o in enumerate(owners)}
    # (the axle p7: its stop, a cheek, the tongue, the other cheek, its bush - all three between stop and bush)
    assert sorted((owners[a_], owners[b_]) for a_, b_ in mech.packed) == [("p7", "p1"), ("p7", "p2"), ("p7", "p3")]
    assert not mech._keep and mech.body_of(k["p7"]) == mech.body_of(k["p8"])
    d = J(m.drive("p2", by=40, ground="p1"))
    assert d["done"] == 40.0 and d["reached"] and "stopped" not in d
    row = _row(d, "p2")
    assert (row["parts"], row["does"], row["about"], row["through"]) == \
        (["p2", "p3", "p4", "p5", "p6"], "turns", [0.0, -1.0, 0.0], [0.0, 0.0, 60.0])
    # asked to slide by name, it is the play of a shaft in its holes, and there is none: the tongue is in the way
    d = J(m.drive("p2", by=5, slide=True, ground="p1"))
    assert d["done"] == 0.0 and d["stopped"]["by"] == [dict(a="p1", b="p3")]
    assert "play along a shaft's holes" in d["driver"]["note"]


def test_a_shaft_drawn_off_its_hole_is_said_to_be_that():
    """An axle that runs through a beam's hole 2.5 LDU beside the hole's line: too far off for a joint, so
    none is made - and all that was said of it was "p1 and p2 overlap 0.9 LDU: snap_part() moves it to the
    nearest free seat". The right push arm of the dozer's blade in 42131-1 is drawn so, 2.5 LDU off its pivot
    at the back and 3.4 at the front: it hangs on the ball of its tilt drive's shaft alone, and the blade's
    lift ends on it. check() says what it is and by how much; mechanism() lists the pairs."""
    from brickcad import mcp_server as m
    J = json.loads
    m.new_model("off")
    beam = J(m.add_part("32524", "71", at=[0, 0, 0]))["id"]
    axle = J(m.add_part("87083", "72", at=[2.5, 10, 60], rot=[0, 1, 0, -1, 0, 0, 0, 0, 1]))["id"]
    c = J(m.check())
    (col,) = c["collisions"]
    assert (col["a"], col["b"], col["off"]) == (beam, axle, 2.5) and col["why"].startswith("a shaft drawn off its hole: ")
    assert c["hints"][0].startswith(f"{beam} and {axle}: a shaft runs through the other's hole 2.5 LDU off its line")
    off = J(m.mechanism())["drawn_off_their_holes"]
    assert (off["n"], off["pairs"]) == (1, [dict(parts=[beam, axle], off_ldu=2.5)])
    m.move_part(axle, at=[0, 10, 60])                                      # on the hole's line: a joint
    c = J(m.check())
    assert (c["pieces"], c["n_collisions"]) == (1, 0) and "drawn_off_their_holes" not in J(m.mechanism())
    m.move_part(axle, at=[0.4, 10, 60])                                    # within what a joint allows
    assert J(m.check())["pieces"] == 1 and "drawn_off_their_holes" not in J(m.mechanism())


def test_a_shaft_stopped_only_some_way_off_has_its_end_play_said_once():
    """A geared shaft through a brick and a liftarm pinned to it, a bush either side: 3 LDU off the faces, the
    shaft "can shift 3.5 LDU"; 26 off, "nothing stops it within a stud's length". Between the two nothing was
    said at all: a shaft that can go 8 or 12 LDU either way was held where it is drawn like the first and
    listed like neither. (A slim one - six parts at most, nothing on it but bushes - is taken for a piston on
    a cam and said as that. A loader's crankshaft with no bush at either end was not: its two rods, which
    their pistons hold, were taken for "the shafts" of their joints with it and "had 5 LDU of play" against
    the frame beside them - and once the side that can go along the line was taken for the shaft, the crank
    came to the list by nothing.) And it is said once: the liftarm, which cannot move, is a body of its own,
    so the shaft has two joints whose other side stands still - an axle of 42070 stood in the list twice."""
    from brickcad import mcp_server as m
    J = json.loads

    def model(off):
        m.new_model("play")
        m.add_part("3701", "71", at=[0, 0, 0])                                           # a brick 1 x 4 with holes
        for y in (-8, -16, 24):
            m.add_part("3710", "71", at=[0, y, 0])                                       # ... the frame: four parts
        m.add_part("32523", "14", at=[20, 10, -20], rot=[0, 0, 1, 1, 0, 0, 0, 1, 0])     # a liftarm against its side
        m.add_part("2780", "0", at=[20, 10, -10], rot=[0, 0, -1, 0, 1, 0, 1, 0, 0])      # ... on a pin
        axle = J(m.add_part("3737", "0", at=[0, 10, -10], rot=[0, 0, -1, 0, 1, 0, 1, 0, 0]))["id"]
        on = [J(m.attach(part, "71", onto=[axle], slide_to=[0, 10, z]))["id"]
              for part, z in (("3713", -(40 + off)), ("3713", 20 + off),               # the bushes that stop it
                              ("3647", -100), ("3647", 80), ("32123b", -85), ("32123b", 65))]
        c = J(m.check())
        assert c["ok"] and c["pieces"] == 1 and c["n_collisions"] == 0
        mech = J(m.mechanism())
        assert "slides_between_stops" not in mech
        return {axle, *on}, mech

    for off, within in ((3, 3.5), (8, 9.0), (12, 14.0)):
        shaft, mech = model(off)
        (row,) = mech["end_play"]["shafts"]
        assert row["n"] == 7 and set(row["parts"]) <= shaft and row["stopped_within_ldu"] == within
        assert "can_slide_out" not in mech
    shaft, mech = model(26)
    (row,) = mech["can_slide_out"]["shafts"]
    assert row["n"] == 7 and set(row["parts"]) <= shaft and row["free"] == "both ways" and "end_play" not in mech


def test_a_row_of_end_play_shows_the_gears_of_its_shaft_first():
    """A row shows six of a shaft's parts, and review() asks the rows for the geared shafts. They stood in the
    order they were placed in: a wheel axle of ten parts showed three of its four gears, and a gear that is
    the seventh part of its shaft would not have been seen at all."""
    from brickcad import mcp_server as m
    m.open_model(str(FIX / "loader_twin_actuators.mpd"))
    mech = json.loads(m.mechanism())
    geared = {x for g in mech["gear_meshes"] for x in (g["a"], g["b"])}
    row = next(r for r in mech["end_play"]["shafts"] if r["n"] == 10)
    assert row["parts"][:4] == ["p127", "p128", "p129", "p133"] and row["stopped_within_ldu"] == 9.0
    assert set(row["parts"][:4]) <= geared and not geared & set(row["parts"][4:])
    assert "with 9 LDU and more a gear on one can leave its mesh" in mech["end_play"]["what"]


def test_a_piston_rod_slides_in_a_guide_block_on_a_cross_axle(lib, analyzer):
    """A two-cylinder engine of plain parts, as an agent built it into a loader: a crank of two thin liftarms on
    an axle, a beam of three holes for each rod, and for each piston an axle that runs through the pin hole of
    a cross block - the guide - whose axle hole sits on a cross axle in the frame's round holes. Which side
    of the rod's joint slides was "the smaller": the guide, two parts, shifted along the rod's line met at
    once the beams its own axle runs in, so the piston's slide was held as axial play, and the crank turned
    by the only slide left - the cross axle's play in the frame. The engine "came to a dead point" six
    degrees on, and a wheel rolled 17 degrees in 200 seconds of halved steps. The side that slides is the one
    the free motions take along the line; the cross axles, which no bush holds, are what is said to be loose,
    and held; and the fault the design does have is come to in a second: the rod meets the crank's own axle."""
    s = Session.open(FIX / "engine_guides_on_cross_axles.ldr", lib=lib, analyzer=analyzer)
    m = s.mechanism()
    assert m["degrees_of_freedom"] == 1 and "end_play" not in m
    assert {frozenset(r["parts"]): r["free"] for r in m["can_slide_out"]["shafts"]} == {
        frozenset(("p34", "p35")): "both ways", frozenset(("p29", "p33")): "toward [0.0, 0.0, -1.0]"}
    for by in (360.0, -360.0):
        d = s.drive("p23", by, collisions=False)
        assert d["reached"]
        for piston in ("p40", "p47"):
            lo, hi = _row(d, piston)["between"]
            assert _row(d, piston)["does"] == "slides" and hi - lo == pytest.approx(40.0, abs=0.05), piston
    # a guide's cross axle does not go with the crank: it stands where it is drawn
    assert not any({"p33", "p35"} & set(r["parts"]) for r in d["moves"])
    d = s.drive("p23", -360.0)
    assert d["stopped"]["by"] == [dict(a="p23", b="p38")] and d["done"] == pytest.approx(-122.0, abs=1.5)
    # ... and asked for by name the loose shaft is slid: play, moved because it was asked for
    d = s.drive("p33", 5.0, slide=True, collisions=False)
    assert d["reached"] and "play along a shaft's holes" in d["driver"]["note"]


def test_a_step_taken_in_halves_keeps_the_sweeps_deadline(lib, analyzer, monkeypatch):
    """A sweep's clock was looked at between whole steps only - and one step, halved for a velocity that
    jumps, may be a thousand: the lift of a bulldozer's blade (42131-1), followed for the 450 seconds it had,
    went on for 457 more inside one step, and nothing was left of the call to look at the way for contacts.
    Here every step is made rough and slow: the sweep is back when its time is up."""
    import time
    from brickcad import kinematics, motion
    s = Session.open(FIX / "engine_guides_on_cross_axles.ldr", lib=lib, analyzer=analyzer)
    mech, insts, owners, rep, _ = motion.build(s)
    g = next(g_ for g_ in mech.groups() if g_.tied)
    drv = next(d_ for d_ in g.drivers() if d_["mode"] == "turn" and "p23" in (owners[d_["rel"].pa], owners[d_["rel"].pb]))
    real = kinematics.Group._midpoint

    def slow(self, *a, **k):
        time.sleep(0.005)
        return real(self, *a, **k)
    monkeypatch.setattr(kinematics.Group, "_midpoint", slow)
    monkeypatch.setattr(kinematics.Group, "_rough", staticmethod(lambda V, Vm, h: Vm is not None))
    monkeypatch.setattr(kinematics, "ROUGH_MOST", 10 ** 6)     # (every halving of the first step: 2,000 of them)
    t0 = time.time()
    frames, why = g.sweep(drv, math.radians(90.0), math.radians(30.0), deadline=t0 + 1.0)
    assert why == "time" and time.time() - t0 < 1.0 + 0.6
    assert 0.0 < abs(frames[-1][0]) < math.radians(30.0)       # (inside the first step, as far as it got)


def test_a_way_followed_further_than_it_was_looked_at_is_said(lib, analyzer, monkeypatch):
    """drive() follows the mechanism first and looks at the way for contacts after. Where the time ran out in
    the looking, the reply was cut to the last pose looked at with "nothing stopped the motion itself" - a way
    of 4.6 turns read as 0.19. It says now how far the mechanism was followed (`followed_to`), and that what
    lies between was not looked at."""
    import time
    from brickcad import kinematics
    s = Session.open(FIX / "engine_guides_on_cross_axles.ldr", lib=lib, analyzer=analyzer)
    s.mechanism()
    real, t0 = kinematics.Group.sweep, [None]

    def then_late(self, drv, amount, step, hold=(), deadline=None, rough=True):
        out = real(self, drv, amount, step, hold, deadline=deadline, rough=rough)
        if abs(amount) > 1.0:                       # (the drive's own way: the call's time is up when it is followed)
            time.sleep(max(0.0, t0[0] + 3.1 - time.time()))
        return out
    monkeypatch.setattr(kinematics.Group, "sweep", then_late)
    t0[0] = time.time()
    d = s.drive("p23", 80.0, budget=3.0)
    st = d["stopped"]
    assert st["time_ran_out"] and st["followed_to"] == 80.0 and 0.0 < d["done"] < 80.0 and not d["reached"]
    assert list(d)[list(d).index("reached") + 1] == "time_ran_out" and d["time_ran_out"] is True
    assert "followed further, to 80 degrees" in st["why"] and "all that was asked" in st["why"]
    assert "was not looked at" in st["why"]


def test_the_gear_table_of_a_model_without_a_driving_ring_has_one_row(lib, analyzer, tmp_path, monkeypatch):
    """gear_ratios() answered a model without a driving ring with an error that sent the designer to
    gear_train(), which plans a train and measures none: the one number an engine is in a model for - the
    crank's turns for one of a tyre, with the wheels on the road - could not be asked. It is the table's one
    row: the train as it stands."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "diff_car.mpd"))
    r = json.loads(m.gear_ratios("p9", "p20", rolling=True))
    assert r["positions"] == 1 and r["drives"] == 1 and "no driving ring" in r["note"]
    assert r["table"] == [dict(rings={}, result="drives", turns_per_turn=1.4, ratio="7/5", as_it_stands=True)]
    # (without the road one wheel of a differential drives nothing: the other goes backwards)
    r = json.loads(m.gear_ratios("p9", "p20"))
    assert r["positions"] == 1 and r["drives"] == 0 and r["table"][0]["result"] == "neutral"
    m.open_model(str(FIX / "gear_2stage.ldr"))
    r = json.loads(m.gear_ratios("p3", "p8"))
    assert r["table"][0]["ratio"] == "1/9" and r["speeds"] == [pytest.approx(1 / 9, abs=1e-5)]


def test_one_part_or_connector_watched_along_a_drive_is_followed_as_a_place(lib, analyzer):
    """`watch` took pairs: the gap between two parts. Where a brief says how high a bucket's tip is to come, a
    designer worked the tip's place out by hand from the saved file. One id or one connector by itself is
    followed as a place: where it is at the start and at the end, how far it went, and how high above the
    ground - the model's lowest point - it stands, at its most on the way too."""
    s = Session.open(FIX / "engine_guides_on_cross_axles.ldr", lib=lib, analyzer=analyzer)
    d = s.drive("p23", 80.0, collisions=False, watch=["p41", "p42:c0", ["p41", "p23"], "p999"])
    part, point, pair, bad = d["watched"]
    slid = abs(_row(d, "p41")["moved"])
    assert part["part"] == "p41" and part["moved_ldu"] == pytest.approx(slid, abs=0.1)
    assert part["at_start"] == [-360.0, -109.0, 20.0] and part["at_end"][1] == pytest.approx(-109.0 + slid, abs=0.1)
    assert part["box_at_end"][0][1] - part["box_at_start"][0][1] == pytest.approx(slid, abs=0.1)
    up = part["studs_above_the_ground"]
    assert up["start"] - up["end"] == pytest.approx(slid / 20, abs=0.02) and up["most"] == dict(studs=up["start"], at=0.0)
    assert point["point"] == "p42:c0" and point["moved_ldu"] == pytest.approx(slid, abs=0.1)
    assert point["studs_above_the_ground"]["least"]["at"] == 80.0
    assert "gap_at_start" in pair and bad == dict(watched="p999", error="no part 'p999'")


def test_joints_that_have_crept_off_end_a_sweep_where_they_pass_the_line(lib, analyzer, monkeypatch):
    """What the joints are off by may belong to the pose and not to the step: two actuators that a file draws a
    degree out of the plane they swing in (42131-1's blade lift) take the joints a ten thousandth of an LDU
    further off with every degree of the knob. Where that passed what they may be off by, each step was taken
    in halves down to its thousandth - 518 pieces and 430 seconds for 14 degrees, and as many for the next:
    a short piece ends a hair on this side of the line, a longer one on that. A piece that begins with the
    joints nine tenths of the way off, and ends with them further, is where the sweep ends.
    Here the misfit is put on: 0.004 LDU from the first step, growing from 90 degrees of the crank on."""
    from brickcad import kinematics, motion
    s = Session.open(FIX / "engine_guides_on_cross_axles.ldr", lib=lib, analyzer=analyzer)
    mech, insts, owners, rep, _ = motion.build(s)
    g = next(g_ for g_ in mech.groups() if g_.tied)
    drv = next(d_ for d_ in g.drivers() if d_["mode"] == "turn" and "p23" in (owners[d_["rel"].pa], owners[d_["rel"].pb]))
    real_project, real_misfit, real_mid = kinematics.Group.project, kinematics.Group._misfit, kinematics.Group._midpoint
    mids = []

    def crept(self, T):
        turned = max((math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(self._pose(T, b)[0])) - 1.0) / 2.0))))
                      for b in self.col), default=0.0)
        return 0.0 if turned < 1e-6 else 0.004 + 0.0002 * max(0.0, turned - 90.0)

    def project(self, T, drv, hold=(), iters=12):
        T2, err = real_project(self, T, drv, hold, iters)
        return T2, err + crept(self, T2)

    def mid(self, T, V, h, drv, hold):
        mids.append(math.degrees(h))
        return real_mid(self, T, V, h, drv, hold)
    monkeypatch.setattr(kinematics.Group, "project", project)
    monkeypatch.setattr(kinematics.Group, "_misfit", lambda self, T: real_misfit(self, T) + crept(self, T))
    monkeypatch.setattr(kinematics.Group, "_midpoint", mid)
    frames, why = g.sweep(drv, math.radians(180.0), math.radians(10.0), rough=False)
    # 0.010 at 120 degrees is within what has crept (twice the least rate so far: 0.0108 there); 0.012 at 130
    # is not (0.0117). Its first half ends at 125 with 0.011; the second begins nine tenths off and ends off.
    assert why == "bind" and math.degrees(frames[-1][0]) == pytest.approx(125.0, abs=0.01)
    assert len([h for h in mids if abs(h) < 9.9]) <= 3          # (the two halves; it was 34 pieces, to 128.3)
