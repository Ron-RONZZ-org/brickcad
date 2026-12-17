"""What the eight theme skill runs (round 37) found brickcad doing wrong, as it does now: a part's colours past
the twelve shown, studs at two heights, a click hinge's half upright and holding at its clicks, a spring
shooter's projectile in its barrel, a City wheel rim on a wheel holder, ids not in the model, where each part of a
batch went, a pinion's axle over a rack, a part asked for under a base, a train base's round holes, a windscreen's pose at prefer= taken, a train on its
track standing on it, a bogie on a curve seated where it stands, a train motor's two axles and its wheels."""
import json

import numpy as np
import pytest


def J(s):
    return json.loads(s)


UP = [[0, -1, 0], [0, -1, 0]]


@pytest.fixture
def m(tmp_path, monkeypatch):
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("t")
    return m


def test_part_info_says_there_are_more_colours_than_it_shows(m):
    """3069b is made in 74 colours: a designer could not find Trans_Red among the twelve shown."""
    c = J(m.part_info("3069b"))["colours"]
    assert c["made_in"] > 12 and len(c["most_common"]) == 12 and "color=" in c["others"]
    one = J(m.part_info("3069b", color="Trans_Red"))["colours"]
    assert one["this_colour"]["made"] and "others" not in one


def test_a_plate_with_raised_studs_says_the_studs_of_each_height(m):
    """87609's four raised studs stand a plate over its other eight: tiles laid at its top_level on the lower row
    joined nothing (an Architecture skyline's base)."""
    r = J(m.place_on_grid("87609", "Red", cell=[0, 0], level=0))
    lv = r["studs_at_levels"]
    assert [x["level"] for x in lv] == [2.0, 1.0] and r["top_level"] == 2.0
    assert len(lv[0]["cells"]) == 4 and len(lv[1]["cells"]) == 8


@pytest.mark.parametrize("base", ["44302a", "60471"])
def test_a_click_hinges_half_comes_upright_and_holds_at_its_clicks(m, base):
    """A fighter's wing on 44301b click hinges: the hinge half came upside down by default, and the wings were
    "free to turn and out of balance" like a door's."""
    h = J(m.add_part(base, "71", at=[0, 0, 0]))["id"]
    s = J(m.seats("44301b", onto=[h]))
    assert s["seats"][0]["kinds"] == {"hinge": 1}
    a = J(m.attach("44301b", "71", onto=[h]))
    assert a["seat"]["kinds"] == {"hinge": 1} and np.allclose(np.array(a["seat"]["rot"]) @ [0, -1, 0], [0, -1, 0])
    J(m.attach("3020", "71", onto=[a["id"]]))
    row = J(m.mechanism(ground=h))["turns_freely"][0]
    assert row["swings_on"] == "a hinge" and row["on_a_click_hinge"]


def test_a_spring_shooters_projectile_goes_into_its_barrel(m):
    """15303 into 15400 as 75155 has it - not upright on a stud on top of the shooter."""
    sh = J(m.add_part("15400", "0", at=[0, 0, 0]))["id"]
    a = J(m.attach("15303", "47", onto=[sh]))
    assert a["seat"]["kinds"] == {"fixed": 1} and abs(a["at"][2] - 110.5) < 1.0 and abs(a["at"][1] - 9.0) < 1.5


def test_a_city_wheel_rim_goes_on_a_wheel_holder(m):
    """6014b, in a third of City's sets, had no connector at all."""
    wh = J(m.add_part("4600", "0", at=[0, 0, 0]))["id"]
    assert J(m.seats("6014b", onto=[wh]))["n"] >= 2


def test_list_parts_lists_the_ids_it_has_and_names_the_rest(m):
    """One id taken out of 21 failed the whole call."""
    a = J(m.add_part("3001", "4", at=[0, 0, 0]))["id"]
    b = J(m.attach("3001", "1", onto=[a]))["id"]
    r = J(m.list_parts(part=[a, "p99", b]))
    assert r["not_in_the_model"] == ["p99"] and sorted(x["id"] for x in r["parts"]) == sorted([a, b])
    with pytest.raises(Exception):
        m._sess().list_parts(part="p99")


def test_place_many_says_where_each_part_went(m):
    """A train's designer read every position back with list_parts."""
    r = J(m.place_many([{"part": "3001", "color": "Red", "cell": [0, 4], "level": 0}, ["3020", "Blue", [4, 0], 0]]))
    assert r["at"] == [[40.0, -24.0, 100.0], [120.0, -8.0, 20.0]] and r["top_levels"] == [3.0, 1.0]


def test_a_pinion_over_a_rack_is_told_where_its_axle_runs(m):
    """A rack alone gave places [] and needs [] (a Technic designer gave up its steering rack); with a beam's hole
    on the line it names, the pinion meshes."""
    rk = J(m.add_part("87761", "0", at=[0, 0, 0]))["id"]
    g = J(m.gear_places("10928", rk))
    need = g["needs"][0]["pinion_on_the_rack"]
    assert g["places"] == [] and need["axle_through"] == [0.0, -15.5, 0.0] and need["axle_along"] in ([0, 0, -1], [0, 0, 1])
    assert need["or_anywhere_along"] == [1.0, 0.0, 0.0] and need["the_rack_moves_per_turn_ldu"] == 62.8
    J(m.add_part("32524", "71", at=[0, -20, -40], rot=[0, 0, 1, 1, 0, 0, 0, 1, 0]))    # holes along z, a stud up
    g = J(m.gear_places("32270", rk))
    assert g["places"] and all(p_["mesh"].startswith("rack") for p_ in g["places"])
    assert np.allclose(g["places"][0]["gear_centre"], [0.0, -20.0, 0.0])


def test_a_part_asked_for_under_a_base_goes_under_it(m):
    """prefer= below a train base: a box went on top (two more studs held it there), and LEGO's bogie plate went on
    top on 24 studs - its one pin's pose had one vote of 6,000."""
    b = J(m.place_on_grid("92339", "72", cell=[0, 0], to=[27, 5], level=0))["id"]
    a = J(m.attach("2456", "0", onto=[b], prefer=[280, 0, 60], align=[UP, [[1, 0, 0], [1, 0, 0]]]))
    assert a["at"][1] >= 0.0, a["at"]                                        # under: the base's top is y = -8
    top = J(m.attach("3001", "4", onto=[b], prefer=[40, -40, 20]))
    assert top["at"][1] < -8.0                                               # above, asked above
    bg = J(m.attach("4092b", "0", onto=[b], prefer=[80, 4, 60], align=UP))
    assert bg["seat"]["kinds"] == {"pin": 1} and np.allclose(bg["at"], [80, 4, 60]), bg


def test_prefer_picks_the_turn_of_a_bend_on_a_cross_axle(m):
    """A bouquet's 157.5-degree bends leaned the way their seat was listed (toward -z or +z), asked toward +x: of
    a seat's turns about its axis, prefer= takes the one that brings the part's middle nearest the point."""
    h = J(m.add_part("3941", "2", at=[0, 0, 0]))["id"]
    ax = J(m.attach("32062", "4", onto=[h], prefer=[0, -14, 0]))["id"]
    for want, k, sign in (([40, -40, 0], 0, 1), ([-40, -40, 0], 0, -1), ([0, -40, 40], 2, 1), ([0, -40, -40], 2, -1)):
        a = J(m.attach("32016", "288", onto=[ax], prefer=want))
        row = J(m.list_parts(part=a["id"]))["parts"][0]
        mid = (np.array(row["low"]) + np.array(row["high"])) / 2
        assert sign * mid[k] > 4.0 and abs(mid[2 - k]) < 0.5, (want, mid)
        J(m.undo())


def test_an_argument_by_a_name_the_tool_does_not_take_is_told_the_names_it_does(m):
    """connectors(part_id=...) gave a TypeError a train's designer had to read the source for."""
    e = J(m.connectors(part_id="3001"))["error"]
    assert "did you mean part_or_id=" in e and "It takes: part_or_id, model" in e
    assert "did you mean onto=" in J(m.attach("3001", "Red", onto_ids=["p1"]))["error"]


def test_sturdiness_names_the_place_that_sets_its_grade(m):
    """A bouquet "fragile" and a fire station "fragile" with `weakest` empty: their designers could not tell which
    place made the grade. A tower of bricks on one stud of a 1 x 1 plate: the summary says where and why."""
    J(m.place_on_grid("3958", "2", cell=[0, 0], level=0))
    J(m.place_on_grid("3024", "15", cell=[2, 2], level=1))
    for k in range(8):
        J(m.place_on_grid("3001", "4", cell=[2, 2], level=2 + 3 * k))
    s = J(m.sturdiness())
    assert s["grade"] == "holds" and "the grade is set by" in s["summary"] and "`grade_set_by`" in s["summary"]
    w = s["grade_set_by"][0]
    assert w["studs"] == 1 and "times its own weight" in w["why"] and w["why"] in s["summary"]


def test_a_round_8x8_plate_and_a_trains_coupler_go_on_studs(m):
    """74611 had nothing underneath (a Botanicals pot on it came apart in physics()); the magnet buffer beams
    91968c01 and 29085c01 had no connector at all (an official locomotive's leading bogie was two pieces)."""
    J(m.place_on_grid("41539", "2", cell=[0, 0], level=0))
    r = J(m.place_on_grid("74611", "15", cell=[0, 0], level=1))
    assert list(r["verdict"]["joined"].values()) == [{"stud": 44}] and r["verdict"]["collisions"] == []
    m.new_model("t2")
    b = J(m.place_on_grid("3020", "72", cell=[0, 0], level=0))["id"]
    for p in ("91968c01", "29085c01"):
        a = J(m.attach(p, "0", onto=[b], dry_run=True))
        assert a["seat"]["kinds"] == {"stud": 4}, (p, a["seat"])


def test_track_goes_on_end_to_end_not_stacked(m):
    """A train's designer asked a straight on at the next one's end with attach() and got it stacked on the
    sleepers' studs - 36 stacking seats came before the two that join the ends."""
    a = J(m.add_part("53401", "72", at=[0, 0, 0]))["id"]
    s = J(m.attach("53401", "72", onto=[a]))
    assert s["seat"]["kinds"] == {"fixed": 2} and abs(abs(s["at"][0]) - 320) < 0.5 and s["at"][1] == 0.0
    c = J(m.attach("53400", "72", onto=[a], prefer=[330, 0, 30]))
    assert c["seat"]["kinds"] == {"fixed": 2} and c["verdict"]["collisions"] == [] and c["at"][0] > 300


def test_a_train_bases_round_holes_are_pin_holes_said_on_both_sides(m):
    """A trains run looked for a 6 x 24 base's bogie holes among its connectors and found none: its six round
    holes were "stud holes" among 132, and part_info put the 160 stud holes under a 6 x 28 base on its top too (its
    rim reaches 8 below them). It took the 6 x 28 instead."""
    for p, holes in (("92088", 132), ("92339", 160)):
        side = J(m.part_info(p))["connectors_by_side"]
        assert side["top (-y)"].endswith("6 pin holes") and "stud hole" not in side["top (-y)"], (p, side)
        assert side["bottom (+y)"].startswith(f"{holes} stud holes, 6 pin holes"), (p, side)
    V = "w.ldr"
    m.new_submodel(V)
    base = J(m.place_on_grid("92088", "0", cell=[0, 0], to=[23, 5], level=0, model=V))["id"]
    mid = J(m.list_parts(part=base, model=V))["parts"][0]["at"][0]
    for dx in (-160, -140, -120, 120, 140, 160):
        h = J(m.connectors(base, near=[mid + dx, 4, 60], model=V))["connectors"][0]
        assert h["what"] == "pin hole" and abs(h["at"][0] - (mid + dx)) < 0.5, (dx, h)
    h = J(m.connectors(base, near=[mid - 140, 4, 60], model=V))["connectors"][0]
    pl = J(m.attach("4092b", "0", to=[h["id"]], align=UP, model=V))
    assert pl["verdict"]["joined"][base] == {"pin": 1} and pl["verdict"]["collisions"] == [], pl


def test_attach_says_when_the_pose_at_prefer_is_blocked(m):
    """A Speed Champions car's windscreen asked for over its cowl (prefer= at that very pose) went on turned round
    over the bonnet: the driver's helmet stood 0.9 LDU into the pose asked for, and attach() said nothing - it was
    found in the pictures."""
    J(m.place_on_grid("41539", "72", cell=[0, 0], level=0))
    cowl = J(m.place_on_grid("3666", "4", cell=[1, 3], to=[6, 3], level=1))["id"]
    w = J(m.attach("65633", "47", onto=[cowl], align=UP, prefer=[80, -48, 170]))
    assert w["at"] == [80.0, -48.0, 170.0] and "warning" not in w, w
    m.undo()
    blk = J(m.place_on_grid("3005", "1", cell=[3, 5], level=1))["id"]
    w = J(m.attach("65633", "47", onto=[cowl], align=UP, prefer=[80, -48, 170]))
    assert w["at"] == [80.0, -48.0, -30.0] and w["verdict"]["collisions"] == [], w
    assert "nearest prefer=" in w["warning"] and f"{blk} (0.9 LDU)" in w["warning"], w["warning"]


def _oval(m, n=2):
    """A 9V oval: n straights, eight curves, n straights, eight curves, from (-320, 4, 0) toward +x."""
    from brickcad import ride
    sess = m._sess()
    p, d = np.array([-320.0, 4.0, 0.0]), np.array([1.0, 0.0, 0.0])
    for part in (["74746"] * n + ["74747"] * 8) * 2:
        g = ride.piece(sess, sess.doc().scope, part + ".dat")
        q, dq = g["ends"][1]
        a = np.arctan2(-d[2], -d[0]) - np.arctan2(dq[2], dq[0])
        c, sn = np.cos(a), np.sin(a)
        R = np.array([[c, 0, -sn], [0, 1, 0], [sn, 0, c]])
        t = p - R @ q
        t[1] = 0.0
        J(m.add_part(part, "7", at=[round(float(v), 3) for v in t], rot=[round(float(v), 6) for v in R.reshape(-1)]))
        p, d = R @ g["ends"][0][0] + t, R @ g["ends"][0][1]


def _vehicle(m, name, rear="bogie", couplers=False, at=(-280, -100, -60)):
    """A 6 x 28 base on LEGO's bogie at x = 80 and, at x = 480, another (rear="bogie") or a Power Functions train
    motor (rear="motor"), pinned up into its round holes; a plate over the first hole; with couplers, a magnet
    coupler 91968c01 on the two end studs of the middle rows at each end, its magnet out past the end."""
    J(m.new_submodel(name))
    base = J(m.place_on_grid("92339", "72", cell=[0, 0], to=[27, 5], level=0, model=name))["id"]
    out = {}
    for x, kind in ((80, "bogie"), (480, rear)):
        hole = J(m.connectors(base, near=[x, 4, 60], model=name))["connectors"][0]
        if kind == "motor":
            out["motor"] = J(m.attach("87574", "0", to=[hole["id"]], align=UP, model=name))
            continue
        pl = J(m.attach("4092b", "0", to=[hole["id"]], align=UP, model=name))["id"]
        for dx in (-30, 30):
            J(m.attach("2878c01", "0", onto=[pl], prefer=[x + dx, 12, 60], align=[UP, [[0, 0, 1], [1, 0, 0]]],
                       model=name))
    J(m.place_on_grid("3022", "4", cell=[3, 2], to=[4, 3], level=1, model=name))
    if couplers:
        for x, way in ((20, [-1, 0, 0]), (540, [1, 0, 0])):
            c = J(m.attach("91968c01", "0", onto=[base], prefer=[x, -8, 60], align=[UP, [[0, 0, -1], way]],
                           model=name))
            assert c["verdict"]["collisions"] == [], c
    out["id"] = J(m.add_part(name, "16", at=list(at)))["id"]
    return out


def test_a_train_on_its_track_stands_on_it(m):
    """A freight train on its oval "rode -15.7 LDU off the ground ... sat on its belly" in review(), and in
    sturdiness() its three vehicles "stood on nothing": its wheels' flanges reach 8.4 LDU below the rails' tops, past
    the bounds both looked in. The rails are what it stands on."""
    _oval(m)
    w = _vehicle(m, "wagon.ldr")["id"]
    J(m.ride([w], studs=0, apply=True))
    f = J(m.review(like="train"))["facts"]
    assert f["wheels_stand_on"].startswith("parts of the model"), f
    st = J(m.sturdiness())
    rows = st["pieces"]["largest"]
    wagon = [r for r in rows if r["parts"] == 8]          # a base, two bogie plates, four wheel holders, a plate
    assert wagon and wagon[0]["stands"] and wagon[0]["stands_on"].startswith("another piece"), rows
    assert "stand on nothing" not in json.dumps(st), st["summary"]


def test_ride_seats_a_wagon_whose_bogie_stands_on_a_curve_where_it_stands(m):
    """A wagon whose front bogie stood on the first piece of a curve, straight under the wagon, was "put on the
    rails" 8 LDU over them: the plain straight ride() measures against was laid along the curve, at 8 degrees to
    the bogie, and met its flanges. A bogie that turns is measured as it would stand turned."""
    _oval(m)
    w = _vehicle(m, "wagon.ldr")["id"]
    J(m.ride([w], studs=0, apply=True))
    J(m.ride([w], studs=12, toward="+x", apply=True))
    r = J(m.ride([w], studs=0))
    assert abs(r["vehicles"][0]["on_the_rails"]["moved_ldu"][1]) < 0.3, r["vehicles"][0]["on_the_rails"]
    assert "flange on a rail" not in r["says"], r["says"]


def test_a_train_motor_rides_on_its_two_axles_and_its_wheels_go_on_axles_through_it(m):
    """A loco on a Power Functions train motor and LEGO's bogie read "axles": 3 - the motor one axle at its middle
    - and nobody said the motor had no wheels: 87574 is drawn with its two axle tubes and no wheels, and its tubes
    had no connector. An axle 6 goes through each tube, a wheel 55423 on each end, flange in."""
    _oval(m)
    v = _vehicle(m, "loco.ldr", rear="motor")
    mo, loco = v["motor"], v["id"]
    assert mo["verdict"]["joined"] and mo["verdict"]["collisions"] == [], mo
    r = J(m.ride([loco], studs=0, apply=True))
    assert r["vehicles"][0]["axles"] == 4 and r["vehicles"][0]["carried_by"] == "two bogies that turn", r["vehicles"]
    assert r["motors_without_wheels"][0]["part"].endswith(mo["id"]) and "no wheels on an axle tube" in r["says"]
    tubes = [c for c in J(m.connectors(mo["id"], detail=True, model="loco.ldr"))["connectors"]
             if c["what"] == "axle hole"]
    assert len(tubes) == 2, tubes
    for t in tubes:
        a = J(m.attach("3706", "0", to=[t["id"]], model="loco.ldr"))
        assert a["verdict"]["joined"] == {mo["id"]: {"axle": 1}}, a
        for side in (-1, 1):
            wh = J(m.attach("55423", "0", onto=[a["id"]], prefer=[a["at"][0], a["at"][1], a["at"][2] + side * 50],
                            align=[[0, 0, 1], [0, 0, -side]], model="loco.ldr"))
            assert wh["verdict"]["joined"] == {a["id"]: {"axle": 1}} and wh["verdict"]["collisions"] == [], wh
    assert J(m.check(model="loco.ldr"))["collisions"] == []
    r = J(m.ride([loco]))
    assert r["vehicles"][0]["axles"] == 4 and "motors_without_wheels" not in r, r["vehicles"]
    assert abs(r["vehicles"][0]["on_the_rails"]["moved_ldu"][1]) < 2.5, r["vehicles"][0]["on_the_rails"]
    assert "once round the loop" in r["says"] and r["runs_into"] == [], r["says"]


def test_ride_tells_coupled_buffer_beams_that_meet_on_a_curve(m):
    """Two wagons with LEGO's magnet couplers set with their beams 3 LDU into each other ran "clear of everything"
    round R40 and said nothing of the beams: a pair of parts that met where the train stood was passed over for the
    whole run - and a coupler is one part with its 6.5-stud buffer beam, whose corners meet on the curve. Parts
    that stand into each other are said, and where they meet elsewhere later is told; magnets that only meet face
    to face are no collision, and their beams meet after 14.5 studs."""
    _oval(m, n=4)
    a = _vehicle(m, "wagon.ldr", couplers=True, at=(-310, -100, -60))["id"]
    lp = {p["part"]: p for p in J(m.list_parts(model="wagon.ldr"))["parts"]}
    assert lp["91968c01"]["low"][0] == -35.0 or lp["91968c01"]["high"][0] == 595.0, lp["91968c01"]
    for gap in (65, 70, 100):
        b = J(m.add_part("wagon.ldr", "16", at=[-310 + 560 + gap, -100, -60]))["id"]
        J(m.ride([b, a], studs=0, apply=True))
        r = J(m.ride([b, a], toward="+x"))
        assert "once round the loop" in r["says"] and r["runs_into"] == [], r["says"]
        into, t = r.get("vehicles_stand_into_each_other"), r.get("vehicles_touch")
        if gap == 65:
            assert into and into[0]["what"].startswith("Train Buffer Beam") and "stand into each other" in r["says"]
            assert t and t[0]["what"].startswith("Train Buffer Beam") and t[0]["its_what"].startswith("Train Buffer"), t
        elif gap == 70:
            assert not into and 10 <= t[0]["after_studs"] <= 20 and t[0]["its_what"].startswith("Train Buffer"), t
        else:
            assert not into and not t, (into, t)
        m.undo()
        m.undo()


def test_take_out_asks_of_a_whole_figure_not_of_its_seat(m):
    """A racing car's builder and a starfighter's asked take_out() of the pilot by its torso and by its hips and
    heard "does not come out", barred by the figure's own legs and arms: nothing took the figure as one. A part
    of a figure's body asks it of the body and what it wears - not of the chair it sits on (titled Minifig Chair)."""
    J(m.place_on_grid("3958", "Light_Bluish_Grey", cell=[0, 0], level=0))
    seat = J(m.place_on_grid("4079", "Black", cell=[2, 2], level=1, face="+z"))["id"]
    f = J(m.minifig(seat=seat, sitting=True))["ids"]
    for q in (f["torso"], f["hips"]):
        r = J(m.take_out(q))
        assert r["comes_out"] and r["way"] == "up" and seat not in r["figure"], r
        assert set(r["figure"]) == set(f.values()) and r["what"].startswith("a minifig of 10 parts"), r
    for c in ([0, 0], [4, 0], [0, 4], [4, 4]):                        # a roof over its head on four columns
        J(m.place_many([dict(part="3003", color="Red", cell=c, level=1 + 3 * j) for j in range(4)]))
    roof = J(m.place_on_grid("3958", "Trans_Clear", cell=[0, 0], level=13))
    assert not roof["verdict"]["collisions"], roof["verdict"]
    r = J(m.take_out(f["torso"]))
    assert not r["comes_out"] and not set(r["in_the_way"]) & set(f.values()), r
    assert J(m.take_out(f["headgear"]))["comes_out"]                    # the hair alone comes off its head


def test_check_says_which_piece_floats_over_which(m):
    """An Architecture model's tower of 200 parts stood a plate too high over its base; check() named the base's
    parts as `loose` (the base the smaller piece) and nothing said the tower floated. `floats_over` says which
    piece stands over which, by how much, and the hint how far to lower it."""
    J(m.place_on_grid("3958", "Dark_Bluish_Grey", cell=[0, 0], level=0))
    J(m.place_on_grid("3069b", "Tan", cell=[0, 0], to=[1, 0], level=1))
    items = [dict(part="3003", color="White", cell=c, level=2 + 3 * j)
             for j in range(8) for c in ([1, 1], [3, 1], [1, 3], [3, 3])]
    ids = J(m.place_many(items + [dict(part="3958", color="White", cell=[0, 0], level=26)]))["ids"]
    c = J(m.check())
    assert c["pieces"] == 2 and c["loose"] == [["p1", "p2"]], c
    f = c["floats_over"][0]
    assert f["parts"] == 33 and f["over"] == "p1" and f["gap_ldu"] == 4.0 and f["its_part"] in ids, f
    assert any("stand 4 LDU over p1" in h_ and "by 8 onto its studs" in h_ for h_ in c["hints"]), c["hints"]
    J(m.move_part(f["its_part"], by=[0, 8, 0], piece=True))
    c = J(m.check())
    assert c["pieces"] == 1 and "floats_over" not in c, c


def test_plan_shows_a_seats_studs_under_its_back_as_free(m):
    """The earlier runs' maps drew 5,884 free studs as taken - a minifig seat's under its back, an arch's lower ones,
    a bracket's, a 9V track's under its rails: a stud's own shape filled the cell over it unless it stood at the
    part's very top, and its top made a smooth top a level up that is not there (round 37's same-answers run, after
    the road plate's cut-outs)."""
    J(m.place_on_grid("3958", "Dark_Bluish_Grey", cell=[0, 0], level=0))
    J(m.place_on_grid("4079", "Red", cell=[2, 2], level=1))
    p = J(m.plan(level=2, cells=[[1, 1], [4, 4]]))
    assert p["free_studs"] == 2 and p["map"] == ["k=  1 ....", "k=  2 .oo.", "k=  3 .##.", "k=  4 .##."], p
    assert J(m.plan(level=3, cells=[[1, 1], [4, 4]]))["map"][1] == "k=  2 ....", "a smooth top over the studs"


def test_a_train_on_its_track_does_not_float_over_the_baseplate_under_the_track(m):
    """Two old tram stops' check() said their trams (166 and 168 parts) stood 11 LDU over the baseplate under the
    track, and the hint moved them down 11 - into the rails: the wheels' flanges reach under the rails' tops, so a
    train's lowest point is in its track, not over the plate (round 37's same-answers run over the earlier runs'
    models)."""
    _oval(m)
    J(m.add_part("3811", "2", at=[0, 8, 0]))             # under the straights, joined to them
    w = _vehicle(m, "wagon.ldr")["id"]
    J(m.ride([w], studs=0, apply=True))
    c = J(m.check())
    assert c["pieces"] == 2 and "floats_over" not in c, c.get("floats_over")
    assert not any("LDU over" in h_ for h_ in c["hints"]), c["hints"]


def test_a_part_loose_inside_a_parked_vehicle_is_still_told(m):
    """A City builder marked a fire engine parked in the street loose_on_purpose; a plate in its cab, joined to
    nothing once the cab's back wall moved, went with the mark, and the street's check() said one piece with
    nothing isolated. The mark is for the vehicle as it is built; a part loose inside it is told - unless that
    part is marked by its own id."""
    J(m.place_on_grid("3958", "Dark_Bluish_Grey", cell=[0, 0], level=0))
    J(m.new_submodel("car.ldr"))
    J(m.place_on_grid("3020", "Red", cell=[0, 0], to=[1, 3], level=0, model="car.ldr"))
    J(m.place_on_grid("3004", "Red", cell=[0, 0], to=[1, 0], level=1, model="car.ldr"))
    stray = J(m.place_on_grid("3023", "Red", cell=[0, 2], to=[1, 2], level=5, model="car.ldr"))["id"]
    car = J(m.add_part("car.ldr", at=[0, -100, 0]))["id"]
    J(m.loose_on_purpose([car], why="parked"))
    c = J(m.check())
    assert c["loose"] == [[f"{car}.{stray}"]] and f"{car}.{stray}" in c["isolated"], c
    assert [x["parts"] for x in c["loose_on_purpose"]] == [[car]], c["loose_on_purpose"]
    J(m.loose_on_purpose([f"{car}.{stray}"], why="a crate on the cab floor"))
    c = J(m.check())
    assert c["loose"] == [] and f"{car}.{stray}" not in c["isolated"], c


def test_stairs_to_a_floor_laid_already_start_below_it_and_say_a_floor_they_cut_apart(m):
    """A City fire station's builder laid the upper floor, then stairs(..., to_level=33): "from level 33 to 33 is
    0 plates" - the floor's own studs over the stairs' foot taken for the floor at their foot. With level= given,
    the opening cut the two-layer floor (a submodel that lifts off) and left strips held only by the walls: the
    floor fell apart by itself, and only lift_off() said so. The foot is looked for below the floor they climb
    to, and a floor the opening leaves in pieces by itself is said, with the way round it."""
    J(m.place_on_grid("3811", "Light_Bluish_Grey", cell=[0, 0], level=0))
    J(m.new_submodel("floor2.ldr"))
    J(m.add_part("floor2.ldr", at=[0, 0, 0]))
    J(m.slab([[0, 0], [7, 11]], color="Light_Bluish_Grey", level=28, model="floor2.ldr"))
    r = J(m.stairs([5, 1], "+z", to_level=30))
    assert "error" not in r and r["from_level"] == 0 and r["steps"] == 10, r
    f = r["floor_falls_apart"][0]
    assert f["model"] == "floor2.ldr" and f["pieces_by_itself"] > f["were"] == 1 and "opening=False" in r["warning"], r
    assert J(m.check(model="floor2.ldr"))["pieces"] == f["pieces_by_itself"]
    oc = r["opening_cells"]["cells"]
    J(m.undo())
    J(m.undo())
    J(m.slab([[0, 0], [7, 11]], color="Light_Bluish_Grey", level=28, model="floor2.ldr", leave=[oc]))
    r = J(m.stairs([5, 1], "+z", to_level=30, opening=False))
    assert "floor_falls_apart" not in r and not r["collisions"] and "in_the_way" not in r, r
    assert J(m.check(model="floor2.ldr"))["pieces"] == 1


def test_sturdiness_tells_a_model_that_tips_over_from_one_whose_seams_open(m):
    """A bouquet in a vase that tips at 0.26 N was "fragile" in the words a seam that opens is given ("a light
    touch opens it"), an Architecture tower standing straight on 12 studs "overhangs", and a City builder read the
    stairs' row's fixes as null. A piece that tips over on the table tips; the seams then grade apart (`seams`);
    a structure whose weight is over its studs tips over on them; each place says its fix."""
    items = []
    for j in range(26):                                                   # a 4 x 4 tower, its courses crossed
        a, b = (([0, 0], [3, 1]), ([0, 2], [3, 3])) if j % 2 == 0 else (([0, 0], [1, 3]), ([2, 0], [3, 3]))
        items += [dict(part="3001", color="White", cell=c0, to=c1, level=3 * j) for c0, c1 in (a, b)]
    J(m.place_many(items))
    r = J(m.sturdiness())
    assert r["grade"] == "fragile" and r["summary"].startswith("its seams hold, but a light touch"), r["summary"]
    assert r["seams"]["grade"] == "sturdy" and "a light touch tips it over" in r["grade_set_by"][0]["why"], r
    assert r["fixes"] == ["tips over on the table: " + r["grade_set_by"][0]["fix"]], r["fixes"]
    m.new_model("column")
    J(m.place_on_grid("3020", "Green", cell=[0, 0], to=[3, 1], level=0))
    J(m.place_many([dict(part="3001", color="White", cell=[0, 0], to=[3, 1], level=1 + 3 * j) for j in range(40)]))
    r = J(m.sturdiness())
    seam = next(x for x in r["easiest_to_push"] if x["what"] == "stands on a seam")
    assert seam["how"] == "tips over on its studs" and seam["fix"].startswith("a push at its top tips it"), seam
    assert "seams" not in r and r["summary"].startswith("it stands, but a light touch"), r["summary"]


@pytest.mark.parametrize("like", [None, "architecture"])
def test_tiles_are_held_to_the_family_the_model_was_set_against(m, like):
    """An Architecture model's builder was told by paving() that its tiles were too many "in the official modular
    buildings 14-22%" - the Architecture sets run to 62% of tiles. Once describe_model(like=) names the family,
    the tiles are held to its sets; until then the modulars, said to be the yardstick."""
    J(m.place_on_grid("3811", "Dark_Bluish_Grey", cell=[0, 0], level=0))
    J(m.place_many([dict(part="3005", color="White", cell=[i, k], level=1 + 3 * j)
                    for i in range(20, 32) for k in (20, 22) for j in range(5)]))
    if like:
        J(m.describe_model(like=like))
    r = J(m.paving([[0, 0], [13, 13]], colors="Tan", level=0, style="slabs", sizes=[[1, 2]]))
    assert r["parts"] == 98
    if like:
        assert "warning" not in r, r["warning"]
    else:
        assert "modular buildings 14-22%" in r["warning"] and "describe_model(like=...)" in r["warning"], r


def test_a_storeys_first_slab_is_in_no_way_of_the_storey_under_it(m):
    """A corner bookshop's builder laid its second floor's slab and heard it was in the first floor's way lifted
    straight up (in_a_storeys_way_up, 1.5 LDU) - its floor being a submodel of four parts, too few to be taken for
    a storey, its parts were weighed as if they were the main model's. The submodel a part is in, standing higher
    than a storey, lifts off first; a part the main model places over that storey is still told."""
    for sm in ("ground.ldr", "floor1.ldr", "floor2.ldr"):
        J(m.new_submodel(sm))
        J(m.add_part(sm, at=[0, 0, 0]))
    J(m.place_on_grid("3811", "Light_Bluish_Grey", cell=[0, 0], level=0, model="ground.ldr"))
    J(m.wall("Tan", cells=[[0, 0], [9, 9]], level=0, courses=10, model="ground.ldr"))
    J(m.slab([[0, 0], [9, 9]], "Light_Bluish_Grey", level=30, model="floor1.ldr"))
    J(m.wall("Tan", cells=[[0, 0], [9, 9]], level=32, courses=7, model="floor1.ldr"))
    r = J(m.slab([[0, 0], [9, 9]], "Light_Bluish_Grey", level=53, model="floor2.ldr"))
    assert r["parts"] == 4 and "in_a_storeys_way_up" not in r, r.get("in_a_storeys_way_up")
    assert J(m.lift_off(["floor2.ldr", "floor1.ldr"]))["all_lift_off"]
    m.undo()
    r = J(m.place_on_grid("3034", "Red", cell=[0, 1], to=[7, 2], level=53))     # the main model's own, over it
    assert r["in_a_storeys_way_up"]["parts"][0]["storey_is"] == "floor1.ldr", r


@pytest.mark.parametrize("part, up", [("3834", 2), ("3833", 2), ("4740", 1)])
def test_a_helmet_on_a_shelf_is_told_how_many_plates_up_clear_its_rim(m, part, up):
    """A fire station's builder put a fire helmet 3834 on a shelf; told to set it a plate up or tile the studs
    round it, it did both and it still collided - its brim comes down 12 LDU below its stud. The plates up are
    worked out from how far its rim comes down, and following them clears it."""
    J(m.place_on_grid("3666", "Light_Bluish_Grey", cell=[0, 0], to=[5, 0], level=0))
    r = J(m.place_on_grid(part, "White", cell=[2, 0], level=1))
    assert r["verdict"]["collisions"] and f"set it {up} plate" in r["stands_on_one_stud"], r
    assert "tile the studs round it" not in r["stands_on_one_stud"]
    m.undo()
    J(m.place_many([dict(part="4073", color="White", cell=[2, 0], level=1 + j) for j in range(up)]))
    r = J(m.place_on_grid(part, "White", cell=[2, 0], level=1 + up))
    assert not r["verdict"]["collisions"] and "stands_on_one_stud" not in r, r


def test_attach_says_when_no_seat_puts_the_part_near_prefer(m):
    """An Architecture builder asked for a 2 x 2 round tile 4150p03 centred on a jumper's one stud (prefer= at
    that stud) and got it 14 LDU off by a corner, with no word: its middle has no hole for a stud. A seat that puts
    the part's middle further across from prefer= than a third of a stud says so; a 14769, whose middle takes the
    stud, goes on centred and says nothing."""
    J(m.place_on_grid("3031", "Dark_Bluish_Grey", cell=[0, 0], to=[3, 3], level=0))
    b = J(m.place_on_grid("11211", "White", cell=[1, 0], to=[2, 0], level=1, face="-z"))["id"]
    j = J(m.attach("15573", "White", onto=[b]))
    assert j["at"] == [40.0, -40.0, 10.0], j
    r = J(m.attach("4150p03", "White", onto=[j["id"]], prefer=[40, -50, 10]))
    assert r["warning"].startswith("its middle is 14.1 LDU across from prefer="), r.get("warning")
    m.undo()
    r = J(m.attach("14769", "White", onto=[j["id"]], prefer=[40, -50, 10]))
    assert r["at"] == [40.0, -48.0, 10.0] and "warning" not in r, r


def test_attach_says_when_align_left_none_of_the_seats(m):
    """A starfighter's builder pushed an axle through five round bricks with align= keeping it level and heard
    "only 0 seats: candidate poses made no joint": the seats were there, the axle in them upright. Said so."""
    J(m.place_on_grid("3020", "Dark_Bluish_Grey", cell=[0, 0], to=[3, 1], level=0))
    ids = J(m.place_many([dict(part="3062b", color="White", cell=[1, 0], level=1 + 3 * j) for j in range(5)]))["ids"]
    r = J(m.attach("3706", "Black", onto=ids, to_all=True, align=[[[0, 1, 0], [0, 1, 0]]]))
    assert "error" in r and "seat(s) join it, but in none of them does the part stand as align= asks" in r["why"], r


def test_describe_model_says_its_wedge_plates_are_in_no_kind_though_theme_counts_them_with_the_slopes(m):
    """theme() reads Rebrickable's names, where a wing is a "Wedge Plate" and counts with the slopes (4 of Star
    Wars' 11.8 points); describe_model and the sets' measures read LDraw's "Wing" as no kind. A starfighter's
    builder set the two side by side; the model's share of them is said, and where they went."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    J(m.place_many([dict(part="3005", color="Light_Bluish_Grey", cell=[i, k], level=1)
                    for i in range(0, 28, 2) for k in range(0, 22, 2)]))
    J(m.place_many([dict(part="41769", color="Light_Bluish_Grey", cell=[30, 4 * k], level=1) for k in range(8)]))
    d = J(m.describe_model(like="star_wars"))["style"]
    assert d["parts"] >= 150 and "wedge plates (LDraw 'Wing ...'): in no kind here" in d["wedge_plates"], d


def test_a_road_plates_cut_outs_are_seen_by_paving_and_plan(m):
    """A road plate 69958 has its 64 studs a plate down in twelve cut-outs. Their own studs filled them: paving()
    found "no free studs at level 1" and plan() drew them shut and the solid squares between them open (round 37's
    City trial). Studs under a part's top fill nothing, and a part whose studs all stand so keeps its top band."""
    J(m.place_on_grid("69958", "Dark_Bluish_Grey", cell=[0, 0], level=0))
    rows = J(m.plan(level=1))["map"]
    assert rows[7].endswith("##oooo####oooo##") and rows[3].endswith("o######oo######o"), rows
    assert sum(r_.split(" ")[-1].count("o") for r_ in rows) == 64
    p = J(m.paving([[0, 0], [15, 15]], colors="White", style="slabs", sizes=[[1, 4], [2, 4]]))
    assert p["level"] == 1 and p["collisions"] == [] and p["parts"] >= 12, p
    c = J(m.check())
    assert c["pieces"] == 1 and c["n_collisions"] == 0


def test_lift_off_leaves_out_a_storey_with_no_parts_yet_and_says_so(m):
    """A modular's builder placed its roof submodel before building it and heard "no part 'p4' in this model" from
    lift_off. The empty section is left out, named, and the others are lifted."""
    for n_ in ("ground.ldr", "floor1.ldr", "roof.ldr"):
        J(m.new_submodel(n_))
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0, model="ground.ldr"))
    J(m.slab([[0, 0], [7, 7]], level=10, model="floor1.ldr"))
    ids = [J(m.add_part(n_, "16", at=[0, 0, 0]))["id"] for n_ in ("ground.ldr", "floor1.ldr", "roof.ldr")]
    r = J(m.lift_off(["roof.ldr", "floor1.ldr", "ground.ldr"]))
    assert r["left_out"]["ids"] == [ids[2]] and "roof.ldr) has no parts yet" in r["left_out"]["what"], r
    assert [x["section"] for x in r["sections"]] == [ids[1], ids[0]] and r["all_lift_off"]
    assert "no parts yet" in J(m.lift_off(["roof.ldr"]))["error"]

