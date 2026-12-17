"""What a designer needs beyond placing parts: a stud grid, the colours a part was made in, and one look over
the whole model."""
import json
from pathlib import Path

FIX = Path(__file__).parent / "fixtures"


def test_grid_stack(tmp_path, monkeypatch):
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("grid")
    base = json.loads(m.place_on_grid("3958", "Dark_Bluish_Grey", cell=[0, 0], level=0))      # 6 x 6 plate
    assert base["occupies"] == [[0, 0], [5, 5]] and base["top_level"] == 1.0
    b = json.loads(m.place_on_grid("3001", "Red", cell=[0, 0], level=1))                        # 2 x 4 brick on it
    assert b["occupies"] == [[0, 0], [3, 1]] and b["top_level"] == 4.0
    assert b["verdict"]["joined"] == {base["id"]: {"stud": 8}} and not b["verdict"]["collisions"]
    t = json.loads(m.place_on_grid("3001", "White", cell=[4, 0], level=1, turn=90))             # turned: 2 x 4 along z
    assert t["occupies"] == [[4, 0], [5, 3]] and t["verdict"]["joined"] == {base["id"]: {"stud": 8}}
    clash = json.loads(m.place_on_grid("3003", "Blue", cell=[3, 1], level=1))                   # into the first brick
    assert clash["verdict"]["collisions"]
    m.undo()
    assert json.loads(m.check())["ok"]


def test_colours_a_part_came_in(tmp_path, monkeypatch):
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("c")
    info = json.loads(m.part_info("3001"))
    assert info["colours"]["made_in"] > 20 and info["colours"]["most_common"][0]["sets"] > 100
    assert "this_colour" not in info["colours"]
    # one colour asked: was it ever made so (a builder asked 3005 in Pearl_Gold and was given twelve others; round 33)
    assert json.loads(m.part_info("3005", color="Pearl_Gold"))["colours"]["this_colour"]["made"] is False
    assert json.loads(m.part_info("3005", color="Red"))["colours"]["this_colour"]["sets"] > 100
    names = {r["name"] for r in json.loads(m.colours(part="2780", limit=50))["colours"]}
    assert "Black" in names and "Red" not in names                 # the friction pin is black
    # the two halves of a turntable are in the inventories only as the turntable, in the colour of its base:
    # each has the colours official models show it in (it was "no set inventory lists this part number")
    assert [r["name"] for r in json.loads(m.colours(part="48168"))["colours"]] == ["Black"]
    assert {r["name"] for r in json.loads(m.colours(part="48452"))["colours"]} == {"Dark_Bluish_Grey", "Light_Bluish_Grey"}
    # several parts: the colours all of them came in - a figure's torso and both arms (round 33)
    three = json.loads(m.colours(part="973, 3818,3819"))
    each = [{r["code"]: r["sets"] for r in json.loads(m.colours(part=p_))["colours"]} for p_ in ("973", "3818", "3819")]
    assert three["parts"] == ["973", "3818", "3819"]
    assert {r["code"]: r["sets"] for r in three["colours"]} == {c: min(e[c] for e in each) for c in set.intersection(*map(set, each))}
    assert "error" in json.loads(m.colours(part="973,zzz9"))
    # several parts and one colour: which of them came in it, each on its own, and what the rest came in (a town
    # square's designer found a torso, a hair and a leaf not made in its colours one call at a time; round 33)
    one = json.loads(m.colours("Dark_Green", part="973,3625,2423"))
    by = {r["part"]: r for r in one["each"]}
    assert one["color"] == "Dark_Green" and by["2423"]["made"] and by["2423"]["sets"] > 0 and "comes_in" not in by["2423"]
    assert not by["973"]["made"] and "White" in by["973"]["comes_in"] and not by["3625"]["made"]
    found = json.loads(m.parts_search("brick 2 x 4", color="Red"))["parts"]
    assert any(r["part"] == "3001" and r["sets_in_this_colour"] > 100 for r in found)
    assert json.loads(m.part_info("32556"))["moved_to"]["now"] == "32556a"


def test_a_script_that_placed_colours_never_made_hears_it_at_its_end(tmp_path):
    """Four builders of a city centre and a town square's designer met parts in colours no set had them in only
    in bom() at the end: the placing replies said `never_made_in` first, and their scripts printed `ids` and
    `collisions`. The process says it again on stderr when it ends, as the replay journal says its count
    (round 33)."""
    import os
    import subprocess
    import sys
    import brickcad
    code = ("import json\nfrom brickcad import mcp_server as m\nm.new_model('t')\n"
            "m.place_on_grid('3811', '2', cell=[0, 0], level=0)\n"
            "m.place_many([{'part': '3460', 'color': 'Pearl_Gold', 'cell': [2, 2], 'level': 1, 'to': [9, 2]}])\n"
            "m.place_on_grid('3062b', 'Dark_Tan', cell=[12, 2], level=1)\nm.place_on_grid('3062b', 'Dark_Tan', cell=[13, 2], level=1)\n"
            "m.place_on_grid('3001', 'Red', cell=[20, 2], level=1)\n")
    env = dict(os.environ, PYTHONPATH=str(Path(brickcad.__file__).parents[1]), BRICKCAD_OUT=str(tmp_path), BRICKCAD_REPLAY="0")
    got = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=600)
    line = next(x for x in got.stderr.splitlines() if "no set had them in" in x)
    assert "3062b in Dark_Tan (2 calls)" in line and "3460 in Pearl_Gold" in line and "3001" not in line
    # ... and at the call, the first time each part and colour come (a fire station's and a seaside bookshop's
    # designers met them in that summary only after the build was done - round 34)
    now = [x for x in got.stderr.splitlines() if "no set had it so" in x]
    assert len(now) == 2 and now[0].startswith("warning (brickcad): place_many: 3460 in Pearl_Gold")
    assert now[1].startswith("warning (brickcad): place_on_grid: 3062b in Dark_Tan") and "recolour(ids, color)" in now[1]


def test_bom_flags_a_colour_never_made(tmp_path, monkeypatch):
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "steer_car.mpd"))
    b = json.loads(m.bom())
    assert b["total"] == 119
    odd = {(x["part"], x["colour"]) for x in b["not_made_in_this_colour"]["lots"]}
    assert ("15462", "Dark_Bluish_Grey") in odd                    # the axle 5 with stop is reddish brown


def test_review_of_a_finished_design(tmp_path, monkeypatch):
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "steer_car.mpd"))
    r = json.loads(m.review())
    assert r["ok"] and not r["must_fix"]
    assert r["facts"]["parts"] == 119 and r["facts"]["stands"] and r["facts"]["moves"]["degrees_of_freedom"] == 5
    assert any("colours no set has had" in x["what"] for x in r["look_at"])
    assert not any("held on one joint line" in x["what"] for x in r["look_at"])      # only wheels turn freely
    # take a wheel's pin away: the wheel is loose, and the review says so first
    m.remove_part("p28")
    r = json.loads(m.review())
    assert not r["ok"] and any("pieces" in x["what"] or "joined to nothing" in x["what"] for x in r["must_fix"])


def test_a_part_waiting_for_its_pins_says_so(tmp_path, monkeypatch):
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("w")
    a = json.loads(m.add_part("32524", "Red", at=[0, 0, 0]))["id"]                 # beam 7
    b = json.loads(m.add_part("32524", "Blue", at=[0, 0, 20]))                      # a second beside it: holes in line
    assert "in line with those of " + a in b["verdict"]["not_joined_yet"]
    c = json.loads(m.add_part("32524", "Blue", at=[0, 100, 300]))                   # far away: touches nothing
    assert "touches no connector" in c["verdict"]["not_joined_yet"]


def test_grid_knows_a_parts_base_from_its_overhang(tmp_path, monkeypatch):
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("grid2")
    base = json.loads(m.place_on_grid("3958", "Dark_Bluish_Grey", cell=[0, 0], level=0))["id"]
    inv = json.loads(m.place_on_grid("3665a", "Red", cell=[2, 2], level=1))                 # inverted slope 2 x 1
    assert inv["occupies"] == [[2, 2], [2, 2]] and inv["covers"] == [[2, 1], [2, 2]] and inv["top_level"] == 4.0
    assert inv["verdict"]["joined"] == {base: {"stud": 1}}
    slope = json.loads(m.place_on_grid("3040b", "Red", cell=[0, 0], level=1, turn=90))      # slope 2 x 1: a foot of two cells
    assert slope["occupies"] == [[0, 0], [1, 0]] and slope["verdict"]["joined"] == {base: {"stud": 2}}
    fence = json.loads(m.place_on_grid("3633", "Black", cell=[1, 5], level=1))              # lattice fence 1 x 4
    assert fence["occupies"] == [[1, 5], [4, 5]] and fence["verdict"]["joined"] == {base: {"stud": 4}}
    look = json.loads(m.place_on_grid("3001", "Blue", cell=[2, 3], level=1, dry_run=True))
    assert look["occupies"] == [[2, 3], [5, 4]] and "id" not in look
    p = json.loads(m.plan(1))
    assert p["i"] == [0, 5] and p["k"] == [0, 5]
    assert p["map"][0].endswith("##oooo") and p["map"][5].endswith("o####o") and p["free_studs"] == 28
    assert json.loads(m.part_info("3665a"))["orientation"]["slope_faces"] == [0.0, 0.0, -1.0]   # toward its overhang


def test_a_wall_goes_round_a_door_and_a_window(tmp_path, monkeypatch):
    """Four walls round a rectangle, laid after a door frame and a window: room is left for both, bricks cross
    over them, corners interlock, and the whole house is one piece without a collision."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("house")
    json.loads(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    door = json.loads(m.place_on_grid("60596", "15", cell=[4, 2], level=0))
    win = json.loads(m.place_on_grid("60593", "15", cell=[10, 2], level=3))
    assert door["faces"]["glass_or_door_side"] == "+z" and win["top_level"] == 12
    plan = json.loads(m.wall("Tan", [[2, 2], [13, 9]], level=0, courses=7, dry_run=True))
    r = json.loads(m.wall("Tan", [[2, 2], [13, 9]], level=0, courses=7))
    assert plan["bricks"] == r["bricks"] == sum(r["by_part"].values()) and r["top_level"] == 21
    assert r["collisions"] == [] and r["pieces"] == 1 and "unsupported" not in r
    assert {x["because"] for x in r["left_open"]} == {f"{door['id']} stands there", f"{win['id']} stands there"}
    first = next(x for x in r["courses"] if x["level"] == 0 and x["line"].startswith("k=2"))
    assert first["bricks"].split()[1] == "_4"                       # the door's four cells
    over = next(x for x in r["courses"] if x["level"] == 18 and "k=2" in x["line"])
    assert "_" not in over["bricks"]                                # the course above the door runs through
    s = m._sess()
    assert s.check()["ok"]
    # the door goes in shut, the glass in its frame; one undo takes a whole wall back
    d = json.loads(m.attach("60616b", "70", onto=[door["id"]]))
    assert d["verdict"]["ok"] and d["seat"]["angle"] in (0.0, 180.0)
    g = json.loads(m.attach("60602", "47", onto=[win["id"]]))
    assert g["verdict"]["ok"] and g["verdict"]["joined"] == {win["id"]: {"fixed": 1}}
    n = len(s.model(None).refs)
    json.loads(m.wall("Red", [[2, 12], [9, 12]], level=0, courses=2))
    assert len(s.model(None).refs) > n
    m.undo()
    assert len(s.model(None).refs) == n


def test_a_door_seats_shut_and_opens_within_its_range():
    """A door's long finger sits in its frame's gap between two stubs: at one height, the official one, and shut
    by default on either hinge. An angle that is not free goes to the nearest that is, with a note."""
    from brickcad import mcp_server as m
    m.new_model("door")
    fr = json.loads(m.add_part("60596", "15", at=[0, 0, 0]))["id"]
    seats = json.loads(m.seats("60616b", onto=[fr]))["seats"]
    assert seats[0]["at"] == [-32.0, 0.0, 5.0] and seats[1]["at"] == [32.0, 0.0, 5.0]
    assert seats[0]["angle"] == 0.0 and seats[1]["angle"] == 180.0 and "offsets" not in seats[0]
    a = json.loads(m.attach("60616b", "70", onto=[fr], seat=1, angle=270))
    assert "not free there" in a["note"] and a["verdict"]["ok"] and 330 <= a["seat"]["angle"] <= 336


def test_what_blocks_the_nearest_seat_is_said():
    """A flower asked onto a stud beside a wall cannot go there clear of it (its petals reach 2 LDU past its cell):
    it is put under the plate instead - with a warning that names the wall and how deep, as check() measures it
    (0.9 to 2 LDU: a collision to check() too, not tight). A wall 5 LDU into the flower's cell: 2 LDU and more. On
    the grid the flower takes one cell."""
    from brickcad import mcp_server as m
    m.new_model("garden")
    base = json.loads(m.place_on_grid("91405", "2", cell=[0, 0], level=0))["id"]
    wall_ = json.loads(m.place_on_grid("3010", "19", cell=[4, 5], level=1))["id"]
    a = json.loads(m.attach("33291", "10", onto=[base], near=[90, -10, 90], within=6))
    assert a["at"] == [90.0, 0.0, 90.0] and wall_ in a["warning"] and "undo()" in a["warning"]
    assert f"{wall_} (0.9 LDU)" in a["warning"] and "calls tight" not in a["warning"] and "tight" not in a
    m.undo()
    json.loads(m.move_part(wall_, by=[0, 0, -5]))
    a = json.loads(m.attach("33291", "10", onto=[base], near=[90, -10, 90], within=6))
    assert a["at"] == [90.0, 0.0, 90.0] and f"{wall_} (2.0 LDU)" in a["warning"] and "calls tight" not in a["warning"]
    m.undo()
    json.loads(m.move_part(wall_, by=[0, 0, 5]))
    b = json.loads(m.attach("33291", "10", onto=[base], near=[170, -10, 170], within=6))
    assert b["at"] == [170.0, -16.0, 170.0] and "warning" not in b
    p = json.loads(m.place_on_grid("33291", "10", cell=[2, 2], level=1))
    assert p["occupies"] == [[2, 2], [2, 2]] and p["verdict"]["ok"] and "reaches_past_its_cells" in p
    assert json.loads(m.place_on_grid("3941", "15", cell=[10, 10], level=1, dry_run=True))["occupies"] == [[10, 10], [11, 11]]
    bp = json.loads(m.place_on_grid("3811", "2", cell=[20, 0], level=0, dry_run=True))
    assert bp["top_level"] == 0 and "baseplate" in bp


def test_can_it_be_put_together(tmp_path, monkeypatch):
    """A brick under a roof that was laid before it: not in the order built, but in another - the brick first.
    A house built course on course goes together as built."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "brick_under_a_roof.ldr"))
    r = json.loads(m.assembly_check())
    assert r["in_that_order"] is False and r["can_be_put_together"] is True
    late, = r["out_of_order"]["parts"]
    assert late["part"] == "p5" and "p4" in late["in_the_way"] and late["goes_in_if"] == "it is put in before p4"
    order = r["an_order_that_works"]
    assert sorted(order) == ["p1", "p2", "p3", "p4", "p5"] and order.index("p5") < order.index("p4")
    m.new_model("house")
    m.place_on_grid("3811", "2", cell=[0, 0], level=0)
    m.place_on_grid("60596", "15", cell=[4, 2], level=0)
    m.wall("Tan", [[2, 2], [13, 9]], level=0, courses=7)
    ok = json.loads(m.assembly_check())
    assert ok["in_that_order"] and ok["can_be_put_together"] and "out_of_order" not in ok


def test_a_dry_run_on_the_grid_says_what_it_would_hit(tmp_path, monkeypatch):
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("t")
    base = json.loads(m.place_on_grid("3811", "2", cell=[0, 0], level=0))["id"]
    wall_ = json.loads(m.place_on_grid("3010", "19", cell=[4, 5], level=0))["id"]
    hit = json.loads(m.place_on_grid("3001", "4", cell=[5, 5], level=0, dry_run=True))["would"]
    assert hit["join"] == {base: {"stud": 8}} and [c["part"] for c in hit["collide_with"]] == [wall_]
    free = json.loads(m.place_on_grid("3001", "4", cell=[5, 7], level=0, dry_run=True))["would"]
    assert free["collide_with"] == [] and len(m._sess().model(None).refs) == 2            # nothing was left behind
    assert json.loads(m.place_on_grid("60594", "15", cell=[8, 2], level=0, dry_run=True))["faces"]["glass_or_door_side"] == "+z"
    # several views in one picture
    pic = json.loads(m.render_model(views=[[25, 35], [25, 215], [75, 0]], name="views"))
    from PIL import Image
    assert Image.open(pic["picture"]).size == (2 * 560, 2 * 440) == tuple(pic["size"]) and len(pic["views"]) == 3


def test_turns_are_counted_one_way_in_every_tool(tmp_path, monkeypatch):
    """An upright hinge: a positive turn is counter-clockwise seen from above, in drive, travel and turn_joint."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("door")
    fr = json.loads(m.add_part("60596", "15", at=[0, 0, 0]))["id"]
    door = json.loads(m.attach("60616b", "70", onto=[fr]))["id"]
    t = json.loads(m.travel(door))
    assert t["driver"]["axis"] == [0.0, -1.0, 0.0]                                        # the hinge's axis points up
    lo, hi = t["range"]
    opens = 1.0 if hi > 5 else -1.0                                                       # the way that is free
    d = json.loads(m.drive(door, 40 * opens))
    tj = json.loads(m.turn_joint(door, fr, 40 * opens, dry_run=True))
    assert d["reached"] and tj.get("axis") == [0.0, -1.0, 0.0] and "error" not in tj
    shut = json.loads(m.turn_joint(door, fr, -40 * opens, until_contact=True, dry_run=True))
    assert abs(shut["turned"]) < 5                                                        # the other way it is against its frame


def test_a_house_with_walls_and_a_gable_roof(tmp_path, monkeypatch):
    """Frames first, walls round them, a roof on top: one piece, no collisions, every colour real, and it goes
    together in the order it was built (the bricks under the window come before the window)."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("house")
    m.place_on_grid("3811", "2", cell=[0, 0], level=0)
    m.place_on_grid("60596", "15", cell=[5, 2], level=0)
    m.place_on_grid("60593", "15", cell=[10, 2], level=3)
    json.loads(m.wall("Tan", [[2, 2], [13, 9]], level=0, courses=6))
    plan = json.loads(m.roof("Dark_Red", [[2, 2], [13, 9]], level=18, eaves=1, gables=1, gable_color="Tan", dry_run=True))
    r = json.loads(m.roof("Dark_Red", [[2, 2], [13, 9]], level=18, eaves=1, gables=1, gable_color="Tan"))
    assert plan["parts"] == r["parts"] and r["collisions"] == [] and r["pieces"] == 1 and r["ridge_runs_along"] == "x"
    # no 45-degree double slope was made in dark red: the 33-degree doubles close the ridge, one row over both sides
    assert r["ridge"] == "pointed: a row of double slopes (33 degrees)" and r["by_part"]["3299"] == 3
    assert [c["rows_across"] for c in r["courses"][:2]] == [[1, 2, 9, 10], [2, 3, 8, 9]]      # in one cell a course
    rv = json.loads(m.review())
    assert rv["ok"] and rv["facts"]["goes_together"] == dict(in_the_order_built=True, in_some_order=True)
    assert not any("colours no set" in x["what"] for x in rv["look_at"])
    red = json.loads(m.roof("Red", [[20, 2], [25, 13]], level=18, eaves=0, dry_run=True))     # red has the double slopes
    assert red["ridge"].startswith("pointed") and red["ridge_runs_along"] == "z" and red["top_level"] == 27
    odd = json.loads(m.roof("Red", [[2, 20], [13, 26]], level=18, dry_run=True))              # nine cells across
    assert odd["ridge"].startswith("flat, three studs wide")
    assert "error" in json.loads(m.roof("Red", [[0, 0], [5, 1]], level=3, eaves=0, dry_run=True))


def test_part_info_says_what_goes_with_a_part(tmp_path, monkeypatch):
    """Which door for this frame, which glass, which tyre: what the official sets do."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("t")
    door = json.loads(m.part_info("60596"))["goes_with"]["parts"]
    assert {"60623", "60616b"} <= {x["part"] for x in door} and len({x["part"] for x in door if x["joint"] == "hinge"}) == len([x for x in door if x["joint"] == "hinge"])
    assert json.loads(m.part_info("60593"))["goes_with"]["parts"][0]["part"] == "60602"
    assert any(x["joint"] == "tyre" for x in json.loads(m.part_info("56145"))["goes_with"]["parts"])
    # which wheels go on a holder's pins (a tram stop's taxi: "none of them join" read from the labels alone)
    wheels = json.loads(m.part_info("4600"))["goes_with"]["parts"]
    assert {"4624", "6014a"} <= {x["part"] for x in wheels if x["joint"] == "wheel"}
    assert json.loads(m.connectors("4624"))["connectors"][0].startswith("c0 bar hole")     # (was "stud hole")
    # a part with studs on top and nothing beneath that takes one (a curved train track): said before it is laid
    # down - the straight one takes the baseplate's studs under its sleepers (round 30)
    assert "nothing that takes a stud" in json.loads(m.part_info("53400"))["underneath"]
    assert "underneath" not in json.loads(m.part_info("53401"))
    assert "underneath" not in json.loads(m.part_info("3001"))
    assert "goes_with" not in json.loads(m.part_info("3001"))                 # a brick goes with everything
    assert "takes a stud, an axle or a pin through it" in " ".join(json.loads(m.part_info("15535"))["connectors"])
    assert json.loads(m.part_info("4265c"))["moved_to"]["now"] == "32123a"     # renumbered twice


def test_the_grid_of_any_part_s_studs(tmp_path, monkeypatch):
    """Cells and levels counted on a placed part's own studs: flat (the same as the world's grid), on the side
    stud of a brick, on a plate stood upright - and the world's grid moved half a stud."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("snot")
    base = json.loads(m.place_on_grid("3020", "71", cell=[0, 0], level=0))["id"]
    flat = json.loads(m.place_on_grid("3001", "4", cell=[0, 0], level=0, on=base))
    assert flat["at"] == [40.0, -32.0, 20.0] and flat["verdict"]["joined"] == {base: {"stud": 8}}
    side = json.loads(m.place_on_grid("87087", "15", cell=[6, 0], level=0))["id"]          # a stud on its side too
    tile = json.loads(m.place_on_grid("3070b", "14", cell=[0, 0], level=0, on=side))
    assert tile["grid"]["up_is"] == [0.0, 0.0, -1.0] and tile["verdict"]["joined"] == {side: {"stud": 1}}
    assert tile["grid"]["its_other_stud_faces"] == [[0.0, -1.0, 0.0]]
    top = json.loads(m.place_on_grid("3070b", "14", cell=[0, 0], level=0, on=side, up=[0, -1, 0], dry_run=True))
    assert top["grid"]["up_is"] == [0.0, -1.0, 0.0] and top["would"]["join"] == {side: {"stud": 1}}
    assert "error" in json.loads(m.place_on_grid("3070b", "14", cell=[0, 0], level=0, on=side, up=[1, 0, 0], dry_run=True))
    wall_ = json.loads(m.add_part("3032", "2", at=[200, -60, 0], rot=[1, 0, 0, 0, 0, 1, 0, -1, 0]))["id"]   # 4 x 6, upright
    p = json.loads(m.place_on_grid("3023", "4", cell=[0, 0], level=0, on=wall_))
    assert p["grid"]["k_runs_along"] == [0.0, -1.0, 0.0] and p["grid"]["cells"] == [6, 4]   # k runs up the face
    assert p["verdict"]["ok"] and p["verdict"]["joined"] == {wall_: {"stud": 2}}
    off = json.loads(m.place_on_grid("3001", "4", cell=[0, 0], level=0, origin=[310, 10], dry_run=True))
    assert off["at"] == [350.0, -24.0, 30.0]
    assert "error" in json.loads(m.place_on_grid("3001", "4", cell=[0, 0], level=0, on=tile["id"], dry_run=True))   # a tile has no studs


def test_steps_a_model_can_be_built_in(tmp_path, monkeypatch):
    """A model without steps is cut into steps that follow a buildable order - the brick goes in before the
    roof that would shut it out; one with steps keeps them, bar the parts that have to come earlier."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "brick_under_a_roof.ldr"))
    dry = json.loads(m.plan_steps(max_parts=2, dry_run=True))
    assert dry["order"] == ["p1", "p2", "p3", "p5", "p4"] and "rev" not in dry
    assert "not looked for in a dry run" in dry["hidden_parts"] and "still_hidden" not in dry      # (round 35)
    assert json.loads(m.assembly_check())["in_that_order"] is False             # a dry run changed nothing
    r = json.loads(m.plan_steps(max_parts=2))
    assert r["n_steps"] == 3 and len(r["steps"]) == 3 and r["had_steps"] is False
    steps = {x["id"]: x["step"] for x in json.loads(m.list_parts())["parts"]}
    assert steps["p5"] < steps["p4"] or (steps["p5"] == steps["p4"] and False) or steps["p5"] <= steps["p4"]
    after = json.loads(m.assembly_check())
    assert after["order_looked_at"].startswith("by step") and after["in_that_order"] and after["can_be_put_together"]
    m.undo()
    assert len({x["step"] for x in json.loads(m.list_parts())["parts"]}) == 1
    m.open_model(str(FIX / "flap_bird.mpd"))
    # a model with steps keeps them, and only what is shut out moves: here two pins that would have to go in
    # after both the parts they join, each with the part that slides on over it, and a gear behind its neighbour
    before = json.loads(m.assembly_check())
    assert before["in_that_order"] is False and before["can_be_put_together"] is True
    assert all(x["goes_in_if"].startswith("it is put in before p") for x in before["out_of_order"]["parts"])
    r = json.loads(m.plan_steps())
    assert r["had_steps"] and r["n_steps"] == 14 and "steps_cut_anew" not in r
    assert r["changed"] == len(r["moved_earlier"]) <= 8 and all(x["step"] < x["was"] for x in r["moved_earlier"])
    after = json.loads(m.assembly_check())
    assert after["in_that_order"] and after["can_be_put_together"]
    again = json.loads(m.plan_steps())                              # and steps that can be built are left alone
    assert again["changed"] == 0 and "rev" not in again and "nothing was changed" in again["note"]


def test_a_gear_train_to_order_and_parts_by_what_they_offer():
    """Twelve to one with the last shaft back on the first one's line and turning the same way - a clock's hands:
    four pairs whose offsets close, among them the diagonal 20:16 an agent found by hand. And the search that
    would have found its hollow hour shaft: gears that turn freely on an axle."""
    from brickcad import geartrain
    from brickcad import mcp_server as m
    r = geartrain.plan(12, same_axis=True, same_direction=True)
    assert r["trains"] and all(t["pairs"] % 2 == 0 and t["axle_lines"] == t["pairs"] for t in r["trains"])
    for t in r["trains"]:
        ratio, x, y = 1.0, 0, 0
        for st in t["stages"]:
            ratio *= st["driven_teeth"] / st["driver_teeth"]
            dx, dy = st["second_axle_from_first_studs"]
            x, y = x + dx, y + dy
            want = 1.25 * (st["driver_teeth"] + st["driven_teeth"])
            assert -0.45 <= 20 * (dx * dx + dy * dy) ** 0.5 - want <= 0.6          # a distance two holes can have
        assert abs(ratio - 12) < 1e-9 and (x, y) == (0, 0)                         # twelve to one, and it closes
    # the last wheel turns on the first axle and can carry a hand: a turntable's top, or the differential housing
    assert all(t["stages"][-1]["parts"][1] in ("6573", "18938", "99010") and "driven_wheel" in t["stages"][-1]
               for t in r["trains"])
    every = geartrain.plan(12, same_axis=True, same_direction=True, limit=60)["trains"]
    found = [sorted((st["driver_teeth"], st["driven_teeth"]) for st in t["stages"]) for t in every]
    assert sorted([(20, 16), (16, 16), (8, 24), (8, 40)]) in found                 # the first clock run's own train
    assert sorted([(12, 24), (24, 24), (12, 24), (20, 60)]) in found               # the second's, on a turntable
    # no gear on a shaft in between reaches the first axle, which runs through the whole stack
    for t in every:
        x = y = 0
        st = t["stages"]
        for i, s_ in enumerate(st[:-1]):
            x, y = x + s_["second_axle_from_first_studs"][0], y + s_["second_axle_from_first_studs"][1]
            on_shaft = ([s_["driven_teeth"]] if i > 0 else []) + ([st[i + 1]["driver_teeth"]] if i + 1 < len(st) - 1 else [])
            assert all(20 * (x * x + y * y) ** 0.5 >= 1.25 * g + 2.4 + 6.0 for g in on_shaft)
    one = geartrain.plan(3)["trains"][0]
    assert one["pairs"] == 1 and one["last_turns"] == "the other way" and one["stages"][0]["parts"] == ["3647", "3648b"]
    w = geartrain.plan(24)["with_a_worm"]["trains"][0]
    assert (w["gear_teeth"], w["pairs_after"]) == (24, 0)
    assert "none" in geartrain.plan(7.3, max_stages=2)
    m.new_model("g")
    free = json.loads(m.parts_search(has=["gear", "free on axle"]))["parts"]
    by = {x["part"]: x for x in free}
    assert by["6573"]["teeth"] == [16, 24] and "round hole" in by["6573"]["on_its_axle"] and "6542b" in by
    assert "3648b" not in by                                                       # a cross hole: fixed on its axle
    fixed16 = {x["part"] for x in json.loads(m.parts_search("gear", has=["16 teeth", "fixed on axle"]))["parts"]}
    assert "94925" in fixed16 and "6542b" not in fixed16
    info = json.loads(m.part_info("6573"))
    rings = {r_["teeth"]: r_ for r_ in info["gear"]["rings"]}
    assert rings[16]["at"][2] == -30.0 and rings[24]["at"][2] == 30.0              # which end is which
    prof = info["turning_room"]["about_each_axle"][0]["by_stretch"]
    assert any(abs(p["radius"] - 25.1) < 0.2 and p["along"] == [-25.0, 20.0] for p in prof)   # the body, not the gear
    old = json.loads(m.add_part("4265c", "71", at=[0, 0, 0]))
    assert "32123a" in old["renumbered"] and json.loads(m.list_parts())["parts"][0]["part"] == "32123a"


def test_a_dish_sits_by_its_sockets_and_near_centres_a_tile(tmp_path, monkeypatch):
    """A 10 x 10 dish, dome up, hangs below its own stud holes: on the grid it is put with those holes on the
    studs, its rim round the post. And attach(near=...) takes, of the seats on the studs near a point, the one
    that puts the part's middle there - a 1 x 8 tile centred on a 2 x 8 plate, not hanging off its end."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("d")
    m.place_on_grid("3941", "White", cell=[0, 0], level=0)
    post = json.loads(m.place_on_grid("3941", "White", cell=[0, 0], level=3))["id"]
    dish = json.loads(m.place_on_grid("50990a", "Red", cell=[0, 0], level=6))
    assert dish["verdict"]["joined"] == {post: {"stud": 4}} and not dish["verdict"]["collisions"]
    assert dish["at"] == [20.0, -56.0, 20.0]
    m.new_model("t")
    plate = json.loads(m.place_on_grid("3034", "White", cell=[0, 0], level=0))["id"]          # 2 x 8, along x
    tile = json.loads(m.attach("4162", "Red", onto=[plate], near=[80, -8, 10], within=12))
    row = next(r for r in json.loads(m.list_parts())["parts"] if r["id"] == tile["id"])
    assert abs(row["at"][0] - 80.0) < 0.5 and abs(row["at"][2] - 10.0) < 0.5 and "tied" not in tile


def test_a_minifig_in_one_call(tmp_path, monkeypatch):
    """A whole figure - hips, legs, torso, arms, hands, head, hair - stood on two studs by cell and level, another
    turned a quarter round with a helmet, a third sitting on a brick: each joined by its feet (or the backs of
    its legs) with nothing colliding, one piece with the plate; and its arm, head and legs turn."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("f")
    plate = json.loads(m.place_on_grid("41539", "Green", cell=[0, 0], level=0))["id"]       # 8 x 8
    a = json.loads(m.minifig(cell=[1, 1], level=1))
    assert a["joined"] == {plate: {"stud": 2}} and not a["collisions"] and a["stands_at"] == [40.0, -8.0, 30.0]
    assert list(a["ids"]) == ["hips", "leg_right", "leg_left", "torso", "arm_right", "arm_left", "hand_right",
                              "hand_left", "head", "headgear"]
    b = json.loads(m.minifig(cell=[6, 1], level=1, face=90, torso="Blue", legs="Black", headgear="3833", headgear_color="Yellow"))
    assert b["joined"] == {plate: {"stud": 2}} and not b["collisions"]
    seat = json.loads(m.place_on_grid("3003", "Tan", cell=[3, 5], level=1))["id"]            # a 2 x 2 brick to sit on
    c = json.loads(m.minifig(cell=[3, 6], level=4, face=0, sitting=True, headgear=""))
    assert c["joined"] == {seat: {"stud": 2}} and "headgear" not in c["ids"]
    chk = json.loads(m.check())
    assert chk["pieces"] == 1 and chk["n_collisions"] == 0
    mech = json.loads(m.mechanism())
    # (a figure's own joints are counted, and kept out of the model's motions: `a_figures_own_joints`)
    assert "turns_freely" not in mech and mech["motions"] == []
    free = {x["part"]: x for x in mech["a_figures_own_joints"]["turn"]}
    assert free[a["ids"]["arm_right"]]["on_a_friction_pin"] and a["ids"]["arm_left"] in free     # arms pose, and stay
    up = json.loads(m.turn_joint(a["ids"]["arm_right"], about=a["ids"]["torso"], angle=120))
    assert sorted(up["moved"]) == sorted([a["ids"]["arm_right"], a["ids"]["hand_right"]])
    assert json.loads(m.turn_joint(a["ids"]["head"], about=a["ids"]["torso"], angle=40))["moved"]
    assert "warning" in json.loads(m.minifig(at=[300, -100, 300]))                       # in mid air: said so
    m.undo()
    assert "error" in json.loads(m.minifig())


def test_a_beam_between_two_holes(tmp_path, monkeypatch):
    """Two parallel beams four studs apart: a hole of one and a hole three along on the other are five studs
    apart on the diagonal (3-4-5) - the tool says so, picks a 7-hole beam and lays it there; holes 4.47 studs
    apart get no beam and the reason; a thin liftarm on request."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("b")
    rz90 = [0, -1, 0, 1, 0, 0, 0, 0, 1]
    a = json.loads(m.add_part("32524", "71", at=[0, 0, 0], rot=rz90))["id"]
    b = json.loads(m.add_part("32524", "71", at=[0, -80, 0], rot=rz90))["id"]
    r = json.loads(m.beam_between(f"{a}:c7", f"{b}:c4"))
    assert r["apart_ldu"] == 100.0 and r["holes_apart"] == 5 and r["part"] == "32524" and r["ways"] == 2
    assert not r["verdict"]["collisions"] and r["fits"][0] == dict(part="32524", holes=7)
    pin = json.loads(m.attach("2780", "Black", to=[f"{a}:c7"]))
    assert set(pin["verdict"]["joined"]) == {a, r["id"]}                          # the pin goes through both
    none = json.loads(m.beam_between(f"{a}:c7", f"{b}:c5", place=False))
    assert none["fits"] == [] and abs(none["apart_ldu"] - 89.44) < 0.01 and "3-4-5" in none["no_fit"]
    thin = json.loads(m.beam_between(f"{a}:c7", f"{b}:c7", thin=True))
    assert thin["part"] == "11478" and thin["holes_apart"] == 4
    assert "error" in json.loads(m.beam_between(f"{a}:c7", "p99:c0"))


def test_assembly_check_on_a_base_with_vehicles_parked_in_it(lib, analyzer):
    import pytest
    """An old space base with a rover and a small ship parked in it, both placed submodels joined to the base
    across the way they would have to be pushed in: as the file has them - put in last - the ship is out of
    order, and told what it has to go in before; an order exists. A figure that stands under something that
    swings goes in with that swung aside - and so does the rover, under a panel on a hinge brick (p7 on 3937 /
    3938) tilted 24 degrees. (The two vehicles' steering wheels come off their stands by a straight pull: once
    counted as fitted together, when a part had to travel 6 LDU past its joint. The rover's look was once cut
    off by the three seconds such looks have: with the checks faster, it gets there.)"""
    from pathlib import Path
    from brickcad import assembly
    from brickcad.session import Session
    path = Path("corpus/omr/6951-1.mpd")
    if not path.exists():
        pytest.skip("the OMR corpus is not here")
    s = Session.open(path, lib=lib, analyzer=analyzer)
    r = assembly.check(s, "6951 - robot command center.ldr", budget=120, most=6)
    assert r["in_that_order"] is False and r["can_be_put_together"] is True and r["parts_that_cannot_go_in"] == 0
    late = {x["what"]: x for x in r["out_of_order"]["parts"]}
    assert "6951 - spaceship.ldr" in late and "6951 - rover.ldr" not in late
    assert all(x["goes_in_if"].startswith("it is put in before p") for x in late.values())
    aside = {x["part"]: x for x in r["goes_in_with_something_turned_aside"]["parts"]}
    assert set(aside) == {"p181", "p178"} and "minifig" in aside["p181"]["what"]
    assert aside["p178"]["what"] == "6951 - rover.ldr" and aside["p178"]["turn_aside"]["part"] == "p7"
    assert all(x["turn_aside"]["unit"] == "degrees" for x in aside.values())
    assert r["says"].startswith("NOT in the order as given: 3 parts")
    assert "not_looked_at" not in r and r["seconds"] < 60
    for sub in ("6951 - rover.ldr", "6951 - spaceship.ldr"):
        assert assembly.check(s, sub, budget=60)["says"] == "it can be built in the order as given"


def test_a_pin_does_not_go_in_after_both_the_beams_it_joins(tmp_path, monkeypatch):
    """Two beams side by side and two friction pins through both, the pins made last. A pin's collar sits
    between the beams and does not pass through a hole: each pin goes into the first beam, and the second is
    put on over them - the check says so, the order it offers has it so, and plan_steps() makes the steps so."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "pins_put_in_last.ldr"))
    r = json.loads(m.assembly_check())
    assert r["in_that_order"] is False and r["can_be_put_together"] is True
    rows = {x["part"]: x for x in r["out_of_order"]["parts"]}
    assert set(rows) == {"p3", "p4"} and rows["p3"]["goes_in_if"] == "it is put in before p2"
    assert r["an_order_that_works"] == ["p1", "p3", "p4", "p2"]
    p = json.loads(m.plan_steps(max_parts=2))
    assert p["order"] == ["p1", "p3", "p4", "p2"]
    assert json.loads(m.assembly_check())["in_that_order"] is True


def test_two_pinned_bricks_go_onto_their_plate_as_one_piece(tmp_path, monkeypatch):
    """Two bricks with holes stand side by side on a plate, a pin through both. Neither brick can come down on
    the plate's studs past the pin, nor slide onto the pin past the studs, and the pin's collar is between the
    two: the bricks and the pin are put together on the table and pressed onto the plate as one piece. The
    check finds that piece and the order within it; plan_steps() gives it a step of its own, and the check
    then passes - still saying that the step's parts go in as one piece."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "pinned_bricks_on_a_plate.ldr"))
    r = json.loads(m.assembly_check())
    assert r["in_that_order"] is False and r["can_be_put_together"] is True and r["parts_that_cannot_go_in"] == 0
    g = r["put_in_as_one"]["groups"]
    assert len(g) == 1 and {x["part"] for x in g[0]["parts"]} == {"p2", "p3", "p4"}
    assert g[0]["how"] == "built apart" and g[0]["goes_in"] == "down"
    assert r["an_order_that_works"] == ["p1", ["p2", "p4", "p3"]]                # brick, pin, brick - then the lot
    p = json.loads(m.plan_steps())
    assert p["n_steps"] == 2 and p["steps"][0] == {"step": 1, "parts": ["p1"]} and p["order"] == ["p1", ["p2", "p4", "p3"]] and p["put_in_as_one"]["groups"][0]["how"] == "built apart"
    assert {x["id"]: x["step"] for x in json.loads(m.list_parts())["parts"]} == {"p1": 1, "p2": 2, "p4": 2, "p3": 2}
    after = json.loads(m.assembly_check())
    assert after["in_that_order"] is True and after["put_in_as_one"]["groups"][0]["how"] == "built apart"
    assert "within their step" in after["put_in_as_one"]["what"]


def test_a_three_long_pin_counts_either_way_round(tmp_path, monkeypatch):
    """A 3-long pin has its collar a third of the way along, and a file draws it one way round or the other.
    Through two beams that lie side by side, with its third length sticking out, it goes in last whichever way
    it is drawn: turned so that the collar stops against the outer beam. A 2-long pin between the same two
    beams does not (its collar is between them)."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    rz90 = [0, -1, 0, 1, 0, 0, 0, 0, 1]
    for rot in ([1, 0, 0, 0, 1, 0, 0, 0, 1], [-1, 0, 0, 0, 1, 0, 0, 0, -1]):     # as it lies; turned end for end
        m.new_model("long_pin")
        m.add_part("32524", "71", at=[0, 0, 0], rot=rz90)                         # holes along x: x -10..10
        m.add_part("32524", "4", at=[20, 0, 0], rot=rz90)                         # x 10..30
        pin = json.loads(m.add_part("6558", "0", at=[20, 0, 0], rot=rot))          # x -10..50: a length sticks out
        assert pin["verdict"]["joined"] == {"p1": {"pin": 1}, "p2": {"pin": 1}} and not pin["verdict"]["collisions"]
        assert json.loads(m.assembly_check())["in_that_order"] is True, rot
    short = json.loads(m.add_part("2780", "0", at=[10, 0, 40]))
    assert short["verdict"]["joined"] == {"p1": {"pin": 1}, "p2": {"pin": 1}}
    r = json.loads(m.assembly_check())
    assert r["in_that_order"] is False and [x["part"] for x in r["out_of_order"]["parts"]] == [short["id"]]


def test_a_figure_between_two_walls_raises_its_arms(tmp_path, monkeypatch):
    """A figure standing in a gap two studs wide: hanging, its arms are in the walls. minifig() raises each to
    the first pose that is clear and says so; arms=[right, left] poses them as asked, collisions and all. A
    hat whose part has no connector here is warned of instead of leaving the figure in two pieces unsaid."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("cockpit")
    m.place_on_grid("3031", "71", cell=[0, 0], level=0)
    for i in (0, 3):
        for lv in (1, 4):
            assert json.loads(m.place_on_grid("3010", "15", cell=[i, 0], level=lv, turn=90))["verdict"]["joined"]
    r = json.loads(m.minifig(cell=[1, 1], level=1, face=0))
    assert r["joined"] == {"p1": {"stud": 2}} and r["collisions"] == []
    assert r["arms"]["right"] == r["arms"]["left"] and 15 <= r["arms"]["right"] <= 90
    assert "ran into p3, p5" in r["arms"]["note"]
    assert json.loads(m.check())["ok"]
    m.undo()
    r = json.loads(m.minifig(cell=[1, 1], level=1, face=0, arms=[0, 0]))
    assert len(r["collisions"]) >= 2 and r["arms"]["right"] == 0.0 and "note" not in r["arms"]
    m.undo()
    r = json.loads(m.minifig(cell=[1, 1], level=1, face=0, arms=[90, 90], headgear="4485b"))
    assert r["collisions"] == [] and "headgear_warning" not in r       # (a cap: on the head since round 31)
    m.undo()
    r = json.loads(m.minifig(cell=[1, 1], level=1, face=0, arms=[90, 90], headgear="2447b"))
    assert r["collisions"] == [] and "2447b joined nothing" in r["headgear_warning"]     # (a visor: a helmet's)
    # a part put on the grid where nothing holds it says so at once
    r = json.loads(m.place_on_grid("3005", "4", cell=[9, 9], level=1))
    assert r["verdict"]["joined"] == {} and "it joins nothing here" in r["warning"]


def test_a_pilot_goes_in_with_the_canopy_swung_open(tmp_path, monkeypatch):
    """A small spaceship an agent designed: the pilot sits under a canopy on a hinge. Put in after the canopy,
    the pilot is barred as the model stands - and goes in with the canopy swung open, which the check tries
    (the canopy driven as far as it goes) instead of leaving it to be judged."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "spaceship_canopy.mpd"))
    assert json.loads(m.assembly_check())["says"] == "it can be built in the order as given"
    m.set_step(["p65"], 99)                                            # the pilot last, after the canopy p54
    r = json.loads(m.assembly_check())
    assert r["in_that_order"] is True and "swung out of the way first" in r["says"]
    rows = r["goes_in_with_something_turned_aside"]["parts"]
    assert len(rows) == 1 and rows[0]["part"] == "p65" and rows[0]["turn_aside"]["part"] == "p54"
    assert rows[0]["turn_aside"]["unit"] == "degrees" and -120 <= rows[0]["turn_aside"]["by"] <= -45
    assert rows[0]["turn_aside"]["about"] == [1.0, 0.0, 0.0]


def test_a_click_hinge_seats_upright_and_in_line_with_its_other_half(tmp_path, monkeypatch):
    """The two halves of a click hinge (two fingers, one finger) mate with their axes either way round. The
    seat search offered only one - the second half upside down - because a hinge mated the other way round
    was measured a hinge's length off; the upright half in line with the first is a seat like any other."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    for a_, b_ in (("44302a", "44301b"), ("30540", "30541")):
        m.new_model("hinge")
        a = json.loads(m.add_part(a_, "71", at=[0, 0, 0]))["id"]
        hinge = [x for x in json.loads(m.seats(b_, onto=[a]))["seats"] if x["kinds"] == {"hinge": 1}]
        ups = [x for x in hinge if abs(x["rot"][1][1] - 1.0) < 1e-6]              # its studs up, like the first half's
        assert len(hinge) == 2 and len(ups) == 1 and abs(ups[0]["at"][1]) < 1e-6 and ups[0]["angles"]
        k = [x["seat"] for x in json.loads(m.seats(b_, onto=[a]))["seats"]].index(ups[0]["seat"])
        r = json.loads(m.attach(b_, "4", onto=[a], seat=ups[0]["seat"]))
        assert r["verdict"]["joined"] == {a: {"hinge": 1}} and not r["verdict"]["collisions"]


def test_a_battery_comes_out_from_behind_its_hatch(tmp_path, monkeypatch):
    """A robot an agent designed: a 1 x 2 brick on two studs in a slot behind a hatch on a hinge. take_out()
    says whether a part can be taken out of the model as it stands: the battery not with the hatch shut - but
    with the hatch swung open, which is tried; and then how: lifted off its studs over the sill, then drawn
    out forward. Two moves, where one straight push would not do."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "robot_hatch.mpd"))
    r = json.loads(m.take_out("p21"))
    assert r["comes_out"] is True and r["with_turned_aside"]["part"] == "p62" and r["with_turned_aside"]["unit"] == "degrees"
    assert -181 <= r["with_turned_aside"]["by"] <= -45 and "p33" in r["barred_as_it_stands_by"]
    m.drive("p62", by=-120, apply=True)                                # the hatch opened
    r = json.loads(m.take_out("p21"))
    assert r["comes_out"] is True and r["way"] == ["up", "-z"] and r["goes_in"] == ["+z", "down"]
    assert 4.0 < r["first_ldu"] < 20.0 and "two moves" in r["says"]
    m.undo()
    shut_in = json.loads(m.take_out("p15"))                            # the floor the battery stands on
    assert shut_in["comes_out"] is False and shut_in["in_the_way"] and shut_in["tried"]
    assert "error" in json.loads(m.take_out("p999"))


def test_planned_steps_of_a_wheel_on_pinned_towers_can_be_built(tmp_path, monkeypatch):
    """A Ferris wheel an agent designed, stepped as it thought of it: base, bricks, towers of beams pinned to
    each other, the wheel. With collars respected the towers and the wheel only go on as pieces put together
    first - the check finds them - and plan_steps() gives steps that pass the same check, each such piece a
    step of its own; asked again it changes nothing."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "ferris_wheel.mpd"))
    before = json.loads(m.assembly_check())
    assert before["in_that_order"] is False and before["can_be_put_together"] is True
    pieces = before["put_in_as_one"]["groups"]
    assert len(pieces) >= 3 and all(g["how"] == "built apart" for g in pieces)
    assert sum(isinstance(x, list) for x in before["an_order_that_works"]) >= 3     # each piece a list of its own
    p = json.loads(m.plan_steps())
    assert p["changed"] > 0 and p["put_in_as_one"]["groups"]
    after = json.loads(m.assembly_check())
    assert after["says"] == "it can be built in the order as given" and after["in_that_order"] is True
    assert all(g["how"] == "built apart" for g in after["put_in_as_one"]["groups"])
    again = json.loads(m.plan_steps())
    assert again["changed"] == 0 and "nothing was changed" in again["note"]


def test_named_poses_are_kept_with_the_model(tmp_path, monkeypatch):
    """A model meant to be posed is delivered with its poses. keep_pose() remembers how it stands under a name,
    show_pose() puts it back there (or lists them), the file carries them through a save, and the
    instructions end with a page for each."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "head_on_a_ball.ldr"))
    assert json.loads(m.keep_pose("as built")) == {"pose": "as_built", "parts": 5, "kept": "new", "poses": ["as_built"]}
    m.drive("p4", by=25, axis=[0, 1, 0], apply=True)
    assert json.loads(m.keep_pose("head turned"))["poses"] == ["as_built", "head_turned"]
    listed = {x["name"]: x["parts_that_stand_elsewhere_now"] for x in json.loads(m.show_pose())["poses"]}
    assert listed == {"as_built": 2, "head_turned": 0}
    back = json.loads(m.show_pose("as built"))
    assert back["moved"] == 2 and json.loads(m.check())["ok"]
    path = tmp_path / "posed.ldr"
    m.save_model(str(path))
    assert sum("!BRICKCAD POSE" in ln for ln in path.read_text().splitlines()) == 10
    m.open_model(str(path))
    listed = {x["name"]: x["parts_that_stand_elsewhere_now"] for x in json.loads(m.show_pose())["poses"]}
    assert listed == {"as_built": 0, "head_turned": 2}
    assert json.loads(m.show_pose("head_turned"))["moved"] == 2
    m.undo()
    r = json.loads(m.make_instructions(out_dir=str(tmp_path / "book")))
    assert r["pose_pages"] == ["as_built", "head_turned"] and (tmp_path / "book" / f"{r['steps'] + 2:03d}.png").exists()
    assert "no pose" in json.loads(m.show_pose("flying"))["error"]


def test_parts_put_in_before_anything_holds_them(tmp_path, monkeypatch):
    """A crane an agent built, its steps set by hand: the actuator with its bracket, its input axle and bevel -
    six parts - drawn where they will hang in step 3, three steps before the crank's shaft goes through the
    bracket and holds them. Every part can be pushed in in that order, so the check passed it; nobody could
    build it (the designer said so: "assembly_check accepts this because it checks insertion, not support").
    The check now names the group, the step that ties it in and by what; plan_steps() moves it there and closes
    the emptied steps up. The two sides of the chassis, loose from step 1 to 6, are not counted: they stand on
    the table like the rest of what is built."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "crane_hook_block.mpd"))
    c = json.loads(m.assembly_check())
    air, *one_ahead = c["built_in_the_air"]["groups"]
    assert c["in_that_order"] is True and air["parts"] == ["p15", "p16", "p18", "p17", "p19", "p20"] and air["n"] == 6
    assert air["from_step"] == 3 and air["tied_in_at_step"] == 6 and air["tied_in_by"] == ["p25"]
    # one step ahead with nothing under them: two half bushes and a beam a step before the axle through them,
    # a beam before its pin (official models hardly do that: 9 groups in the 2,357 steps of 65 official models)
    assert [g["parts"] for g in one_ahead] == [["p46"], ["p72"], ["p73"], ["p77"]]
    assert all(g["tied_in_at_step"] - g["from_step"] == 1 and "rests_on" not in g for g in one_ahead)
    assert any("hanging in the air" in x["what"] for x in json.loads(m.review())["look_at"])
    p = json.loads(m.plan_steps())
    moved = p["moved_later"][0]
    assert p["changed"] == 10 and moved["parts"] == air["parts"] and moved["was_step"] == 3 and p["n_steps"] == 12
    assert "make_submodel" in moved["better_as_a_sub_assembly"] and len(p["moved_later"]) == 5
    after = json.loads(m.assembly_check())
    assert after["in_that_order"] is True and "built_in_the_air" not in after
    steps = {x["id"]: x["step"] for x in json.loads(m.list_parts())["parts"]}
    assert sorted(set(steps.values())) == list(range(1, 13)) and steps["p15"] == steps["p25"] == moved["step"]
    assert json.loads(m.plan_steps())["changed"] == 0                         # and nothing more to do


def test_what_a_group_in_the_air_rests_on_is_named_the_same_every_time(tmp_path):
    """A helicopter's rotor head, built three steps before what ties it in, lies on two units at once (p54 and p60):
    the one named is the first built - it was the one met first in a set of their ids, which Python orders anew in
    each process (review() said p54 in one run, p60 in the next; round 36)."""
    import os
    import subprocess
    import sys
    code = ("import json, sys; from brickcad import mcp_server as m; m.open_model(sys.argv[1]); "
            "print(json.dumps([g.get('rests_on') for g in "
            "json.loads(m.assembly_check())['built_in_the_air']['groups']]))")
    seen = set()
    for seed in ("1", "2", "3", "4"):
        env = dict(os.environ, PYTHONHASHSEED=seed, BRICKCAD_MODEL_MEMO="0", BRICKCAD_OUT=str(tmp_path / seed))
        out = subprocess.run([sys.executable, "-c", code, str(FIX / "heli_engine_rotor.mpd")], env=env,
                             capture_output=True, text=True, timeout=600)
        assert out.returncode == 0, out.stderr[-2000:]
        seen.add(out.stdout.strip().splitlines()[-1])
    assert seen == {json.dumps(["p54"])}


def test_window_frames_a_step_before_the_plate_that_holds_them(tmp_path, monkeypatch):
    """A drawbridge an agent built, as it stood before its designer saw the trouble by reasoning ("I caught this
    by reasoning, not from the tool"): the end windows of a tower - frame and glass - set in their openings with
    nothing under them, one step before the 4 x 6 plate that lies across the tower and holds them from above.
    Every part can be pushed in in that order and one step ahead used to pass; nobody can build it. One step
    ahead now counts when the group has nothing to lie on and is not a step of its own; the deck - fifteen parts
    lying on the far pier from step 7, tied in by its axles in step 10 - was counted before and is still.
    plan_steps() moves each to what ties it in and says of the deck that it is better made a sub-assembly."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "bridge_windows_in_the_air.mpd"))
    c = json.loads(m.assembly_check())
    groups = c["built_in_the_air"]["groups"]
    assert c["in_that_order"] is True and [g["n"] for g in groups] == [15, 2, 2, 2]
    deck, w1, w2, w3 = groups
    assert deck["tied_in_at_step"] - deck["from_step"] == 3 and deck["rests_on"]
    assert w1["tied_in_at_step"] - w1["from_step"] == 2
    assert all(g["tied_in_at_step"] - g["from_step"] == 1 and "rests_on" not in g for g in (w2, w3))
    p = json.loads(m.plan_steps())
    assert [x["n"] for x in p["moved_later"]] == [15, 2, 2] and "make_submodel" in p["moved_later"][0]["better_as_a_sub_assembly"]
    after = json.loads(m.assembly_check())
    assert after["in_that_order"] is True and "built_in_the_air" not in after
    assert after["a_step_ahead_of_what_holds_them"] >= 1          # the last window: a step of its own before the plate
    assert json.loads(m.plan_steps())["changed"] == 0


def test_fresh_steps_for_a_lift_pass_their_own_check(tmp_path, monkeypatch):
    """A lift an agent built: a worm in a gearbox housing (no straight push takes the two apart: fitted together
    in the hand), half bushes and a reel on axles that come a step later. Asked for fresh steps, plan_steps()
    gave the housing and its worm a step of their own - which assembly_check() then called out of order - and
    cut the bushes and the reel a step ahead of their axles; the designer set the steps by hand. Parts of one
    step that only each other keep out are fitted together in the by-steps check too; a part that cannot be
    moved to what ties it in no longer stops the others from being moved; and what lies inside a part (the
    worm in its housing) waits there."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "lift.mpd"))
    p = json.loads(m.plan_steps(max_parts=6, keep_steps=False))
    assert p["had_steps"] and p["put_in_as_one"]["groups"][0]["parts"] == ["p58", "p60"]
    assert sorted(x["parts"][0] for x in p["moved_later"]) == ["p49", "p54", "p55", "p63"]
    a = json.loads(m.assembly_check())
    assert a["in_that_order"] is True and "built_in_the_air" not in a
    assert a["put_in_as_one"]["groups"][0]["how"] == "fitted together"
    assert json.loads(m.plan_steps())["changed"] == 0


def test_a_lone_part_one_step_ahead_goes_in_with_what_ties_it_in(tmp_path, monkeypatch):
    """A wiper linkage an agent built: the beam that joins the two levers was a step of its own, one step
    before the levers and the pin that hold it. That is in the air - and the mend for a step of its own (move
    the step to just before the one that ties it in) moved nothing: plan_steps() said moved_later twelve
    times, from step 5 to step 5, and the check went on saying the beam hung in the air. A lone part right
    before its tie goes into the tie's step, and the step it leaves is closed up. `steps` is the list of
    steps (three designers in a row had walked it as one), `n_steps` the count."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "wiper_beam_in_the_air.mpd"))
    air = json.loads(m.assembly_check())["built_in_the_air"]["groups"][0]
    assert air["parts"] == ["p17"] and air["from_step"] == 5 and air["tied_in_at_step"] == 6
    p = json.loads(m.plan_steps())
    assert p["changed"] == 1 and len(p["moved_later"]) == 1 and p["n_steps"] == 11 and len(p["steps"]) == 11
    row = p["moved_later"][0]
    assert row["parts"] == ["p17"] and "its own step is closed up" in row["goes_in_with"]
    with_it = next(x for x in p["steps"] if "p17" in x["parts"])
    assert "p21" in with_it["parts"] and with_it["step"] == 5 and "biggest_step" not in p
    a = json.loads(m.assembly_check())
    assert a["in_that_order"] and not a.get("built_in_the_air")
    assert json.loads(m.plan_steps())["changed"] == 0


def test_a_group_tied_to_a_second_baseplate_leaves_the_baseplate_on_the_table(tmp_path, monkeypatch):
    """A town square on sixteen baseplates, tied to each other only by seam tiles at the end: a lamp put in
    place a step before what holds it, on the second plate, was rightly in the air - but once it was tied to
    that plate the plate and all on it (572 parts) were "built in the air" with it, until the seam tiles
    tied them to the first plate a hundred steps on. What joins a group standing on the table is tied in
    then; the plate stays on the table (round 33)."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("t")
    a = json.loads(m.place_on_grid("3958", "Green", cell=[0, 0], level=0))["id"]
    on_a = json.loads(m.place_on_grid("3005", "Red", cell=[1, 1], level=1))["id"]
    b = json.loads(m.place_on_grid("3958", "Green", cell=[6, 0], level=0))["id"]
    lamp = json.loads(m.place_on_grid("4073", "Yellow", cell=[8, 2], level=4))["id"]
    post = json.loads(m.place_on_grid("3005", "Black", cell=[8, 2], level=1))["id"]
    seam = json.loads(m.place_on_grid("3022", "Green", cell=[5, 3], level=1))["id"]
    for ids, st in (([a, on_a], 1), ([b], 2), ([lamp], 3), ([post], 5), ([seam], 8)):
        m.set_step(ids, st)
    air = json.loads(m.assembly_check())["built_in_the_air"]["groups"]
    assert [(g["parts"], g["from_step"], g["tied_in_at_step"], g["tied_in_by"]) for g in air] == [([lamp], 3, 5, [post])]


def test_a_wall_gives_its_bricks_course_by_course(tmp_path, monkeypatch):
    """Three courses round a rectangle: the ids of each course by themselves, lowest first - to give each
    course its own step a designer had to count bricks in the `courses` text and cut the flat list."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("t")
    m.place_on_grid("3028", "Black", cell=[0, 0], level=0)
    w = json.loads(m.wall("White", cells=[[0, 0], [5, 3]], level=1, courses=3))
    by = w["ids_by_course"]
    assert [c["level"] for c in by] == [1, 4, 7] and sum(len(c["ids"]) for c in by) == w["bricks"]
    assert [x for c in by for x in c["ids"]] == w["ids"]
    for n, c in enumerate(by):
        assert "error" not in json.loads(m.set_step(c["ids"], n + 2))
    one = json.loads(m.wall("White", cells=[[0, 5], [5, 5]], level=1, courses=1))
    assert "ids_by_course" not in one and len(one["ids"]) == one["bricks"]


def test_a_half_cylinder_says_where_its_flat_side_is(tmp_path, monkeypatch):
    """A half cylinder has a straight side and a round one, and nothing told which was where (`faces` was
    empty: a designer worked it out from the box). `flat_sides` says it after any turn, face= turns the flat
    side the way asked; a plain brick asked to face a way says that it has no side to face."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("t")
    m.place_on_grid("3028", "Black", cell=[0, 0], level=0)
    r = json.loads(m.place_on_grid("6259", "White", cell=[4, 4], level=1, dry_run=True))
    assert r["faces"]["flat_sides"] == ["+z"]
    r = json.loads(m.place_on_grid("6259", "White", cell=[4, 4], level=1, face="-x", dry_run=True))
    assert r["turn"] == 270 and r["faces"]["flat_sides"] == ["-x"] and "flat side" in r["faced"]
    r = json.loads(m.place_on_grid("2577", "White", cell=[4, 4], level=1, dry_run=True))     # a quarter round
    assert len(r["faces"]["flat_sides"]) == 2
    r = json.loads(m.place_on_grid("3004", "White", cell=[4, 4], level=1, face="-z", dry_run=True))
    assert "faces" not in r and "the same turned half round" in r["face_note"]


def test_a_dome_that_cannot_sit_centred_says_so(tmp_path, monkeypatch):
    """The smooth 4 x 4 dome has its stud holes where a 4 x 4 round brick has no studs: every seat on it is
    off centre, and the list of seats alone did not say that none could be centred (a designer read the
    dome's connectors to find out). The faceted one does sit centred, and says nothing."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("t")
    m.place_on_grid("3031", "Black", cell=[0, 0], level=0)
    base = json.loads(m.place_on_grid("87081", "White", cell=[0, 0], level=1))["id"]
    r = json.loads(m.seats("86500", "White", onto=[base], align=[[0, -1, 0], [0, -1, 0]]))
    assert r["n"] > 0 and r["not_centred"]["off_ldu"] == {"x": 0.0, "z": 20.0} and "centre on centre" in r["not_centred"]["what"]
    r = json.loads(m.seats("30208", "White", onto=[base], align=[[0, -1, 0], [0, -1, 0]]))
    assert r["n"] > 0 and "not_centred" not in r
    r = json.loads(m.seats("3941", "White", onto=[base], align=[[0, -1, 0], [0, -1, 0]]))    # a smaller part: no centre to expect
    assert "not_centred" not in r


def test_a_wheel_with_a_blind_hole_goes_on_the_end_of_an_axle(tmp_path, monkeypatch):
    """A wheel whose axle hole has the hub's face behind it (the part data gives the hole as its primitive is:
    open). Asked onto a bare axle it had no seat at all - "all 6 candidate seats collide" - the place it was
    slid to being one where the mesh barely let the axle into the hub; and an 8-long axle put through two such
    wheels by coordinates collided 0.9 LDU with nothing to say why. Now the hole is known to be blind: the
    wheel is pushed home on either end of the axle, connectors() says which way the hole is open, and an axle
    through the hub is called that."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("t")
    brick = json.loads(m.add_part("3700", "Red", at=[0, 0, 0]))["id"]
    axle = json.loads(m.attach("3707", "Black", onto=[brick]))["id"]
    assert "blind: open only toward [0.0, 0.0, 1.0]" in json.loads(m.part_info("18976"))["connectors"][0]
    assert "blind" not in json.loads(m.part_info("3713"))["connectors"][0]            # a bush: open at both ends
    assert "blind: open only toward" in json.loads(m.part_info("59443"))["connectors"][0]    # an axle joiner's wall
    r = json.loads(m.seats("18976", "Pearl_Silver", onto=[axle]))
    assert r["n"] == 2 and sorted(x["at"][2] for x in r["seats"]) == [-70.0, 70.0]
    assert all(abs(x["slide"][0][1] - x["slide"][0][0]) == 16.0 for x in r["seats"])    # from pushed home to barely on
    w = json.loads(m.attach("18976", "Pearl_Silver", onto=[axle]))
    assert w["verdict"]["ok"] and abs(w["at"][2]) == 70.0
    hub = json.loads(m.inspect_part(w["id"]))
    assert "blind" in json.loads(m.connectors(w["id"]))["connectors"][0]
    # the same wheel 10 LDU further in: the axle is through the hub
    far = json.loads(m.add_part("18976", "Pearl_Silver", at=[0.0, 10.0, -w["at"][2] * 6 / 7], rot=[[-1, 0, 0], [0, 1, 0], [0, 0, -1]]
                                if w["at"][2] < 0 else hub["rot"]))
    why = [c.get("why", "") for c in far["verdict"]["collisions"]]
    assert why and "through the closed end of a hole" in why[0] and "10.0 LDU" in why[0]


def test_a_part_swapped_in_place_and_the_wheels_one_by_one(tmp_path, monkeypatch):
    """A car that "does not stand" because one tyre is bigger than the other three: physics() said `stands`
    false and named one part on the ground - nothing about the wheels; finding the odd tyre took a settle, a
    physics and an undo, and replacing it a remove and an add with the pose worked out by hand (a new id at the
    end of the build order). Now the tyres are listed one by one with how far each is off the floor and their
    sizes, and swap_part puts another part where one is - same id, place and step."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("w")
    ids = [json.loads(m.add_part(p, "Rubber_Black", at=[x, 0, z]))["id"]          # (the second part without a
           for p, x, z in (("44309", 0, 0), ("44309", 200, 0), ("44309", 0, 300), ("15413", 200, 300))]   # connector: no error)
    w = json.loads(m.physics())["stability"]["wheels"]
    assert w["what"] == "tyres" and w["n"] == 4 and w["on_the_floor"] == [ids[3]]
    assert [r["id"] for r in w["off_the_floor"]] == ids[:3] and all(r["off_the_floor_ldu"] > 5 for r in w["off_the_floor"])
    assert [(r["part"], r["n"]) for r in w["sizes"]] == [("15413", 1), ("44309", 3)] and "different sizes" in w["why"]
    r = json.loads(m.swap_part(ids[3], "44309"))
    assert (r["id"], r["was"], r["now"], r["at"]) == (ids[3], "15413", "44309", [200.0, 0.0, 300.0]) and "verdict" in r
    w = json.loads(m.physics())["stability"]["wheels"]
    assert w["on_the_floor"] == ids and not w["off_the_floor"] and "sizes" not in w and "why" not in w
    rows = json.loads(m.list_parts())["parts"]
    assert [p["id"] for p in rows] == ids and rows[3]["part"] == "44309" and rows[3]["step"] == 1
    assert json.loads(m.undo())["undone"] and json.loads(m.list_parts())["parts"][3]["part"] == "15413"
    assert "error" in json.loads(m.swap_part("p99", "44309")) and "error" in json.loads(m.swap_part(ids[0], "nosuchpart"))


def test_submodels_nothing_places_and_a_model_compared_with_the_one_it_was_made_from(tmp_path, monkeypatch):
    """After the placings of a submodel were removed its definition stayed in the file: bom() counted its parts
    (470 for a model of 425) without a word, and no tool deleted it. And bom(compare_to=<the model this one
    was made from>) answered "KeyError: part" - it read the model file as a parts list."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("car")
    brick = json.loads(m.add_part("3001", "Red", at=[0, 0, 0]))["id"]
    base = tmp_path / "base.ldr"
    m.save_model(str(base))
    m.new_submodel("axle")
    axle = json.loads(m.add_part("3706", "Black", at=[0, 0, 0], model="axle"))["id"]
    assert "id" in json.loads(m.attach("3713", "Light_Bluish_Grey", onto=[axle], model="axle"))
    placed = json.loads(m.add_part("axle.ldr", "16", at=[0, -60, 0]))["id"]
    b = json.loads(m.bom())
    assert b["total"] == 3 and "in_submodels_placed_nowhere" not in b
    c = json.loads(m.bom(compare_to=str(base)))
    assert (c["parts"], c["parts_there"], c["n_added"], c["n_taken_out"]) == (3, 1, 2, 0)
    assert sorted(r["part"] for r in c["added"]) == ["3706", "3713"] and c["taken_out"] == []
    json.loads(m.recolour([brick], "Blue"))
    c = json.loads(m.bom(compare_to=str(base)))                    # a part recoloured: one taken out, one added
    assert c["n_added"] == 3 and [(r["part"], r["colour"]) for r in c["taken_out"]] == [("3001", "Red")]
    # a parts list without its columns says what it wants
    bad = tmp_path / "list.csv"
    bad.write_text("id,qty\n3001,2\n")
    assert "no column named part" in json.loads(m.bom(compare_to=str(bad)))["error"]
    # the placing removed: the definition stays, and is said to
    assert "still placed" in json.loads(m.remove_submodel("axle"))["error"]
    r = json.loads(m.remove_part(placed))
    assert r["placed_nowhere_now"]["submodels"] == {"axle.ldr": 2}
    b = json.loads(m.bom())
    left = b["in_submodels_placed_nowhere"]
    assert b["total"] == 3 and left["parts"] == 2 and left["total_placed"] == 1 and left["submodels"] == {"axle.ldr": 2}
    assert json.loads(m.bom(compare_to=str(base)))["placed_nowhere_here"]["submodels"] == {"axle.ldr": 2}
    r = json.loads(m.remove_submodel("axle"))
    assert r["removed"] == "axle.ldr" and r["parts_in_it"] == 2
    b = json.loads(m.bom())
    assert b["total"] == 1 and "in_submodels_placed_nowhere" not in b
    assert json.loads(m.undo())["undone"] and json.loads(m.bom())["total"] == 3
    assert "no submodel" in json.loads(m.remove_submodel("nosuch"))["error"]


def test_parts_listed_by_id_with_where_they_are(tmp_path, monkeypatch):
    """list_parts(box=..., joins=True) rows had the box but not `at`, and list_parts(part=<an id>) found nothing
    (`part` is a part number): scripts fell over on the first and looped inspect_part for the second."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("t")
    a = json.loads(m.place_on_grid("3001", "Red", cell=[0, 0], level=0))["id"]
    b = json.loads(m.place_on_grid("3003", "Blue", cell=[0, 0], level=3))["id"]
    rows = json.loads(m.list_parts(box=[[0, -60, 0], [80, 0, 40]], joins=True))["parts"]
    assert {r["id"] for r in rows} == {a, b} and all(len(r["at"]) == 3 and "low" in r and "joined" in r for r in rows)
    r = json.loads(m.list_parts(part=b))
    assert r["n"] == 1 and r["taken_as_ids"] == [b] and r["parts"][0]["part"] == "3003"
    assert json.loads(m.list_parts(part=[a, "3003"]))["n"] == 2
    assert json.loads(m.list_parts(part="3003"))["n"] == 1 and "taken_as_ids" not in json.loads(m.list_parts(part="3003"))
    assert "no part with the id" in json.loads(m.list_parts(part="p99"))["error"]
    # an id of a submodel's, asked of the main model: where it is, and what it is called where it is placed (a
    # frame's builder asked for an id wall(model="F1.ldr") had given, without model=; round 33)
    m.new_submodel("F1.ldr")
    json.loads(m.place_on_grid("3001", "Red", cell=[0, 0], level=0, model="F1.ldr"))
    c = json.loads(m.place_on_grid("3001", "Red", cell=[0, 2], level=0, model="F1.ldr"))["id"]
    e = json.loads(m.list_parts(part=c))["error"]
    assert f"in t.ldr (`part`" in e and "\\'" not in e
    assert f"f1.ldr has a {c} (3001): list_parts(part='{c}', model='f1.ldr')" in e.lower() and "placed in" not in e
    f1 = json.loads(m.add_part("F1.ldr", "16", at=[0, -100, 0]))["id"]
    assert f"placed in t.ldr it is {f1}.{c}" in json.loads(m.list_parts(part=c))["error"]
    assert json.loads(m.list_parts(part=f"{f1}.{c}"))["n"] == 1
    # what only reaches into the box is said to (two seats beside a box were removed as "the parts in it"),
    # and whole=True lists the parts that lie in it altogether
    ra = next(r for r in rows if r["id"] == a)
    assert not any("reaches_out" in r for r in rows)
    cut = [[ra["low"][0], -100, ra["low"][2]], [(ra["low"][0] + ra["high"][0]) / 2, 10, ra["high"][2]]]
    half = json.loads(m.list_parts(box=cut))
    assert half["wholly_in_the_box"] == 1 and half["n"] == 2
    assert next(r for r in half["parts"] if r["id"] == a)["reaches_out"] and "reaches_out" not in next(r for r in half["parts"] if r["id"] == b)
    assert [r["id"] for r in json.loads(m.list_parts(box=cut, whole=True))["parts"]] == [b]
    full = json.loads(m.list_parts(box=[[-10, -100, -10], [90, 10, 90]], whole=True))
    assert {r["id"] for r in full["parts"]} == {a, b} and "wholly_in_the_box" not in full
    # a box drawn to a course's top face takes the course - out of it by their studs alone (a seaside bookshop's
    # designer got 2 of the 8 bricks of a course, round 34); a brick standing higher is not taken
    m.new_model("course")
    course = [json.loads(m.place_on_grid(p_, "Tan", cell=[i, 2], to=[i + w - 1, 2], level=0))["id"]
              for p_, i, w in (("3010", 0, 4), ("3010", 4, 4), ("3004", 8, 2), ("98283", 10, 2), ("3005", 12, 1))]
    tall = json.loads(m.place_on_grid("3005", "Red", cell=[13, 2], level=1))["id"]
    got = json.loads(m.list_parts(box=[[0, -24, 40], [280, 0, 60]], whole=True))
    assert sorted(r["id"] for r in got["parts"]) == sorted(course) and got["reach_out_of_it"]["n"] == 1
    assert json.loads(m.list_parts(box=[[0, -24, 40], [280, 0, 60]]))["wholly_in_the_box"] == len(course)
    assert json.loads(m.list_parts(box=[[0, -20, 40], [280, 0, 60]], whole=True))["parts"] == []
    assert tall not in {r["id"] for r in got["parts"]}


def test_an_uneven_part_placed_by_the_cells_the_whole_of_it_covers(tmp_path, monkeypatch):
    """A 4 x 1 curved slope holds on by two cells and reaches over two more; a 1 x 2 plate with a lug under one
    end by one. place_on_grid's `cell` is the corner of the BASE: turned round, the part reached back past the
    cell asked for and landed "a stud off" - five rebuilds in one design. cell= with to= now takes the cells
    the whole part covers when its base is smaller, and the plain call says in words when the part reaches
    back."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("t")
    m.place_on_grid("3036", "Black", cell=[0, 0], level=0)
    r = json.loads(m.place_on_grid("61678", "Red", cell=[1, 2], to=[1, 5], level=1, dry_run=True))
    assert r["covers"] == [[1, 2], [1, 5]] and r["occupies"] == [[1, 2], [1, 3]] and r["turn"] == 0
    assert "whole part covers" in r["taken_as"] and r["other_ways"]["ways"][0]["turn"] == 180
    r = json.loads(m.place_on_grid("61678", "Red", cell=[1, 2], to=[1, 5], level=1, turn=180))
    assert r["covers"] == [[1, 2], [1, 5]] and r["occupies"] == [[1, 4], [1, 5]] and r["verdict"]["ok"]
    assert json.loads(m.inspect_part(r["id"]))["box"]["cells"] == {"i": [1, 1], "k": [2, 5]}
    r = json.loads(m.place_on_grid("61678", "Red", cell=[3, 2], to=[3, 5], level=1, face="-z", dry_run=True))
    assert r["turn"] == 180 and r["faces"]["tall_side"] == "-z"
    r = json.loads(m.place_on_grid("18677", "Black", cell=[5, 3], to=[5, 4], level=1, dry_run=True))
    assert r["covers"] == [[5, 3], [5, 4]] and "taken_as" in r
    # the base's own cells still come first, and a rectangle neither fits is refused with both said
    r = json.loads(m.place_on_grid("61678", "Red", cell=[3, 0], to=[3, 1], level=1, dry_run=True))
    assert r["occupies"] == [[3, 0], [3, 1]] and "taken_as" not in r
    e = json.loads(m.place_on_grid("61678", "Red", cell=[3, 0], to=[3, 2], level=1, dry_run=True))["error"]
    assert "its base takes" in e and "the whole part covers" in e
    # the plain call: a part that reaches back past its cell says so
    r = json.loads(m.place_on_grid("61678", "Red", cell=[3, 4], level=1, turn=180, dry_run=True))
    assert r["covers"] == [[3, 2], [3, 5]] and "reaches back past the cell" in r["base_is"]
    assert "base_is" not in json.loads(m.place_on_grid("61678", "Red", cell=[3, 4], level=1, turn=0, dry_run=True))


def test_a_colour_that_finds_nothing_names_the_colours_there_are(tmp_path, monkeypatch):
    """parts_search("windscreen", color=...) in a colour no set has a part in returned nothing, and nothing
    else. The reply now lists what the words find with the colours each was made in; and a row that matches only
    some of the words says which it lacks. (This was found with Trans_Black, which is in fact made - LEGO's
    trans-black of 2023 on, Rebrickable's 1095 - but Rebrickable's colour ids were read as LDraw codes then, and
    1095 is none: the windscreens seemed to come in Trans_Brown only.)"""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("t")
    r = json.loads(m.parts_search("windscreen", color="Trans_Black"))
    assert r["n"] > 0 and any(x["part"] == "3823" for x in r["parts"])
    r = json.loads(m.parts_search("windscreen", color="Trans_Tan"))
    assert r["n"] == 0 and "no set has any part in Trans_Tan" in r["note"]
    other = r["in_other_colours"]
    assert other and all("windscreen" in x["title"].lower() and x["made_in"] for x in other)
    assert all("Trans_Tan" not in x["made_in"] for x in other)
    rows = json.loads(m.parts_search("slope 2 x 2 zzzqqq", limit=3))["parts"]
    assert rows and all(x["words_not_matched"] == ["zzzqqq"] for x in rows)
    assert all("words_not_matched" not in x for x in json.loads(m.parts_search("brick 2 x 4", limit=2))["parts"])


def test_plan_steps_puts_the_parts_of_one_step_in_the_order_found(tmp_path, monkeypatch):
    """Three bricks in one step, the middle one listed last: it cannot be pushed in between the other two.
    plan_steps() found the order and changed nothing ("changed: 0" - no step number moves), and
    assembly_check(), which reads a model of one step in the file's order, went on saying "not in the order
    as given". The file's order now follows the order found."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("t")
    a = json.loads(m.place_on_grid("3001", "Red", cell=[0, 0], level=0))["id"]
    c = json.loads(m.place_on_grid("3001", "Blue", cell=[0, 0], level=6))["id"]
    b = json.loads(m.place_on_grid("3001", "White", cell=[0, 0], level=3))["id"]
    assert json.loads(m.assembly_check())["in_that_order"] is False
    r = json.loads(m.plan_steps(max_parts=6, dry_run=True))
    assert r["changed"] == 0 and r["file_order"]["parts"] == 2 and "would stand" in r["file_order"]["what"]
    assert [p["id"] for p in json.loads(m.list_parts())["parts"]] == [a, c, b]
    r = json.loads(m.plan_steps(max_parts=6))
    assert r["changed"] == 0 and r["order"] == [a, b, c] and "now stand" in r["file_order"]["what"]
    assert [p["id"] for p in json.loads(m.list_parts())["parts"]] == [a, b, c]
    assert json.loads(m.assembly_check())["in_that_order"] is True
    assert "file_order" not in json.loads(m.plan_steps(max_parts=6))
    assert json.loads(m.undo())["undone"] and [p["id"] for p in json.loads(m.list_parts())["parts"]] == [a, c, b]


def test_the_planetary_hub_bearing_has_its_two_balls(tmp_path, monkeypatch):
    """46490 has no connector data of its own in the shadow library: its two balls - the kingpin two suspension
    arms' cups take - were missing, the bearing hung on its steering link's pin alone, and a truck's steering
    stopped at 0 degrees. The overlay adds them."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("t")
    balls = [c for c in json.loads(m.part_info("46490c01"))["connectors"] if " ball at " in c]
    assert len(balls) == 2 and any("[0.0, -40.0, 0.0]" in c for c in balls) and any("[0.0, 40.0, 0.0]" in c for c in balls)


def test_a_wheel_hub_turns_in_the_steering_bearing(tmp_path, monkeypatch):
    """23801, the bearing a steered wheel's hub 92909 turns in, has no connector data in the shadow library: its
    bore was missing, the hubs of ten official sets were joined to nothing and stood where they were drawn - in
    the way of whatever moved past them. The overlay adds the bore (the same one its mirror images 11949 and
    11950 have)."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("t")
    assert any("pin hole at [0.0, 0.0, -14.0]" in c for c in json.loads(m.part_info("23801"))["connectors"])
    bearing = json.loads(m.add_part("23801", "Black", at=[0, 0, 0]))["id"]
    hub = json.loads(m.add_part("92909", "Light_Bluish_Grey", at=[0, 0, -30]))       # as official sets have it
    assert hub["verdict"]["joined"] == {bearing: {"pin": 1}} and not hub["verdict"]["collisions"]
    mech = json.loads(m.mechanism(ground=bearing))
    assert mech["degrees_of_freedom"] == 1
    free = mech["turns_freely"][0]
    assert free["part"] == hub["id"] and free["about"] == bearing and abs(free["axis"][2]) == 1.0


def test_a_hose_taken_away_leaves_nothing_in_the_parts_list(tmp_path, monkeypatch):
    """flex() lays a hose as a generated submodel placed once. With its placing removed the submodel stayed in
    the file and the parts list went on counting its segments - a wire laid three times over a tram stop made
    118 parts that were nowhere in the model. It goes with its placing, and undo() brings both back."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("t")
    m.place_on_grid("3020", "Tan", cell=[0, 0], level=0)
    n0 = json.loads(m.bom())["total"]
    h = json.loads(m.flex("ribbed_hose", [[0, -40, 0], [1, 0, 0]], [[120, -40, 0], [-1, 0, 0]]))
    s = m._sess()
    assert h["submodel"] in s.models and json.loads(m.bom())["total"] > n0
    m.remove_part(h["id"])
    assert h["submodel"] not in s.models and s.unplaced() == {}
    assert json.loads(m.bom())["total"] == n0
    m.undo()
    assert h["submodel"] in m._sess().models


def test_a_car_on_a_base_does_not_scrape(tmp_path, monkeypatch):
    """review() measures how high a model on wheels rides: the lowest thing that is no wheel, above what the
    wheels stand on. A tram on its rails in a street scene "rode -19 LDU off the ground: it will scrape" -
    its baseplates. Wheels that stand on parts of the model have no ground clearance to speak of."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "steer_car.mpd"))
    r = json.loads(m.review())
    assert r["facts"]["ground_clearance_ldu"] == 6.0
    tk_ = json.loads(m.list_parts(single=True, limit=1))["they_take_up"]
    lo, hi = tk_["low"], tk_["high"]
    m.add_part("91405", "Dark_Bluish_Gray", [(lo[0] + hi[0]) / 2, hi[1], (lo[2] + hi[2]) / 2])
    r = json.loads(m.review())
    assert "ground_clearance_ldu" not in r["facts"] and r["facts"]["wheels_stand_on"].startswith("parts of the model")
    assert not any("rides" in x["what"] for x in r["look_at"])


def test_a_street_of_buildings_is_set_against_the_family_building_by_building(tmp_path, monkeypatch):
    """A city centre's merger read one verdict for its whole street of four modular buildings - which means
    nothing for a street - and ran describe_model(model=) four times (round 33): each building placed is set
    against the family alone too (`each_placed`)."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    rows = ["0 FILE street.ldr", "0 street", "0 Name: street.ldr", "0 Author: brickcad",
            "1 16 0 0 0 1 0 0 0 1 0 0 0 1 house1.ldr", "1 16 800 0 0 1 0 0 0 1 0 0 0 1 house2.ldr", "0 NOFILE"]
    for name, col in (("house1.ldr", 15), ("house2.ldr", 4)):
        rows += [f"0 FILE {name}", f"0 {name}", f"0 Name: {name}", "0 Author: brickcad"]
        for level in range(20):
            for i in range(8):
                rows.append(f"1 {col} {i * 80 + (40 if level % 2 else 0)} {-24 * level} 0 1 0 0 0 1 0 0 0 1 3001.dat")
        rows.append("0 NOFILE")
    p_ = tmp_path / "street.mpd"
    p_.write_text("\n".join(rows + [""]))
    m.open_model(str(p_))
    st = json.loads(m.describe_model(like="modular"))["style"]
    each = st["each_placed"]["rows"]
    assert [(r["model"], r["parts"], r["of"]) for r in each] == [("house1.ldr", 160, 14), ("house2.ldr", 160, 14)]
    assert all(r["within"] <= 3 and r["outside"]["kind_brick"] == "above all of them" for r in each)


def test_a_wall_of_plain_bricks_is_set_against_the_official_buildings(tmp_path, monkeypatch):
    """The first modular building an agent made passed every check of its brief and was not what a designer
    makes: plain walls of plain bricks, 4 of 14 measures within what the 14 official modular buildings do - and
    nothing in the tool had told it so (the measures were the scorer's alone). describe_model(like=) and
    review(like=) set a display model against the official sets of its family."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    rows = ["0 FILE wall.ldr", "0 wall", "0 Name: wall.ldr", "0 Author: brickcad"]
    for level in range(20):                                     # 8 bricks 2 x 4 a course, 20 courses, bonded
        for i in range(8):
            rows.append(f"1 15 {i * 80 + (40 if level % 2 else 0)} {-24 * level} 0 1 0 0 0 1 0 0 0 1 3001.dat")
    p = tmp_path / "wall.ldr"
    p.write_text("\n".join(rows + ["0 NOFILE", ""]))
    m.open_model(str(p))
    st = json.loads(m.describe_model(like="modular"))["style"]
    out = {r["measure"]: r for r in st["outside_what_any_of_them_does"]}
    assert st["of"] == 14 and st["within"] <= 3 and st["parts"] == 160
    assert out["kind_brick"]["where"] == "above all of them" and "plain bricks" in out["kind_brick"]["what_sets_do"]
    assert out["kind_tile"]["where"] == "below all of them" and out["kind_tile"]["here"] == 0
    assert out["shapes_per_100"]["here"] < 1 and "98283" in out["shapes_per_100"]["what_sets_do"]
    # every measure in one table, and the commonest colour by name (round 33: a builder took White for Tan)
    assert len(st["every_measure"]) == 14 and st["every_measure"]["top_colour_share"]["colour"] == "White"
    assert out["top_colour_share"]["colour"] == "White"
    r = json.loads(m.review(like="modular"))
    assert r["style"]["within"] == st["within"]
    row = next(x for x in r["look_at"] if "measures" in x)
    assert "kind_brick" in row["measures"] and "14 official modular buildings" in row["what"]
    assert "style" not in json.loads(m.review())                # (not asked: nothing said)
    # (a family that is none; "city" is one since round 37)
    assert "no family" in json.loads(m.describe_model(like="castle"))["style"]["error"]
    assert "no family" in json.loads(m.review(like="castle"))["error"]
    m.new_model("small")
    m.place_on_grid("3001", "Red", cell=[0, 0], level=0)
    assert "too_small" in json.loads(m.describe_model(like="ideas"))["style"]


def test_a_part_moved_to_what_ties_it_in_can_still_be_put_in(tmp_path, monkeypatch):
    """plan_steps() moves a part that hangs in the air to the step that ties it in - if every step can still be
    built so. That was tried on a copy of the assembly with the new steps set on it, and the first group the
    order search made there read the steps from the model again: the rest of the search passed a move it had
    not looked at. On a super car chassis a liftarm went from step 4 to step 12, past the four parts that shut
    its way, and assembly_check() then said it could not be put in where it stood. The steps tried hold now;
    and half the chassis, built over twenty steps before the beam that joins it to the other half, is no
    longer a thing to move into one step: it is a module built on the side, and said."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.open_model(str(FIX / "supercar_chassis.mpd"))
    p = json.loads(m.plan_steps(max_parts=8, keep_steps=False))
    moved = {x for r in p["moved_later"] for x in r["parts"]}
    assert "p19" not in moved and {"p38", "p6"} <= moved
    side = p["built_on_the_side"]
    assert len(side) == 1 and side[0]["n"] > 24 and side[0]["steps"][1] - side[0]["steps"][0] >= 2
    assert side[0]["joined_at_step"] > side[0]["steps"][1] and "make_submodel" in side[0]["what"]
    steps = {r["id"]: r["step"] for r in json.loads(m.list_parts(limit=1000))["parts"]}
    assert max(sum(1 for v in steps.values() if v == st) for st in set(steps.values())) < 24     # no page of eighty parts
    ac = json.loads(m.assembly_check())
    assert ac["in_that_order"] is True and "out_of_order" not in ac
    # the plan again, on the steps it wrote: nothing to move, and it says the same of the module
    again = json.loads(m.plan_steps(max_parts=8, keep_steps=True))
    assert "moved_later" not in again and len(again["built_on_the_side"]) == 1
    assert json.loads(m.assembly_check())["in_that_order"] is True
    # every part of the module by its id, as make_submodel(ids=) takes them: the reply gave the first eight and
    # said "make_submodel(ids=[...all of them])" - a mobile crane's boom of 42 units could not be made a
    # sub-assembly (round 33)
    side2 = again["built_on_the_side"][0]
    assert side2["ids"] == side[0]["ids"] and len(side2["ids"]) >= side2["n"] > 24
    assert set(side2["parts"]) <= set(side2["ids"]) and "make_submodel(ids=<its ids>" in side2["what"]
    sub = json.loads(m.make_submodel(ids=side2["ids"], name="half.ldr"))
    assert sub["parts"] == len(side2["ids"])


def test_the_steps_tried_hold_through_a_regrouping(lib, analyzer):
    """The root of it, small: steps set on an assembly to try them were the model's own again as soon as two
    units were pressed into one."""
    from brickcad import assembly
    from brickcad.session import Session
    s = Session.new("t", lib=lib, analyzer=analyzer)
    a = s.add("3001", 4, at=[0, 0, 0])
    b = s.add("3001", 1, at=[0, -24, 0])
    c = s.add("3001", 15, at=[0, -48, 0])
    A = assembly.Assembly(s, None)
    G = A.only(A.units0)
    assert set(G.step.values()) == {1}
    G.steps_tried = {a: 1, b: 5, c: 9}
    G.step = dict(G.steps_tried)
    G.merge([[a, b]])                                   # (as the order search does with two it cannot part)
    assert G.step[c] == 9 and G.step[G._find(a)] == 1 and b not in G.step
    assert set(A.only(A.units0).step.values()) == {1}   # the assembly it was copied from is as it was


def test_small_things_the_body_of_a_car_was_built_without(tmp_path, monkeypatch):
    """Four replies that cost the designer of a car's body a part of the design each:
    - bom(compare_to=<the model it was made from>) counted a bent flexible axle as the thirty segments it is
      drawn with (bom() itself said one 32580): the windscreen posts were left out to keep the count;
    - seats() of a panel onto a beam found nothing - holes against holes - and said holes=True would: sixteen
      panels were posed by hand. It lines the holes up now, and says that it did;
    - beam_between() of two holes 40 LDU apart along their own axis said why under `note` and nothing under
      `error`;
    - settle(apply=True) turned a chassis 0.13 degrees to where it rests, and the body was built on a grid
      that far off: the reply says what that costs."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("t")
    a = json.loads(m.add_part("32524", "Red", at=[0, 0, 0]))["id"]
    b = json.loads(m.add_part("32524", "Red", at=[0, -60, 100]))["id"]
    base = tmp_path / "base.ldr"
    m.save_model(str(base))
    ca = [r["name"] for r in json.loads(m.connectors(a, detail=True))["connectors"] if "hole" in r["what"]]
    assert "id" in json.loads(m.flex("flex_axle_7", f"{a}:{ca[0]}", f"{b}:{ca[0]}", "Red"))
    assert "id" in json.loads(m.flex("rigid_hose_6", f"{a}:{ca[1]}", f"{b}:{ca[1]}", "Red"))
    assert sorted((r["part"], r["count"]) for r in json.loads(m.bom())["parts"]) == [("32524", 2), ("32580", 1), ("76279", 1)]
    c = json.loads(m.bom(compare_to=str(base)))
    assert (c["parts"], c["parts_there"], c["n_added"], c["n_taken_out"]) == (4, 2, 2, 0)
    assert sorted((r["part"], r["count"]) for r in c["added"]) == [("32580", 1), ("76279", 1)]
    # a panel onto a beam
    m.new_model("u")
    beam = json.loads(m.add_part("32525", "Black", at=[0, 0, 0]))["id"]
    st = json.loads(m.seats("62531", "Red", onto=[beam], limit=4))
    assert st["n"] == 4 and "line its holes up with theirs" in st["holes_with_holes"] and "why" not in st
    on = json.loads(m.attach("62531", "Red", onto=[beam]))
    assert "holes_with_holes" in on and "a pin or axle through both joins it" in on["verdict"]["not_joined_yet"]
    pin = json.loads(m.seats("2780", "Black", onto=[beam], limit=3))
    assert pin["n"] == 3 and "holes_with_holes" not in pin                # what does go in is as it was
    nothing = json.loads(m.seats("3001", "Red", to=[f"{beam}:c0"], limit=3))
    assert nothing["n"] == 0 and "holes_with_holes" not in nothing and nothing["why"]
    # a beam between two holes that are not in one plane
    other = json.loads(m.add_part("32525", "Black", at=[40, -108, 0]))["id"]
    h = lambda i: [r["name"] for r in json.loads(m.connectors(i, detail=True))["connectors"] if "hole" in r["what"]][0]
    r = json.loads(m.beam_between(f"{beam}:{h(beam)}", f"{other}:{h(other)}"))
    assert "id" not in r and r["out_of_plane_ldu"] == -108.0
    assert r["error"].startswith("no beam laid: the two holes are 108.0 LDU apart along their own axis")
    r = json.loads(m.beam_between(f"{beam}:c0", f"{beam}:c0", place=False))
    assert "error" not in r                                               # only measuring: nothing was to be laid
    # a long plate on one 1 x 1 under its end tips a long way: no word of the grid; a car that rocks a hair has it
    m.open_model(str(FIX / "supercar_chassis.mpd"))
    s = m._sess()
    import math
    import numpy as np
    R = np.eye(4)
    R[1, 1] = R[2, 2] = math.cos(math.radians(0.25))
    R[1, 2], R[2, 1] = -math.sin(math.radians(0.25)), math.sin(math.radians(0.25))
    for ref in s.models[s.main].refs:
        ref.m = R @ ref.m
    s._doc_cache = None
    s._mech_cache = s._mech_cache_road = None
    assert "Leave it as drawn" in json.loads(m.physics())["stability"]["set_down"]["what"]
    done = json.loads(m.settle(apply=True))
    assert 0 < done["turned_deg"] < 1 and "off the grid it was drawn on" in done["off_its_grid"]


def test_a_model_saved_a_hair_off_its_grid_is_put_back_on_it(tmp_path, monkeypatch):
    """A chassis turned to where it rests (settle(apply=True): 0.134 degrees nose down) and saved so. Its
    connectors still meet; nothing placed by coordinates lines up with it - the designer of its body wrote a
    conversion into every placement. open_model() says so, square_up() takes the turn out of the whole model
    and the fraction of a unit that came with it."""
    import numpy as np
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    o = json.loads(m.open_model(str(FIX / "supercar_chassis.mpd")))
    assert o["off_its_grid"].startswith("318 of its 378 parts stand 0.134 degrees off the grid") and "square_up()" in o["off_its_grid"]
    s = m._sess()
    whole = lambda: int((np.abs(np.array([r.m[:3, 3] for r in s.models[s.main].refs]) -
                                np.round(np.array([r.m[:3, 3] for r in s.models[s.main].refs]))).max(axis=1) < 1e-3).sum())
    assert whole() < 40                                                # hardly a part at a whole number of LDU
    dry = json.loads(m.square_up(dry_run=True))
    assert dry["turned_deg"] == 0.134 and dry["about"] == [1.0, 0.0, 0.0] and "rev" not in dry and whole() < 40
    r = json.loads(m.square_up())
    assert r["turned_deg"] == 0.134 and r["parts_that_shared_the_turn"] == 318 and r["on_its_grid"] is True
    assert r["moved_ldu"][0] == 0.0 and abs(r["moved_ldu"][1]) > 0.05
    assert whole() > 320                                               # (the rest stand at angles of their own)
    c = json.loads(m.check())
    assert c["pieces"] == 1 and c["collisions"] == []
    st = json.loads(m.physics())["stability"]
    assert st["stands"] and st["set_down"]["rocks_deg"] < 0.3          # as it was drawn: it rocks a hair onto its wheels
    assert json.loads(m.travel(part="p55"))["range"] == [-65.0, 65.0]  # the steering as before
    assert "nothing was changed" in json.loads(m.square_up())["what"]
    out = tmp_path / "square.mpd"
    m.save_model(str(out))
    assert "off_its_grid" not in json.loads(m.open_model(str(out)))
    # parts at angles of their own on a model that stands on its grid: nothing to square up
    m.new_model("t")
    for k, rot in enumerate(([1, 0, 0, 0, 1, 0, 0, 0, 1], [0.8, 0, 0.6, 0, 1, 0, -0.6, 0, 0.8], [1, 0, 0, 0, 1, 0, 0, 0, 1],
                             [0, 0, 1, 0, 1, 0, -1, 0, 0])):
        m.add_part("3001", "Red", at=[0, -24 * k, 0], rot=rot)
    assert json.loads(m.square_up())["turned_deg"] == 0.0


def test_a_colour_a_part_never_came_in_is_said_when_it_is_placed(tmp_path, monkeypatch):
    """review() alone said that a part was never made in the colour it had - at the end, when a body stood
    built of it. The placing call's verdict says it, with the colours the part does come in. (Skipped where
    no table of part colours is on the machine.)"""
    import pytest
    from brickcad import mcp_server as m
    from brickcad.catalog import Catalog
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("t")
    made = Catalog(m._sess().lib).colours_of("32278")
    if not made or 36 in made or 0 not in made:
        pytest.skip("no table of part colours here (or a beam 15 in trans-red in it)")
    v = json.loads(m.add_part("32278", "Trans_Red", at=[0, 0, 0]))["verdict"]
    (row,) = v["never_made_in"]["parts"]
    assert (row["part"], row["colour"]) == ("32278", "Trans_Red") and "Black" in row["comes_in"]
    assert "recolour(" in v["never_made_in"]["what"]
    assert "never_made_in" not in json.loads(m.add_part("32278", "Black", at=[0, 0, 40]))["verdict"]


def test_a_pin_asked_into_two_holes_far_apart_on_one_line_is_told_so(tmp_path, monkeypatch):
    """attach('2780', to=[a hole, "the same hole" of a mudguard - the one at its far end, 240 LDU off],
    to_all=True) answered "candidate poses made no joint (connectors too short, blocked or occupied)". The
    two holes lay on one line, so nothing was said of where they are; now: how far apart along it, and how
    long the part's shaft is."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("t")
    s = m._sess()
    hole = lambda pid, z: next(r["i"] for r in s.connectors(pid) if r["what"] == "pin hole" and abs(r["at"][2] - z) < 1)
    a = json.loads(m.add_part("32278", "Black", at=[0, 0, 0]))["id"]
    b = json.loads(m.add_part("32524", "Red", at=[0, 240, -80]))["id"]         # its end hole 12 studs along a's
    r = json.loads(m.attach("2780", "Black", to=[f"{a}:c{hole(a, -140)}", f"{b}:c{hole(b, -140)}"], to_all=True))
    assert "on one line, but 240 LDU apart along it" in r["why"] and "shaft is 40 LDU long" in r["why"]
    c = json.loads(m.add_part("32524", "Blue", at=[0, 20, -80]))["id"]          # one that lies against it
    r = json.loads(m.attach("2780", "Black", to=[f"{a}:c{hole(a, -140)}", f"{c}:c{hole(c, -140)}"], to_all=True))
    assert r["verdict"]["ok"] and set(r["verdict"]["joined"]) == {a, c}


def test_a_pinion_seats_on_either_side_of_a_differentials_ring(tmp_path, monkeypatch):
    """A second 12-tooth pinion on the ring of a differential, across from the first (an engine's crank geared
    to the axle): gear_places() gave the place, `room: true` - and named, for both sides, the first of the two
    shafts on that line, so the gear went to the wrong shaft's nearest free place, 67 LDU off. On its own
    shaft it was put 1 LDU from the place, and where it was set there by hand, check() had a clash 0.9 LDU
    deep. The differential's axis was taken to be the pin its inner bevels sit on (its cylinder connector
    nearest the middle), so the band its ring's teeth are looked for in lay about that pin: on one side of the
    ring every contact of the two gears' teeth was in the band, on the other one of them was 0.8 LDU out."""
    import numpy as np
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("diff")
    s = m._sess()
    d = json.loads(m.add_part("62821", at=[0, 0, 0]))["id"]
    left = json.loads(m.add_part("3706", at=[-93, 0, 10]))["id"]            # two axles on one line, an end of each
    right = json.loads(m.add_part("3706", at=[93, 0, 10]))["id"]            # 33 LDU from the differential's axle
    insts, owners = s._instances_of(s.main)
    pk = s.an.kind_of(insts[owners.index(d)], s.doc().scope)
    assert abs(float(np.asarray(pk.axis) @ [0, 0, 1])) > 0.99              # (it was y: the pin of the inner bevels)
    places = json.loads(m.gear_places("6589", meshing_with=d))["places"]
    assert sorted(p["gear_centre"][0] for p in places) == [-37.0, 37.0] and all(p.get("room") for p in places)
    for p in places:
        shaft = right if p["gear_centre"][0] > 0 else left
        assert f"onto=['{shaft}']" in p["how"] and "short of" not in p["how"]
        r = json.loads(m.attach("6589", onto=[shaft], slide_to=p["at"], align=[[0.0, 0.0, 1.0], p["teeth_face"]]))
        assert r["at"] == p["at"] and "note" not in r and "warning" not in r
        assert r["verdict"]["ok"] and r["verdict"]["in_mesh_with"] == {d: "crossed 12:28"}
    c = json.loads(m.check())
    assert c["ok"] and not c["collisions"]
    # one of the two stands tooth on tooth as drawn (the pinion's teeth are a quarter tooth off its cross):
    # that is for mesh_teeth() to turn, and no clash
    t = json.loads(m.mesh_teeth(dry_run=True))
    assert t["pairs"] == 2 and t["were_meshed"] == 1 and len(t["turned"]) == 1
    # a line with a shaft that ends short of the place says so
    m.remove_part(right)
    for g_ in [k for k in (json.loads(m.list_parts())["parts"]) if k["part"].startswith("6589") and k["at"][0] > 0]:
        m.remove_part(g_["id"])
    far = next(p for p in json.loads(m.gear_places("6589", meshing_with=d))["places"] if p["gear_centre"][0] > 0)
    assert f"onto=['{left}']" in far["how"] and "ends 70 LDU short of the gear's middle here" in far["how"]
