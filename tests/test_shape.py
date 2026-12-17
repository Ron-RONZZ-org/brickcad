"""The body designer's tools (brickcad.shape): a leaf swept about a line before its hinge exists, the lines a
hinge can go on, the strut that holds a leaf at an angle, panels by size and over an area, a part's holes as
maps, the connector that joins two holes."""
import json
from pathlib import Path

import pytest

from brickcad import mcp_server as m

FIX = Path(__file__).parent / "fixtures"
J = json.loads
UP = [0, 1, 0, -1, 0, 0, 0, 0, 1]          # a beam standing along z, its holes along x


def _leaf_on_two_beams():
    """Two beams 15 (p1 at the origin, p2 three studs under it and one to the side) and a leaf beam 9 (p3)
    beside the first: the leaf's hole c0 and the beam's c9 are on one line."""
    m.new_model("leaf")
    b1 = J(m.add_part("32278", "Black", at=[0, 0, 0], rot=UP))["id"]
    b2 = J(m.add_part("32278", "Black", at=[20, 60, 0], rot=UP))["id"]
    lf = J(m.add_part("40490", "Red", at=[20, 0, 80], rot=UP))["id"]
    assert (b1, b2, lf) == ("p1", "p2", "p3")
    return b1, b2, lf


def test_a_leaf_is_swept_before_its_hinge_exists():
    """A door hinged at a guess is built three times: travel() says how far it opens only once the hinge is
    in. sweep() turns the leaf about a line with no joint there, the rest standing still, and changes
    nothing."""
    b1, b2, lf = _leaf_on_two_beams()
    r = J(m.sweep(parts=[lf], about="p1:c9", toward="up"))
    assert r["leaf"] == {"parts": 1, "ids": ["p3"]} and r["line"]["through"] == "p1:c9"
    assert r["free"] == [-16.7, 180.0] and r["positive_is"] == "the leaf's middle going up"
    low, high = r["ends"]["low"], r["ends"]["high"]
    assert (low["at_deg"], low["leaf_part"], low["meets"], low["parts"]) == (-16.7, "p3", "p2", ["40490", "32278"])
    assert high["free"] is True
    assert r["turns_on"] == [] and "hinge_places()" in r["no_hinge_yet"]
    assert r["goes_through"]["box"] == [[10.0, -169.2, -169.2], [30.0, 57.1, 169.2]]
    # with the pin in: the same angles, and the joint it turns on
    pin = J(m.attach("2780", to=["p3:c0", "p1:c9"], to_all=True))
    assert pin["verdict"]["joined"] == {"p1": {"pin": 1}, "p3": {"pin": 1}}
    r = J(m.sweep(parts=[lf], about="p1:c9", toward="up", want=150))
    assert r["free"] == [-16.7, 180.0] and "no_hinge_yet" not in r
    assert r["turns_on"] == [{"leaf_part": "p3", "to": pin["id"], "joint": "pin"}]
    assert r["want"] == {"deg": 150, "reached": True, "in_the_way": []}
    # something over the leaf: where it is met, and that it is what stands between the leaf and 150 degrees
    ob = J(m.add_part("32524", "Blue", at=[20, -80, 100]))
    before = J(m.describe_model())["parts"]
    r = J(m.sweep(parts=[lf], about="p1:c9", toward="up", want=150))
    assert r["free"] == [-16.7, 22.7]
    assert (r["ends"]["high"]["at_deg"], r["ends"]["high"]["meets"]) == (22.7, ob["id"])
    assert r["want"]["reached"] is False
    assert r["want"]["in_the_way"] == [{"part": ob["id"], "is_a": "32524", "from_deg": 22.7, "leaf_part": "p3"}]
    assert r["want"]["says"].startswith("1 part stands in the leaf's way between 23 and 150 degrees")
    assert J(m.describe_model())["parts"] == before                # nothing was changed
    assert "no part 'p99'" in J(m.sweep(parts=["p99"], about="p1:c9"))["error"]
    assert 'about="p12:c3"' in J(m.sweep(parts=[lf]))["error"]     # no line given: how to give one


def test_a_slab_stands_for_a_door_not_built():
    """Before any of the door exists: a box in its place is turned instead."""
    _leaf_on_two_beams()
    m.add_part("32524", "Blue", at=[20, -80, 100])
    r = J(m.sweep(slab=[[10, -40, 10], [30, -20, 150]], axis="x", at=[20, 0, 0], toward="up", want=90))
    assert r["leaf"] == {"parts": 1, "ids": ["slab"]} and r["free"] == [-4.5, 12.2]
    assert r["ends"]["low"]["meets"] == "p3" and r["ends"]["low"]["parts"] == ["the slab", "40490"]
    assert r["ends"]["high"]["meets"] == "p4" and r["want"]["reached"] is False
    assert [x["part"] for x in r["want"]["in_the_way"]] == ["p4"]


def test_hinge_places_lists_the_lines_that_have_a_hole_of_both():
    """Where can the hinge go? Every line through a hole of the leaf and a hole of the rest, each with how
    far the leaf opens about it and what ends it."""
    b1, b2, lf = _leaf_on_two_beams()
    h = J(m.hinge_places(parts=[lf], toward="up"))
    assert h["n"] == 8 and h["leaf"]["parts"] == 1
    first = h["places"][0]
    assert (first["leaf_holes"], first["body_holes"], first["opens"]) == (["p3:c0"], ["p1:c9"], 180.0)
    assert first["from_the_leafs_middle"] == 80.0 and "a pin through a hole of each" in first["takes"]
    # the lines near the leaf's middle open less: the leaf's far end comes round into the second beam
    short = next(p for p in h["places"] if p["leaf_holes"] == ["p3:c5"])
    assert short["opens"] == 46.1 and short["ends_against"]["meets"] == "p2"
    assert [p["opens"] for p in h["places"]] == sorted((p["opens"] for p in h["places"]), reverse=True)


def test_a_strut_holds_a_leaf_at_an_angle():
    """A bonnet at a slope, a wing at an angle: the leaf on its hinge, and a second beam from a hole of the leaf
    to a hole of the body makes the triangle. Which beam, between which holes - and placed with its pins."""
    b1, b2, lf = _leaf_on_two_beams()
    J(m.attach("2780", to=["p3:c0", "p1:c9"], to_all=True))
    at0 = J(m.inspect_part(lf))["at"]
    r = J(m.strut_places(parts=[lf], about="p1:c9", want=30, toward="up"))
    assert r["n"] == 2 and r["want_deg"] == 30
    a, b = r["places"]
    assert (a["turn_deg"], a["strut"], a["strut_holes"], a["holes_apart"]) == (30.0, "40490", 9, 7)
    assert (a["leaf_hole"], a["body_hole"], a["clear"]) == ("p3:c5", "p2:c9", True)
    assert (b["leaf_hole"], b["body_hole"]) == ("p3:c2", "p2:c2")
    r = J(m.strut_places(parts=[lf], about="p1:c9", want=30, toward="up", place=0))
    assert r["placed"]["turned_deg"] == 30.0 and r["placed"]["strut"] == "p5" and r["placed"]["pins"] == ["p6", "p7"]
    assert (r["placed"]["leaf_hole"], r["placed"]["body_hole"]) == ("p3:c5", "p2:c9")
    c = J(m.check())
    assert (c["pieces"], c["n_collisions"]) == (1, 0)              # (the second beam is now held, by the strut)
    assert J(m.inspect_part(lf))["at"] != at0                      # the leaf stands at its 30 degrees
    u = J(m.undo())                                                # one step: strut, pins and the leaf's turn
    assert u["undone"] and u["removed"] == ["p5", "p6", "p7"] and u["moved_back"] == ["p3"]
    assert J(m.inspect_part(lf))["at"] == at0


def test_two_holes_are_joined_by_the_part_that_has_both():
    """Two holes at right angles, their lines meeting or passing each other: which connector takes both?"""
    m.new_model("join")
    b1 = J(m.add_part("32524", "Black", at=[0, 0, 0], rot=UP))["id"]
    b2 = J(m.add_part("32524", "Black", at=[40, -20, 0]))["id"]
    pin = lambda rid, near: next(c for c in J(m.connectors(rid, near=near))["connectors"] if c["what"] == "pin hole")["id"]
    r = J(m.join_holes(pin(b1, [0, 0, 0]), pin(b2, [40, -20, 0])))
    assert r["stand"]["angle_deg"] == 90.0 and r["stand"]["lines_apart_ldu"] == 0.0
    assert r["stand"]["says"] == "at right angles, their lines meeting"
    assert [p["part"] for p in r["parts"]] == ["32013", "32039", "42135", "32034", "32016", "6553"]
    r = J(m.join_holes(pin(b1, [0, 0, 0]), pin(b2, [40, -20, 20])))
    assert r["stand"]["lines_apart_ldu"] == 20.0
    assert [p["part"] for p in r["parts"]][:3] == ["41678", "39793", "69819"]
    r = J(m.join_holes(pin(b1, [0, 0, 40]), pin(b2, [40, -20, 0])))
    assert r["stand"]["lines_apart_ldu"] == 40.0 and [p["part"] for p in r["parts"]] == ["39793", "44137"]
    # placed: the connector is in, its pins are still to come
    r = J(m.join_holes(pin(b1, [0, 0, 0]), pin(b2, [40, -20, 0]), place=0))
    assert r["placed"] == {"id": "p3", "part": "32013"} and r["verdict"]["collisions"] == []
    assert r["verdict"]["not_joined_yet"]


def test_a_parts_holes_as_maps():
    """Where are a panel's holes, and which way does each run? In words, group by group, and as maps."""
    m.new_model("holes")
    h = J(m.hole_map("64782"))
    assert h["size_studs"] == [11.0, 1.0, 5.0] and "-y is its top" in h["frame"]
    assert [(g["n"], g["runs"]) for g in h["in_short"]] == [(7, "along z"), (4, "along y"), (3, "along x"), (2, "along x"), (2, "along x")]
    assert h["in_short"][1]["holes"] == ["c14", "c15", "c16", "c17"]
    assert h["in_short"][3]["opens"] == "in the +x face only" and h["in_short"][4]["opens"] == "in the -x face only"
    assert len(h["holes"]) == 18 and len(h["maps"]) == 3
    assert h["holes"][0] == {"hole": "c0", "what": "pin hole", "at": [-60.0, 0.0, 0.0], "runs": "along z",
                             "deep": 100.0, "opens": "at both ends: the -z and +z faces"}
    # of a part as it stands in the model: where each hole is there
    pid = J(m.add_part("64782", "Red", at=[0, 0, 0]))["id"]
    placed = J(m.hole_map(pid))
    assert placed["part"] == "64782" and "as_placed" in placed
    assert "no part 'p99'" in J(m.hole_map("p99"))["error"]


def test_panels_by_size_and_kind():
    m.new_model("panels")
    r = J(m.panels(long=11, wide=5))
    first = r["panels"][0]
    assert (first["part"], first["long"], first["wide"], first["kind"]) == ("64782", 11.0, 5.0, "flat")
    assert first["holes"] == {"through_the_skin": 4, "in_the_edges": 14} and first["skin"]["faces"] == "-y"
    assert all(10.5 <= p["long"] <= 11.5 and 4.5 <= p["wide"] <= 5.5 for p in r["panels"])
    curved = J(m.panels(kind="curved", limit=6))
    assert curved["n"] >= 6 and all(p["kind"] == "curved" for p in curved["panels"])


def test_an_area_is_covered_by_a_panel_on_the_holes_behind_it():
    """The flank of a chassis between four corners: which panel fills it, where it lies so that its holes
    meet holes of the frame, and how many pins are then ready."""
    m.open_model(str(FIX / "supercar_chassis.mpd"))
    r = J(m.cover(corners=[[190, -161, -120], [190, -161, 80], [190, -41, 80], [190, -41, -120]]))
    assert r["area"] == {"corners": 4, "long": 10.0, "wide": 6.0, "faces": "to +x", "slopes_deg": 90.0}
    p = r["panels"][0]
    assert (p["part"], p["covers"], p["pins_ready"]) == ("64782", 0.86, 2)
    # how many of the rows can be laid as they lie - two pins ready, in nothing - is said before the rows
    assert r["can_be_laid_as_they_lie"] == sum(1 for x in r["panels"] if x.get("pins_ready", 0) >= 2 and not x.get("runs_into")) >= 1
    assert not p.get("runs_into") and list(r).index("can_be_laid_as_they_lie") < list(r).index("read")
    assert p["meets"][0]["meets"].startswith("p370:c2 on one line, face to face")
    placed = J(m.add_part(p["part"], "Red", at=p["at"], rot=p["rot"]))
    assert placed["verdict"]["collisions"] == []
    hole = f"{placed['id']}:{p['meets'][0]['hole']}"
    pin = J(m.attach("2780", to=[hole, "p370:c2"], to_all=True))
    assert pin["verdict"]["joined"].get(placed["id"]) == {"pin": 1} and pin["verdict"]["collisions"] == []
    # ... or in one call: the panel laid with a pin through each pair of holes that are face to face - one step
    m.undo(), m.undo()
    assert p["pin_pairs"] == [["c15", "p372:c2"], ["c16", "p370:c2"]] and "pins_on_one_line" not in p
    laid = J(m.cover(corners=[[190, -161, -120], [190, -161, 80], [190, -41, 80], [190, -41, -120]], place=0, color="Red"))
    assert laid["panel"] == "64782" and len(laid["placed"]["pins"]) == 2 and "next" not in laid
    assert laid["verdict"]["joined"] == {"p370": {"pin": 1}, "p372": {"pin": 1}} and laid["verdict"]["ok"]
    assert J(m.undo())["removed"] == [laid["placed"]["id"]] + laid["placed"]["pins"]
    assert "place=7" in J(m.cover(corners=[[190, -161, -120], [190, -161, 80], [190, -41, 80], [190, -41, -120]], place=7))["error"]
    assert "corners" in J(m.cover(corners=[[0, 0, 0], [1, 0, 0]]))["error"]


def test_a_cars_body_is_set_against_the_official_ones():
    """A chassis with no body on it yet, against 12 official Technic cars: the wheel is the unit. What lies
    outside what any of them does, what is toward an end of their range, and the line of its top beside
    theirs - before any render."""
    m.open_model(str(FIX / "supercar_chassis.mpd"))
    st = J(m.describe_model(like="car"))["style"]
    assert (st["like"], st["parts"], st["within"], st["of"]) == ("car", 378, 8, 9)
    (out,) = st["outside_what_any_of_them_does"]
    assert (out["measure"], out["here"], out["theirs"], out["where"]) == ("plan_filled", 0.572, [0.592, 0.998], "below all of them")
    toward = {r["measure"]: r for r in st["toward_an_end_of_their_range"]}
    assert toward["panels"]["here"] == 0.0 and toward["panel_ways"]["where"] == "low"      # no panel on it yet
    top = st["top_line"]
    assert len(top["here"]) == 16 and all(len(v) == 16 for v in top["their_top_lines"].values())
    assert "42056 (911 GT3 RS)" in top["their_top_lines"] and "this car's wheel: 7 studs" in top["read"]
    # review(like="car") carries the same, and the measure outside is one more thing to look at
    rv = J(m.review(like="car"))
    assert rv["style"]["within"] == 8 and any("plan_filled" in json.dumps(x) for x in rv["look_at"])
    # not a car, or not yet one
    m.open_model(str(FIX / "tracked_excavator.mpd"))
    assert "no tyre in the model" in J(m.describe_model(like="car"))["style"]["no_wheels"]
    m.open_model(str(FIX / "steer_roadster.mpd"))
    assert "under 150 parts" in J(m.describe_model(like="car"))["style"]["too_small"]
    assert "'car' (12 official Technic cars" in J(m.describe_model(like="boat"))["style"]["error"]
