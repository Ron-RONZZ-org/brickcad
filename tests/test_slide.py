"""What slides though no seam opens (slide.py, round 38): a shaft nothing stops in its round holes, its weight
against friction (0.4, plastic on plastic); a piece joined to nothing that rests on another - slid by a push or a
tilt, or rolled away on its wheels; and what stands on the table by itself, which is not a piece that would fall."""
import json
import math

import pytest

from brickcad import slide, sturdy
from brickcad.kinematics import joint_freedom
from brickcad.session import Session

I = "1 0 0 0 1 0 0 0 1"
X_TO_Z = "0 0 -1 0 1 0 1 0 0"
X_TO_Y = "0 -1 0 1 0 0 0 0 1"


def _open(tmp_path, lib, analyzer, rows, name="m.ldr"):
    p = tmp_path / name
    p.write_text("\n".join(rows) + "\n")
    return Session.open(p, lib=lib, analyzer=analyzer)


def _raised_plate():
    """A Technic plate with holes on two towers of four 1 x 2 bricks: under its middle hole, air down to the table."""
    rows = [f"1 4 {x} {-24 * k} 0 {X_TO_Z} 3004.dat" for x in (-30, 30) for k in range(4)]
    return rows + [f"1 7 0 -80 0 {I} 3709b.dat"]                              # p9


def test_tilt_out_and_what_the_weight_does():
    # level: its weight slides it out once the model is tilted atan(0.4); pointing down, as it stands; up, never
    assert slide.tilt_out([1.0, 0.0, 0.0]) == pytest.approx(math.degrees(math.atan(0.4)), abs=1e-6)
    assert slide.tilt_out([0.0, 1.0, 0.0]) == 0.0
    assert slide.tilt_out([0.0, -1.0, 0.0]) == pytest.approx(90.0 + slide.SLIDE_DEG, abs=1e-6)
    assert slide.shaft_says(0.0).startswith("its weight slides it out as it stands")
    assert slide.shaft_says(10.0).startswith("carried tilted 10 degrees")
    assert slide.shaft_says(21.8).startswith("it stays as it stands and carried tilted 15 degrees")
    assert slide.shaft_says(111.8).startswith("its weight keeps it in")
    # a shaft that comes out as it stands falls apart; a heavy one a bump slides is fragile; one tilt slides, holds
    assert slide.grade(0.0, None, 1.0) == 3 and slide.grade(3.0, None, 150.0) == 2 and slide.grade(10.0, None, 1.0) == 1
    assert slide.grade(21.8, 0.01, 2.0) == 0


def test_an_axle_down_through_a_hole_drops_out(tmp_path, lib, analyzer):
    # an axle 3 upright in the middle hole, 2 LDU of it below the plate: nothing under it
    s = _open(tmp_path, lib, analyzer, _raised_plate() + [f"1 0 0 -100 0 {X_TO_Y} 4519.dat"])
    r = sturdy.sturdiness(s)
    row, = r["slides"]["shafts"]
    assert row["parts"] == ["p10"] and row["slides_on"] == ["p9"] and row["way_out"] == "down"
    assert row["tilt_deg"] == 0.0 and row["verdict"] == "its weight slides it out as it stands"
    assert r["grade"] == "falls apart"
    apart, = [x for x in r["falls_apart"] if x["what"] == slide.SHAFT_WHAT]
    assert apart["held"] == ["p10"] and apart["on"] == ["p9"] and "bush" in apart["fix"]
    assert "slide out or off under their own weight" in r["summary"]


def test_a_bush_on_top_keeps_the_axle_in(tmp_path, lib, analyzer):
    rows = _raised_plate() + [f"1 0 0 -100 0 {X_TO_Y} 4519.dat", "1 0 0 -90 0 1 0 0 0 0 1 0 -1 0 3713.dat"]
    r = sturdy.sturdiness(_open(tmp_path, lib, analyzer, rows))
    row, = r["slides"]["shafts"]
    # down, the bush meets the plate at once; up, only the model turned over takes it out
    assert row["parts"] == ["p10", "p11"] and row["way_out"] == "up" and row["stopped_within_ldu"]["down"] == 2.0
    assert row["tilt_deg"] > 90.0 and row["verdict"].startswith("its weight keeps it in")
    assert r["grade"] == "sturdy" and not r["falls_apart"]


def test_a_level_axle_stays_in_till_the_model_is_tilted_22_degrees(tmp_path, lib, analyzer):
    rows = [f"1 7 0 0 0 {I} 3020.dat", f"1 4 0 -24 -10 {I} 3701.dat", f"1 0 0 -14 -10 {X_TO_Z} 3705.dat"]
    r = sturdy.sturdiness(_open(tmp_path, lib, analyzer, rows))
    row, = r["slides"]["shafts"]
    assert row["parts"] == ["p3"] and row["way_out"] in ("+z", "-z")
    assert row["stopped_within_ldu"] == {"+z": None, "-z": None}
    assert row["tilt_deg"] == pytest.approx(21.8, abs=0.05) and row["verdict"].startswith("it stays as it stands")
    assert r["grade"] == "sturdy" and not r["slides"].get("resting")
    assert "1 stay in" in r["slides"]["summary"]


def test_a_bicycle_on_a_plate_rolls_away_and_is_not_graded_when_parked_on_purpose(tmp_path, lib, analyzer):
    rows = [f"1 7 0 0 0 {I} 3958.dat", f"1 4 0 -56 0 {I} 4719c01.dat"]       # its wheels on the plate's studs
    r = sturdy.sturdiness(_open(tmp_path, lib, analyzer, rows))
    row, = r["slides"]["resting"]
    assert row["parts"] == ["p2"] and row["rests_on"] == ["p1"] and "on_wheels" in row
    # its wheels turn: the friction in their axles alone holds it - 0.4 x 4 LDU of axle / 22 LDU of wheel
    assert row["tilt_deg"] == pytest.approx(math.degrees(math.atan(0.4 * 4.0 / 22.0)), abs=0.05)
    assert "(along its wheels)" in row["verdict"] and "rolls it away" in row["verdict"]
    assert r["grade"] == "holds" and any(x["what"] == slide.ROLL_WHAT for x in r["first_to_tilt"])
    r = sturdy.sturdiness(_open(tmp_path, lib, analyzer, rows + ["0 !BRICKCAD LOOSE p2 a bicycle parked"], "m2.ldr"))
    row, = r["slides"]["resting"]
    assert row["loose_on_purpose"] and r["grade"] == "sturdy" and not r["first_to_tilt"]


def test_a_plate_on_the_table_by_itself_is_not_a_piece_that_would_fall(tmp_path, lib, analyzer):
    rows = [f"1 7 0 0 0 {I} 3958.dat", f"1 4 0 -24 0 {I} 3001.dat", f"1 1 200 0 0 {I} 3020.dat"]
    s = _open(tmp_path, lib, analyzer, rows)
    row, = s.mechanism()["lies_loose"]["pieces"]
    assert row["parts"] == ["p3"] and row["rests_on"] == ["the table"]
    assert row["verdict"].startswith("stands on the table by itself") and "fall" not in row["verdict"]
    assert not sturdy.sturdiness(s)["slides"].get("resting")         # (on the table: nothing to slide off)


def test_a_bar_in_an_axle_hole_is_a_tight_fit_not_a_shaft(tmp_path, lib, analyzer):
    # an antenna's bar through a cross block's axle hole: the joint's radius is the hole's, yet it grips the bar
    rows = [f"1 7 0 0 0 {I} 6536.dat", "1 0 -40 0 0 0 -1 0 1 0 0 0 0 1 3957b.dat"]
    s = _open(tmp_path, lib, analyzer, rows)
    insts, owners, rep = s._report(s.main, True)
    j, = [j for j in rep.joints if {owners[j.a], owners[j.b]} == {"p1", "p2"}]
    assert joint_freedom(j, insts, s.doc().scope, s.an.cdb) == "rev"
    assert "can_slide_out" not in s.mechanism()
    assert not sturdy.sturdiness(s)["slides"].get("shafts")


def test_review_says_what_slides_out(tmp_path):
    from brickcad import mcp_server as m
    p = tmp_path / "drop.ldr"
    p.write_text("\n".join(_raised_plate() + [f"1 0 0 -100 0 {X_TO_Y} 4519.dat"]) + "\n")
    m.open_model(str(p))
    r = json.loads(m.review())
    assert r["facts"]["sturdiness"]["slides"].startswith("1 shaft(s)")
    out, = [x for x in r["must_fix"] if "slide out of the model under their own weight" in x["what"]]
    assert out["places"][0]["held"] == ["p10"] and "bush" in out["how"][0]
    assert not [x for x in r["must_fix"] if "come apart under their own weight" in x["what"]]
    # (said once: mechanism()'s shaft that nothing stops is the same one)
    assert not [x for x in r.get("look_at", []) if x["what"].startswith("shafts nothing stops")]


def test_review_looks_at_what_a_small_tilt_rolls_away(tmp_path):
    from brickcad import mcp_server as m
    p = tmp_path / "bike.ldr"
    p.write_text(f"1 7 0 0 0 {I} 3958.dat\n1 4 0 -56 0 {I} 4719c01.dat\n")
    m.open_model(str(p))
    r = json.loads(m.review())
    assert "1 roll away" in r["facts"]["sturdiness"]["slides"]
    moved, = [x for x in r["look_at"] if x["what"].startswith("slides out or rolls away")]
    assert moved["places"][0]["held"] == ["p2"] and moved["places"][0]["what"] == slide.ROLL_WHAT
    assert "loose_on_purpose" in moved["how"][0]


def test_an_axle_upright_in_a_plate_on_the_table_stands_on_its_end(tmp_path, lib, analyzer):
    # a Technic plate on the table, an axle 3 upright in its middle hole down to the table: down, the table stops
    # it - only the model turned over takes it out, upward
    rows = [f"1 7 0 -8 0 {I} 3709b.dat", f"1 0 0 -30 0 {X_TO_Y} 4519.dat"]
    s = _open(tmp_path, lib, analyzer, rows)
    r = sturdy.sturdiness(s)
    row, = r["slides"]["shafts"]
    assert row["parts"] == ["p2"] and row["way_out"] == "up" and row["stopped_within_ldu"]["down"] <= 1.0
    assert row["verdict"].startswith("its weight keeps it in") and r["grade"] != "falls apart"
    for sh in (s.mechanism().get("can_slide_out") or {}).get("shafts", []):
        assert sh["free"] != "toward [0.0, 1.0, 0.0]" and "as it stands" not in sh["weight"]


def test_an_axle_that_slides_a_way_and_stops_stays_on_and_is_looked_at(tmp_path, lib, analyzer):
    # an axle 3 through two Technic bricks' holes (a bore 40 LDU long), a 1 x 1 brick 30 LDU past each end of it
    rows = [f"1 7 0 0 0 {I} 3811.dat", f"1 4 0 -24 -10 {I} 3701.dat", f"1 4 0 -24 10 {I} 3701.dat",
            f"1 0 0 -14 0 {X_TO_Z} 4519.dat", f"1 1 10 -24 70 {I} 3005.dat", f"1 1 10 -24 -70 {I} 3005.dat"]
    s = _open(tmp_path, lib, analyzer, rows)
    r = sturdy.sturdiness(s)
    row, = r["slides"]["shafts"]
    assert row["parts"] == ["p4"] and 25.0 < row["travel_ldu"] <= 40.0 and "stays on" in row["verdict"]
    assert r["grade"] == "sturdy" and "1 slide further and stop" in r["slides"]["summary"]
    from brickcad import mcp_server as m
    m.open_model(str(tmp_path / "m.ldr"))
    look = [x for x in json.loads(m.review())["look_at"] if x["what"].startswith("shafts that slide")]
    assert look and look[0]["shafts"][0]["parts"] == ["p4"]
