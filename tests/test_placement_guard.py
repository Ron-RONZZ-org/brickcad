"""Placement guard (option A): a part that would rest on another part's smooth top with no stud under it (a
tile, a frame's top, a fence top) is refused by place_on_grid and place_many (and add_part) instead of being
put down with a note; on the table or waiting for a pin is still allowed, allow_unjoined=True opts in for a part
meant to lie loose, and floating/off-stud parts keep their warning (check() reports them loose). Sturdiness
does not grade such a resting piece "sturdy"."""
import json

import pytest


def J(x):
    return json.loads(x)


@pytest.fixture
def m(tmp_path, monkeypatch):
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    monkeypatch.setenv("BRICKCAD_REFERENCES", str(tmp_path / "references"))
    m.new_model("guard")
    return m


def test_place_on_grid_refuses_a_brick_on_a_tile_without_changing_the_model(m):
    tile = J(m.place_on_grid("6636", "White", cell=[0, 0], to=[5, 0], level=0))
    assert tile["id"] == "p1"
    s = m._sess()
    n, rev = len(s.model(None).refs), s.rev
    r = J(m.place_on_grid("3004", "Red", cell=[0, 0], level=1))
    assert "error" in r and "refused" in r["error"] and "smooth top" in r["error"]
    assert "allow_unjoined=True" in r["error"] and r.get("under") == tile["id"]
    assert len(s.model(None).refs) == n and s.rev == rev
    ok = J(m.place_on_grid("3004", "Red", cell=[0, 0], level=1, allow_unjoined=True))
    assert "error" not in ok and ok["allow_unjoined"] is True and ok["verdict"]["joined"] == {}
    assert J(m.check())["loose"] == [["p2"]]


def test_add_part_refuses_smooth_top_rest_and_keeps_its_revision(m):
    tile = J(m.place_on_grid("6636", "White", cell=[0, 0], to=[5, 0], level=0))
    s = m._sess()
    n, rev = len(s.model(None).refs), s.rev
    r = J(m.add_part("3004", "Red", at=[20, -32, 10]))
    assert "error" in r and "refused" in r["error"] and "smooth top" in r["error"] and r["under"] == tile["id"]
    assert len(s.model(None).refs) == n and s.rev == rev
    ok = J(m.add_part("3004", "Red", at=[20, -32, 10], allow_unjoined=True))
    assert "error" not in ok and ok["id"] == "p2"


def test_place_many_refuses_unjoined_items_but_keeps_allow_unjoined_and_table(m):
    J(m.place_on_grid("6636", "White", cell=[0, 0], to=[5, 0], level=0))
    r = J(m.place_many([
        {"part": "3004", "color": "Red", "cell": [0, 0], "level": 1},
        {"part": "3004", "color": "Blue", "cell": [2, 0], "level": 1, "allow_unjoined": True},
    ]))
    assert r["placed"] == 1 and r["not_placed"] == 1
    assert r["errors"][0]["item"] == 0 and "refused" in r["errors"][0]["error"]
    assert J(m.check())["parts"] == 2
    # plates lying on the table beside each other are allowed
    m.new_model("table")
    r2 = J(m.place_many([{"part": "3958", "color": "Black", "cell": [0, 0], "to": [5, 5], "level": 0},
                         {"part": "3958", "color": "Black", "cell": [6, 0], "to": [11, 5], "level": 0}]))
    assert r2["placed"] == 2 and not r2.get("errors")


def test_a_3455_spans_two_40066_frames_and_is_refused_on_one_frame_top(m):
    a = J(m.place_on_grid("40066", "Tan", cell=[0, 0], level=0))["id"]
    b = J(m.place_on_grid("40066", "Tan", cell=[6, 0], level=0))["id"]
    seats = J(m.seats("3455", "Tan", onto=[a, b], to_all=True))
    spanning = [s for s in seats["seats"] if s["joints"] == 2 and s["to"] == [a, b] and
                s["at"][1] < -160 and any(str(x).startswith(("c0->", "c1->")) or str(x).startswith("c2->")
                                           for x in s["pairs"])]
    assert spanning, seats
    # on top of a single frame: joined to nothing and resting on its top - refused
    m.new_model("one_frame")
    J(m.place_on_grid("40066", "Tan", cell=[0, 0], level=0))
    r = J(m.place_on_grid("3455", "Tan", cell=[0, 0], to=[5, 0], level=21))
    assert "error" in r and "refused" in r["error"]


def test_sturdiness_is_not_sturdy_for_a_brick_resting_on_a_tile(m):
    J(m.place_on_grid("6636", "White", cell=[0, 0], to=[5, 0], level=0))
    J(m.place_on_grid("3004", "Red", cell=[0, 0], level=1, allow_unjoined=True))
    st = J(m.sturdiness())
    assert st["grade"] != "sturdy"
    rest, = st["slides"]["resting"]
    assert rest["parts"] == ["p2"] and rest["rests_on"] == ["p1"]
