"""A linkage tried on paper: brickcad.linkage / the linkage tool."""
import json
import math

import numpy as np
import pytest


def test_a_scissor_stage_lifts_its_deck_level(tmp_path, monkeypatch):
    """Two 11-hole arms crossed at their middles, one foot pinned and one on the base's rail, the deck pinned
    to one arm's head and the other head on the deck's rail. The foot pushed 60 LDU in lifts the deck from 120
    to the 173.2 that Pythagoras gives, level all the way - what a lift's designer had worked out by hand."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    pts = dict(A=[0, 0], C=[160, 0], M=[80, 60], B=[160, 120], D=[0, 120], E=[200, 120])
    r = json.loads(m.linkage(pts, bars=[["A", "M", "B"], ["C", "M", "D"], ["D", "E"]], ground=["A"],
                             slides={"C": [1, 0], "B": {"on": ["D", "E"]}}, drive={"slide": "C"}, by=[-60, 30],
                             watch=[["D", "E"]], picture=True))
    assert r["freedoms"] == 1 and r["range"] == [-60.0, 30.0] and all(e["why"] == "reached" for e in r["ends"])
    d = r["points"]["D"]
    assert d["at_range_low"][1] == pytest.approx(math.sqrt(200 ** 2 - 100 ** 2), abs=0.01)
    assert d["at_range_high"][1] == pytest.approx(math.sqrt(200 ** 2 - 190 ** 2), abs=0.01) and d["x"] == [0.0, 0.0]
    assert r["watch"][0]["stays_level"] and r["still"] == ["A"]
    assert r["points"]["C"]["path_ldu"] == pytest.approx(90.0, abs=0.01) and (tmp_path / "linkage.png").exists()
    arms = {tuple(b["bar"]): b["swing_deg"] for b in r["bars"]}
    assert arms[("A", "M", "B")] == pytest.approx(arms[("C", "M", "D")], abs=0.01)
    # pushed as far as it will go: through the arms standing upright (the deck at 200, its highest) and down
    # again on the other side, until they lie flat - on paper nothing is in the way of that; it binds there
    far = json.loads(m.linkage(pts, bars=[["A", "M", "B"], ["C", "M", "D"], ["D", "E"]], ground=["A"],
                               slides={"C": [1, 0], "B": {"on": ["D", "E"]}}, drive={"slide": "C"}, by=[-400, 0]))
    assert far["range"][0] == pytest.approx(-360.0, abs=1.0) and far["ends"][0]["why"].startswith("it binds")
    assert far["points"]["D"]["y"][1] == pytest.approx(200.0, abs=0.5)
    # every point's place at a drive value asked for: the pose to build it in
    mid = json.loads(m.linkage(pts, bars=[["A", "M", "B"], ["C", "M", "D"], ["D", "E"]], ground=["A"],
                               slides={"C": [1, 0], "B": {"on": ["D", "E"]}}, drive={"slide": "C"}, by=[-60, 0], at=[-40, 50]))
    pose = mid["poses"][0]["points"]
    assert pose["C"] == [120.0, 0.0] and pose["D"] == [0.0, 160.0] and pose["M"] == [60.0, 80.0] and pose["B"] == [120.0, 160.0]
    assert "outside the range" in mid["poses"][1]["error"]


def test_a_crank_and_rocker_a_truss_and_a_boom():
    from brickcad.linkage import sketch
    A, D, B = np.array([0.0, 0]), np.array([100.0, 0]), np.array([0.0, 30.0])
    d = float(np.linalg.norm(D - B)); a = (90 ** 2 - 70 ** 2 + d ** 2) / (2 * d); h = math.sqrt(90 ** 2 - a ** 2)
    ex = (D - B) / d
    C = B + a * ex + h * np.array([-ex[1], ex[0]])                   # 90 from the crank's tip, 70 from the rocker's pivot
    four = dict(points=dict(A=A, B=B, C=C, D=D), bars=[["A", "B"], ["B", "C"], ["C", "D"]], ground=["A", "D"])
    r = sketch(**four, drive={"turn": ["A", "B"]}, by=[0, 360], steps=180)
    assert r["range"] == [0.0, 360.0] and r["freedoms"] == 1
    swing = {tuple(b["bar"]): b["swing_deg"] for b in r["bars"]}
    cos = lambda ac: (100 ** 2 + 70 ** 2 - ac ** 2) / (2 * 100 * 70)
    assert swing[("C", "D")] == pytest.approx(math.degrees(math.acos(cos(120)) - math.acos(cos(60))), abs=0.1)
    assert swing[("A", "B")] == 360.0
    # driven by its rocker it goes no further than the rocker swings
    r = sketch(**four, drive={"turn": ["D", "C"]}, by=[-180, 180])
    assert r["range"][1] - r["range"][0] == pytest.approx(swing[("C", "D")], abs=0.2)
    assert all(e["why"].startswith("it binds") for e in r["ends"])
    # a triangle on two pivots is a truss
    r = sketch(dict(A=[0, 0], B=[100, 0], C=[50, 80]), bars=[["A", "C"], ["C", "B"]], ground=["A", "B"],
               drive={"turn": ["A", "C"]}, by=30)
    assert r["freedoms"] == 0 and "truss" in r["rigid"]
    # a boom on an actuator between two pivots: it goes until actuator and boom lie in one line
    r = sketch(dict(P=[0, 0], T=[200, 0], Q=[80, 0], R=[20, -60]), bars=[["P", "Q", "T"]], ground=["P", "R"],
               drive={"length": ["R", "Q"]}, by=[0, 80], watch=[["P", "T"]])
    most = math.hypot(20, 60) + 80 - math.hypot(60, 60)
    assert r["range"][1] == pytest.approx(most, abs=0.2) and r["ends"][1]["why"].startswith("it binds")
    assert r["watch"][0]["angle_deg"][1] == pytest.approx(180.0 - math.degrees(math.atan2(60, 20)), abs=1.0)
    assert "error" in sketch(dict(A=[0, 0]), bars=[["A", "Z"]], drive={"turn": ["A", "Z"]})


def test_a_plan_for_a_crank_and_rocker_on_the_grid_of_holes():
    """Which crank, rod and rocker make a crank's going round into a swing of 80 to 95 degrees - what a wiper's
    designer found with a search script of its own. Every plan is a crank that goes all the way round, swings
    what it says (the linkage solver agrees with the triangle at the dead points), and grips well enough."""
    from brickcad import mcp_server as m
    from brickcad.linkage import sketch
    r = json.loads(m.linkage_plan(swing_deg=[80, 95]))
    assert len(r["plans"]) == 12 and "of" in str(r["found"])
    grips = [p["transmission_deg"] for p in r["plans"]]
    assert min(grips) >= 35.0 and [int(g // 5) for g in grips] == sorted((int(g // 5) for g in grips), reverse=True)
    for p in r["plans"][:5]:
        assert 80.0 <= p["swing_deg"] <= 95.0 and p["crank_ldu"] < min(p["rod_ldu"], p["rocker_ldu"])
        s = sketch(**p["sketch"], steps=120)
        assert s["freedoms"] == 1 and s["range"] == [0.0, 360.0]
        swing = {tuple(b["bar"]): b["swing_deg"] for b in s["bars"]}
        assert swing[("C", "D")] == pytest.approx(p["swing_deg"], abs=0.3) and swing[("A", "B")] == 360.0
        lo, hi = p["rocker_between_deg"]
        assert abs(((hi - lo + 180.0) % 360.0) - 180.0) == pytest.approx(p["swing_deg"], abs=0.2)
    # pivots in bricks on plates: the rocker's pivot may stand a plate or two higher
    fine = json.loads(m.linkage_plan(swing_deg=[80, 95], up_step=8, reach=[160, 72]))
    assert any(p["rocker_pivot_from_crank_pivot"][1] % 20 for p in fine["plans"])
    none = json.loads(m.linkage_plan(swing_deg=[170, 175]))
    assert none["plans"] == [] and "widen swing_deg" in none["why"]
