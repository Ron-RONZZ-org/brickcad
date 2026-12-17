"""sturdiness(): every seam held by studs weighed - against StableLego's stairs (19 steps hold, 20 do not), a column
pushed at its top, a bonded wall, what only rests on another part, and the ways a body comes off its studs."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from brickcad import sturdy
from brickcad.physics import CLUTCH_PER_STUD
from brickcad.session import Session

FIX = Path(__file__).parent / "fixtures"


def _open(tmp_path, lib, analyzer, text, name="m.ldr"):
    p = tmp_path / name
    p.write_text(text)
    return Session.open(p, lib=lib, analyzer=analyzer)


@pytest.mark.parametrize("n, breaks", [(19, False), (20, True)])
def test_stairs_hold_at_19_and_break_at_20(lib, analyzer, n, breaks):
    s = Session.open(FIX / f"stair{n}.ldr", lib=lib, analyzer=analyzer)
    r = sturdy.sturdiness(s)
    seams = [x for x in r["falls_apart"] + r["weakest"] if x["what"] == "stands on a seam"]
    worst = min(seams, key=lambda x: x["safety"])
    # the seam over the first step carries all the steps above it, on the 4 studs where two steps overlap
    assert worst["how"] == "overhangs" and worst["studs"] == 4
    assert (worst["safety"] < 1.0) == breaks
    assert worst["safety"] == pytest.approx(0.95 if breaks else 1.06, abs=0.02)
    assert worst["held"] == ["p2"] and worst["on"] == ["p1"] and worst["parts"] == n - 1
    assert r["grade"] == "falls apart"           # (a free staircase on one brick tips over on the table, too)
    assert any(x["what"] == "piece on the table" for x in r["falls_apart"])


def test_column_on_four_studs_is_pushed_over_at_its_top(tmp_path, lib, analyzer):
    # 20 2x2 bricks stacked on a 6x6 plate: 23 g, 48 cm of lever above 4 studs
    rows = ["1 15 0 0 0 1 0 0 0 1 0 0 0 1 3958.dat"]
    rows += [f"1 4 0 {-24 * (k + 1)} 0 1 0 0 0 1 0 0 0 1 3003.dat" for k in range(20)]
    s = _open(tmp_path, lib, analyzer, "\n".join(rows) + "\n")
    r = sturdy.sturdiness(s)
    assert not r["falls_apart"]
    top = [x for x in r["easiest_to_push"] if x["what"] == "stands on a seam"][0]
    assert top["held"] == ["p2"] and top["on"] == ["p1"]
    assert top["size"] == "detail" and top["parts"] == 20 and top["studs"] == 4
    # 4 studs, the edge 6 LDU past the outer two: 2.68 N x (2 x 6 + 2 x 26) LDU, against a push 480 LDU up
    W = top["mass_g"] * 1e-3 * 9.81
    assert top["push_n"] == pytest.approx((CLUTCH_PER_STUD * 64 + W * 16) / 484, rel=0.02)
    # on the table it tips over sooner: 26 g, its feet 60 LDU each way, 492 LDU tall
    piece = [x for x in r["easiest_to_push"] if x["what"] == "piece on the table"][0]
    assert piece["push_n"] < top["push_n"] and piece["how"] == "tips over on the table"
    assert r["grade"] == "holds"                  # (light things a touch knocks off: said, the model holds)
    assert "at a light touch" in r["summary"]


def test_bonded_wall_on_a_plate_is_sturdy(tmp_path, lib, analyzer):
    rows = ["1 15 0 0 0 1 0 0 0 1 0 0 0 1 3811.dat"]          # 32x32 baseplate
    for c in range(6):
        off = 0 if c % 2 == 0 else 40
        for k in range(4):
            rows.append(f"1 4 {-160 + off + 80 * k} {-24 * (c + 1)} 0 1 0 0 0 1 0 0 0 1 3001.dat")
    s = _open(tmp_path, lib, analyzer, "\n".join(rows) + "\n")
    r = sturdy.sturdiness(s)
    assert r["grade"] in ("sturdy", "holds") and not r["falls_apart"] and not r["weakest"]
    assert r["pieces"]["count"] == 1 and r["pieces"]["on_the_table"] == 1


def test_a_part_resting_on_a_tile_is_not_joined_but_rests(tmp_path, lib, analyzer):
    # a 2x4 brick on a 2x4 tile (no studs to hold it), the tile on a plate
    rows = ["1 15 0 0 0 1 0 0 0 1 0 0 0 1 3020.dat",      # plate 2x4
            "1 4 0 -8 0 1 0 0 0 1 0 0 0 1 87079.dat",      # tile 2x4 on it
            "1 1 0 -32 0 1 0 0 0 1 0 0 0 1 3001.dat"]      # brick on the tile
    s = _open(tmp_path, lib, analyzer, "\n".join(rows) + "\n")
    insts, owners, rep = s._report(s.main, True)
    solid, mass, com, lo, hi = sturdy._parts(insts, s.doc().scope)
    ja, jb, stud, JP, JA = sturdy._joints(rep, solid)
    p, q, rect = sturdy.rests(np.nonzero(solid)[0], lo, hi, ja, jb)
    got = {(owners[a], owners[b]) for a, b in zip(p.tolist(), q.tolist())}
    assert ("p3", "p2") in got                     # the brick rests on the tile
    assert ("p2", "p1") not in got                 # the tile is held by the plate's studs: a joint, not a rest
    k = list(zip(p.tolist(), q.tolist())).index((owners.index("p3"), owners.index("p2")))
    assert rect[k][4] == pytest.approx(-8.0, abs=0.01)


def test_ways_a_body_comes_off_its_studs():
    up, down, side = np.array([0.0, -1.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0])
    W = 1.0
    # one stud it stands on, its weight 30 LDU out: it turns about the stud's edge (6 LDU out)
    sf, pu, ti, how = sturdy.weigh(np.array([30.0, -20.0, 0.0]), W, -40.0, 0.0, np.zeros((1, 3)), up[None])
    assert how == "overhangs" and sf == pytest.approx(CLUTCH_PER_STUD * 6 / (W * 24), rel=1e-6)
    # its weight over the stud: its weight asks nothing; a push at its top (40 up) opens it
    sf, pu, ti, how = sturdy.weigh(np.array([0.0, -20.0, 0.0]), W, -40.0, 0.0, np.zeros((1, 3)), up[None])
    assert math.isinf(sf) and pu == pytest.approx((CLUTCH_PER_STUD * 6 + W * 6) / 40, rel=1e-6)
    # hanging by two studs: pulled straight out
    sf, pu, ti, how = sturdy.weigh(np.array([10.0, 30.0, 0.0]), W, 0.0, 50.0, np.array([[0.0, 0, 0], [20.0, 0, 0]]),
                                   np.stack([down, down]))
    assert how == "hangs on its studs" and sf == pytest.approx(2 * CLUTCH_PER_STUD / W, rel=1e-6)
    # resting on what is below it as well: it cannot fall off its studs downwards
    sf2, _, _, _ = sturdy.weigh(np.array([10.0, 30.0, 0.0]), W, 0.0, 50.0, np.array([[0.0, 0, 0], [20.0, 0, 0]]),
                                np.stack([down, down]), C=np.array([[-20.0, 50, -20], [40.0, 50, 20]]))
    assert math.isinf(sf2)
    # one stud on its side, its weight beside the stud's axis: it turns on that stud
    sf, pu, ti, how = sturdy.weigh(np.array([10.0, 0.0, 30.0]), W, -10.0, 10.0, np.zeros((1, 3)), side[None])
    assert how == "turns on its one stud" and sf == pytest.approx(CLUTCH_PER_STUD * 6 / (W * 30), rel=1e-6)


def test_the_tool_answers_in_json(tmp_path):
    from brickcad import mcp_server as m
    m.open_model(str(FIX / "stair20.ldr"), check=False)
    r = json.loads(m.sturdiness())
    assert r["grade"] == "falls apart" and r["places"]["falls_apart"] >= 1 and r["fixes"]
    assert set(r["seconds"]) == {"check", "weighing", "slides"}


def test_review_carries_the_grade_and_what_comes_apart():
    from brickcad import mcp_server as m
    m.open_model(str(FIX / "stair20.ldr"))
    r = json.loads(m.review())
    assert r["facts"]["sturdiness"]["grade"] == "falls apart"
    apart = [x for x in r["must_fix"] if "under their own weight" in x["what"]]
    assert apart and apart[0]["places"][0]["how"] == "overhangs" and apart[0]["places"][0]["studs"] == 4
    # 19 steps hold together - and tip over on the table, as one brick under them cannot carry them
    m.open_model(str(FIX / "stair19.ldr"))
    r = json.loads(m.review())
    assert not [x for x in r["must_fix"] if "under their own weight" in x["what"]]
    assert r["facts"]["sturdiness"]["summary"].startswith("1 piece(s) tip over on the table")
    assert any(x["what"].startswith("it does not stand") for x in r["must_fix"])


def test_pieces_standing_at_their_own_height_are_said(tmp_path, lib, analyzer):
    # two plates with a brick on each - one on the table, the other a brick's height above it with nothing under it
    rows = ["1 15 0 0 0 1 0 0 0 1 0 0 0 1 3958.dat", "1 4 0 -24 0 1 0 0 0 1 0 0 0 1 3003.dat",
            "1 15 200 -24 0 1 0 0 0 1 0 0 0 1 3958.dat", "1 4 200 -48 0 1 0 0 0 1 0 0 0 1 3003.dat"]
    s = _open(tmp_path, lib, analyzer, "\n".join(rows) + "\n")
    r = sturdy.sturdiness(s)
    pc = r["pieces"]
    assert pc["count"] == 2 and pc["on_the_table"] == 1
    none_ = pc["standing_on_nothing"]
    assert len(none_) == 1 and none_[0]["stands_on"].startswith("nothing: its foot is 1.0 cm above")
    assert "stand on nothing at their own height" in r["summary"]


def test_a_huge_scene_opens_unchecked(monkeypatch):
    from brickcad import mcp_server as m
    monkeypatch.setattr(m, "HUGE_OPEN", 10)
    r = json.loads(m.open_model(str(FIX / "stair20.ldr")))
    assert r["health"].startswith("not checked: a scene of 20 parts")
    assert m._sess().count_parts() == 20
    r = json.loads(m.open_model(str(FIX / "stair20.ldr"), check=True))
    assert not str(r["health"]).startswith("not checked")
