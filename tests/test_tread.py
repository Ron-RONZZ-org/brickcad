"""A tread or a chain laid round its wheels (tread.py, Session.tread, the MCP tool tread)."""
import json
import math

import numpy as np
import pytest

from brickcad import tread as tr

J = json.loads


def _frame(rear_hole=13, rear_part="57519"):
    """A 15-hole beam on edge, an axle through its 2nd hole and one through another, a sprocket on each."""
    from brickcad import mcp_server as m
    m.new_model("track")
    s = m._sess()
    on_edge = np.eye(4)
    on_edge[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    beam = s.add("32278", 71, m=on_edge)
    holes = sorted([c for c in J(m.connectors(beam, detail=True))["connectors"] if c["what"] == "pin hole"],
                   key=lambda c: c["at"][2])
    ids = dict(beam=beam)
    for tag, h, part in (("front", holes[1], "57519"), ("rear", holes[rear_hole], rear_part)):
        ax = J(m.attach("3706", "Black", to=[f"{beam}:{h['name']}"]))["id"]
        w = J(m.attach(part, "Black", onto=[ax], near=[h["at"][0] + 30.0, h["at"][1], h["at"][2]], within=12))
        ids[tag], ids[tag + "_axle"] = w["id"], ax
    return m, s, ids


def _hinges(s, link):
    insts, _ = s._instances_of(s.main)
    P = np.array([i.m[:3, 3] for i in insts if i.part.startswith(link)])
    return P, np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1)


def test_a_tread_laid_round_two_sprockets(tmp_path):
    """Until now a model with tracks could be read (42006's excavator, 8275's bulldozer) and not made: no tool
    laid a loop of links, and the first of the models the user named as the bar - 8043 - stands on two of them.
    tread() lays one as official models draw it; from then on the kernel treats it as it treats theirs."""
    m, s, ids = _frame()
    out = J(m.tread([ids["front"], ids["rear"]]))
    assert out["links"] == 26 and out["link"] == "57518" and out["pitch_ldu"] == 30.0
    assert out["way_round_ldu"] == 780.0 and out["slack_ldu"] == 0.0
    assert "hangs_loose" not in out and "tight" not in out and "not_touched" not in out
    assert out["wheels"] == [dict(id=ids["front"], teeth=10, links_on_it=5.0), dict(id=ids["rear"], teeth=10, links_on_it=5.0)]
    v = out["verdict"]
    assert v["ok"] and v["pieces"] == 1 and v["collisions"] == []
    assert v["joined"] == {ids["rear"]: {"track": 6}, ids["front"]: {"track": 6}}
    # every link's bar in the clips of the one before: 30 LDU from hinge to hinge, all the way round
    P, d = _hinges(s, "57518")
    assert len(P) == 26 and d.min() == pytest.approx(30.0, abs=1e-6) and d.max() == pytest.approx(30.0, abs=1e-6)
    # the hinges on the sprockets lie on the circle ten links make
    r10 = 30.0 / (2 * math.sin(math.pi / 10))
    front = s._instances_of(s.main)[0][[o for o in s._instances_of(s.main)[1]].index(ids["front"])].m[:3, 3]
    rad = np.linalg.norm((P - front)[:, 1:], axis=1)
    assert sorted(rad.round(2))[:6] == [round(r10, 2)] * 6
    assert J(m.list_parts())["parts"][-1]["part"] == out["submodel"] == "tread_1.ldr"
    c = J(m.check())
    assert c["pieces"] == 1 and c["n_collisions"] == 0 and c["loose"] == []
    k = J(m.mechanism())
    assert k["gear_meshes"] == [dict(a=ids["front"], b=ids["rear"], kind="chain or tread", teeth=[10, 10])]
    assert k["degrees_of_freedom"] == 1
    d_ = J(m.drive(ids["front"], 90))
    assert d_["reached"] and [(r["parts"], r["ratio"], r["turned"]) for r in d_["moves"]] == \
        [([ids["front_axle"], ids["front"]], "1", 90.0), ([ids["rear_axle"], ids["rear"]], "1", 90.0)]
    st = J(m.physics())["stability"]
    assert st["stands"] and st["on_ground"] and all(o.startswith(out["id"] + ".") for o in st["on_ground"])
    assert J(m.review())["must_fix"] == []
    assert next(r for r in J(m.bom())["parts"] if r["part"] == "57518")["count"] == 26
    # it goes into the file and comes back as a tread; taken off, its links are gone with it
    path = tmp_path / "track.mpd"
    m.save_model(str(path))
    assert "0 !BRICKCAD TREAD [link=57518]" in path.read_text()
    m.open_model(str(path))
    s = m._sess()
    assert J(m.mechanism())["gear_meshes"][0]["kind"] == "chain or tread"
    assert J(m.remove_part(out["id"]))["removed"] == out["id"] and list(s.models) == ["track.ldr"]
    assert J(m.mechanism()).get("gear_meshes") in (None, [])
    assert J(m.undo())["undone"] and "tread_1.ldr" in s.models and len(_hinges(s, "57518")[0]) == 26


def test_unequal_sprockets_turn_by_their_teeth_and_a_loose_tread_is_said():
    """A 10-tooth and a 6-tooth sprocket 11 studs apart: 23 links go round with 8.3 LDU to spare - said, with
    the two distances at which a loop is tight. The beam reaches past the small sprocket's rim: the links run
    into it. And the small sprocket makes 5/3 turns for one of the large (it was 1.633: the rims less 2 LDU)."""
    m, s, ids = _frame(12, "57520")
    out = J(m.tread([ids["front"], ids["rear"]]))
    assert (out["links"], out["way_round_ldu"], out["slack_ldu"]) == (23, 681.7, 8.3)
    assert out["wheels"] == [dict(id=ids["front"], teeth=10, links_on_it=5.3), dict(id=ids["rear"], teeth=6, links_on_it=2.8)]
    assert out["hangs_loose"].startswith("the loop is 8.3 LDU longer than its way round")
    assert out["tight"] == (f"tight: 23 links with the axles of {ids['front']} and {ids['rear']} 4.2 LDU further apart "
                            f"(224.2), or 22 links with the axles of {ids['front']} and {ids['rear']} 10.9 LDU nearer (209.1)")
    v = out["verdict"]
    assert not v["ok"] and len(v["collisions"]) == 1 and v["collisions"][0]["a"] == ids["beam"]
    assert v["collisions"][0]["b"].startswith(out["id"] + ".")
    P, d = _hinges(s, "57518")
    assert 29.6 < d.min() and d.max() < 29.95                      # (the slack shared by all the hinges)
    assert J(m.mechanism())["gear_meshes"] == [dict(a=ids["front"], b=ids["rear"], kind="chain or tread", teeth=[10, 6])]
    d_ = J(m.drive(ids["front"], 90))
    assert [(r["ratio"], r["turned"]) for r in d_["moves"]] == [("1", 90.0), ("5/3", 150.0)]
    # at the distance it names, the loop is tight
    C, R, N = [np.array([0.0, 0.0]), np.array([224.2, 0.0])], [30 / (2 * math.sin(math.pi / n)) for n in (10, 6)], [10, 6]
    laid = tr.lay(C, R, N, 30.0)
    assert laid["n"] == 23 and (23 - laid["total"]) * 30.0 == pytest.approx(0.0, abs=0.1)
    # so many links, when asked for; too few are refused
    m.undo()
    assert J(m.tread([ids["front"], ids["rear"]], links=24))["slack_ldu"] == 38.3
    m.undo()
    assert J(m.tread([ids["front"], ids["rear"]], links=22))["error"] == \
        "22 links are 21.7 LDU short of the way round (681.7 LDU: 23 links at least)"


def test_a_chain_round_two_gears_and_a_tread_over_a_roller():
    from brickcad import mcp_server as m

    def at(x=0.0, y=0.0):
        t = np.eye(4)
        t[:3, 3] = [x, y, 0.0]
        return t
    # the chain link takes two teeth: 12 links round a 24-tooth gear, 8 round a 16-tooth one
    m.new_model("chain")
    s = m._sess()
    a, b = s.add("3648b", 71, m=at()), s.add("94925", 71, m=at(100.0))
    out = J(m.tread([a, b], link="3711"))
    assert (out["submodel"], out["links"], out["way_round_ldu"], out["slack_ldu"]) == ("chain_1.ldr", 23, 361.0, 7.0)
    assert out["wheels"] == [dict(id=a, teeth=24, links_on_it=6.4), dict(id=b, teeth=16, links_on_it=3.7)]
    _, d = _hinges(s, "3711")
    assert 15.6 < d.min() and d.max() < 15.9
    k = J(m.mechanism())
    assert k["gear_meshes"] == [dict(a=a, b=b, kind="chain or tread", teeth=[24, 16])] and k["degrees_of_freedom"] == 1
    assert J(m.check())["n_collisions"] == 0
    # two large sprockets and a small one above between them: the loop runs over it
    m.new_model("three")
    s = m._sess()
    a, b, c = s.add("57519", 71, m=at()), s.add("57519", 71, m=at(300.0)), s.add("57520", 71, m=at(140.0, -80.0))
    out = J(m.tread([a, b, c], link="88323"))
    assert (out["links"], out["way_round_ldu"], out["slack_ldu"]) == (31, 923.5, 6.5)
    assert [(w["id"], w["links_on_it"]) for w in out["wheels"]] == [(a, 4.4), (b, 4.4), (c, 0.7)]
    assert "tight" in out and "a wheel moved outward" in out["tight"]
    assert [(g["a"], g["b"]) for g in J(m.mechanism())["gear_meshes"]] == [(a, b)]
    # a wheel that lies inside the way is said, not run over
    m.undo()
    inner = s.add("57520", 71, m=at(150.0, 0.0))
    out = J(m.tread([a, b, inner]))
    assert out["not_touched"] == [inner] and "runs_over" not in out and out["links"] == 30 and out["slack_ldu"] == 0.0
    # ... and a roller as large as the sprockets, in line with them, is one the runs lie on
    m.new_model("rollers")
    s = m._sess()
    a, b, roller = s.add("57519", 71, m=at()), s.add("57519", 71, m=at(300.0)), s.add("57519", 71, m=at(150.0))
    out = J(m.tread([a, roller, b]))
    assert out["runs_over"] == [roller] and "not_touched" not in out and out["links"] == 30
    assert [w["id"] for w in out["wheels"]] == [a, b]


def test_what_a_tread_cannot_go_round_is_said():
    from brickcad import mcp_server as m

    def at(x=0.0, y=0.0, z=0.0):
        t = np.eye(4)
        t[:3, 3] = [x, y, z]
        return t
    m.new_model("no")
    s = m._sess()
    a, b = s.add("57519", 71, m=at()), s.add("57519", 71, m=at(240.0))
    beam = s.add("32316", 71, m=at(0.0, 200.0))
    gear = s.add("3648b", 71, m=at(0.0, 400.0))
    odd = s.add("57519", 71, m=at(240.0, 0.0, 40.0))
    turned = np.eye(4)
    turned[:3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
    turned[:3, 3] = [500.0, 0.0, 0.0]
    across = s.add("57519", 71, m=turned)
    err = lambda *a_, **k_: J(m.tread(*a_, **k_))["error"]
    assert err([a]).startswith("a tread goes round two wheels at least")
    assert err([a, "p999"]) == "no part 'p999'"
    assert err([a, b], link="3711") == f"{a} (57519) is a sprocket for the wide tread links 57518 and 88323: 3711 runs on gears"
    assert err([gear, a], link="57518").startswith(f"{gear} (3648b) is a gear: the chain link 3711 and the narrow tread link")
    assert err([a, b], link="32316").startswith("32316 is no link of a tread or chain")
    assert err([a, beam]).startswith(f"{beam} (32316: Technic Beam  5) has no teeth for a tread or a chain")
    assert err([a, odd]) == (f"the wheels are not in one plane: {odd} stands 40.0 LDU along the axles from {a} "
                             f"(the two sides of a vehicle are two treads)")
    assert err([a, across]).startswith(f"{across} turns about another line than {a}")
    n = len(s._instances_of(s.main)[0])
    assert list(s.models) == ["no.ldr"] and n == 6                 # nothing was made on the way


def test_a_tread_gets_its_step_after_its_wheels():
    """A loop of links is no unit of the plan - nothing pushes it on - so a new plan gave it no step: it kept the
    number it had and stood, in the instructions, before the sprockets it runs round."""
    m, s, ids = _frame()
    out = J(m.tread([ids["front"], ids["rear"]], step=1))
    for i, pid in enumerate([ids["beam"], ids["front_axle"], ids["front"], ids["rear_axle"], ids["rear"]]):
        m.set_step([pid], i + 2)
    p = J(m.plan_steps(keep_steps=False))
    assert p["laid_on_after_their_wheels"] == [dict(part=out["id"], step=p["n_steps"])]
    steps = {r["id"]: r["step"] for r in J(m.list_parts())["parts"]}
    assert steps[out["id"]] > max(steps[ids["front"]], steps[ids["rear"]])
    assert steps[out["id"]] == max(steps.values()) and list(steps)[-1] == out["id"]
    assert J(m.assembly_check())["can_be_put_together"]


def test_the_way_round_circles():
    P = lambda x, y: np.array([float(x), float(y)])
    # two equal wheels: the way is two half circles and two straight runs
    way = tr.way_round([P(0, 0), P(100, 0)], [10.0, 10.0])
    assert [i for i, _, _ in way] == [0, 1]
    pieces, total = tr.pieces_of([P(0, 0), P(100, 0)], [10.0, 10.0], [6, 6], 10.0)
    assert [pc[0] for pc in pieces] == ["arc", "run", "arc", "run"]
    assert total == pytest.approx(3 + 10 + 3 + 10)                 # half of 6 teeth, 100 / 10, twice
    # a wheel inside the way is not on it; one that pushes the way outward is, in its turn
    assert sorted(i for i, _, _ in tr.way_round([P(0, 0), P(100, 0), P(50, 0)], [10.0, 10.0, 5.0])) == [0, 1]
    assert sorted(i for i, _, _ in tr.way_round([P(0, 0), P(100, 0), P(50, 40)], [10.0, 10.0, 5.0])) == [0, 1, 2]
    # three in a row, the middle one as large: the runs lie on it, the loop is wrapped round the outer two
    C3, R3 = [P(0, 0), P(100, 0), P(50, 0)], [10.0, 10.0, 10.0]
    assert sorted(i for i, _, _ in tr.way_round(C3, R3)) == [0, 1]
    laid = tr.lay(C3, R3, [6, 6, 6], 10.0)
    assert laid["beside"] == {2: pytest.approx(0.0, abs=1e-9)} and laid["n"] == 26
    assert tr.lay([P(0, 0), P(100, 0), P(50, 0)], [10.0, 10.0, 5.0], [6, 6, 3], 10.0)["beside"] == {2: pytest.approx(5.0)}
    # a large wheel with a small one standing out of it on either side: the large one is on the way twice
    big = tr.way_round([P(0, 0), P(-45, 0), P(45, 0)], [40.0, 10.0, 10.0])
    assert [i for i, _, _ in big].count(0) == 2 and sorted(i for i, _, _ in big) == [0, 0, 1, 2]
    # one wheel inside another: no way
    assert tr.way_round([P(0, 0), P(2, 0)], [20.0, 5.0]) == []
    # a loop a hinge's play short of its way still goes on; more than that takes another link
    assert tr.least_links(34.0, 30.0) == 34 and tr.least_links(34.1, 30.0) == 34 and tr.least_links(34.2, 30.0) == 35


def test_the_links_run_round_with_their_sprockets_in_the_studio():
    """The kernel turns the wheels of a loop and leaves its links where they are drawn. In the studio's Motion
    tab that showed two sprockets turning under a tread that stood still. Each link is put where the loop, so
    many slots further on, has one - in every frame, and in the pose kept when the motion is over."""
    import base64
    from brickcad.studio import motions
    from brickcad.studio.scene import listed
    m, s, ids = _frame()
    J(m.tread([ids["front"], ids["rear"]]))
    mo = motions.list_motions(s)["motions"][0]
    fr = motions.motion_frames(s, mo["part"], mo.get("about"), mo.get("mode", "turn"))
    assert fr["free"] and fr["range"] == [0.0, 360.0]
    insts, _, _ = listed(s, s.main)
    links = [k for k, i in enumerate(insts) if i.part.startswith("57518")]
    assert len(fr["moving"]) == 30 and set(links) <= set(fr["moving"])          # 26 links, two axles, two sprockets
    col = {ii: j for j, ii in enumerate(fr["moving"])}
    mats = np.frombuffer(base64.b64decode(fr["mats"]), np.float32).reshape(fr["n_frames"], len(fr["moving"]), 12)
    at = lambda fi: np.array([mats[fi, col[k]].reshape(4, 3).T[:, 3] for k in links])
    # as drawn where the motion begins; every frame a closed loop of links 30 LDU from hinge to hinge
    assert np.abs(at(0) - np.array([insts[k].m[:3, 3] for k in links])).max() < 1e-3
    for fi in range(fr["n_frames"]):
        P = at(fi)
        d = np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1)
        assert 29.9 < d.min() and d.max() < 30.2
    # a tenth of a turn of a 10-tooth sprocket is one link: the lower run goes 30 LDU the way the rims go
    q45 = fr["q"].index(45.0)
    low = int(np.argmax(at(0)[:, 1] + (np.abs(at(0)[:, 2]) < 60) * 1000.0))     # a link in the middle of the lower run
    assert (at(q45)[low] - at(0)[low]).round(2).tolist() == [0.0, 0.0, 37.5]
    # once round by the wheel: every link stands where the one ten slots on stood
    P0, P1 = at(0), at(fr["n_frames"] - 1)
    assert np.abs(P1 - np.roll(P0, -10, axis=0)).max() < 0.05 or np.abs(P1 - np.roll(P0, 10, axis=0)).max() < 0.05
    # the motion over at 54 degrees: the pose kept has the loop a link and a half on, and the next motion
    # begins from there
    c, note = motions.stand_after(s, mo["part"], mo.get("about"), mo.get("mode", "turn"), 54.0)
    assert note["done"] == 54.0
    rows = motions.stand_rows(s, c)
    assert len(rows["moved"]) == 30
    st = c._stand[1]
    assert (st[links[low]][:3, 3] - insts[links[low]].m[:3, 3]).round(2).tolist() == [0.0, 0.0, 45.0]
    P = np.array([st[k][:3, 3] for k in links])
    d = np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1)
    assert 29.9 < d.min() and d.max() < 30.2
    fr2 = motions.motion_frames(c, mo["part"], mo.get("about"), mo.get("mode", "turn"))
    mats2 = np.frombuffer(base64.b64decode(fr2["mats"]), np.float32).reshape(fr2["n_frames"], len(fr2["moving"]), 12)
    col2 = {ii: j for j, ii in enumerate(fr2["moving"])}
    assert np.abs(np.array([mats2[0, col2[k]].reshape(4, 3).T[:, 3] for k in links]) - P).max() < 1e-3
    # the model's own lines are as they were
    assert np.abs(np.array([i.m[:3, 3] for i in listed(s, s.main)[0]]) - np.array([i.m[:3, 3] for i in insts])).max() == 0.0


def test_a_loop_as_drawn_and_its_links_moved_along_it():
    P = lambda x, y: np.array([float(x), float(y)])
    C, R, N = [P(0, 0), P(240, 0)], [30 / (2 * math.sin(math.pi / n)) for n in (10, 10)], [10, 10]
    laid = tr.lay(C, R, N, 30.0)
    b0, A = np.zeros(3), np.column_stack([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])   # 57518's frame
    frame = (b0, 30.0, A)
    u, e1, e2 = np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    H = [e1 * p[0] + e2 * p[1] for p in laid["points"]]
    M = {}
    for i in range(laid["n"]):
        t = H[(i + 1) % laid["n"]] - H[i]
        t = t / np.linalg.norm(t)
        m_ = np.eye(4)
        m_[:3, :3] = np.column_stack([t, u, np.cross(t, u)]) @ A.T
        m_[:3, 3] = H[i]
        M[100 + i] = m_
    wheels = [(7, np.zeros(3), u, 47.75, 10), (8, np.array([240.0, 0.0, 0.0]), u, 47.75, 10)]
    loops = tr.find_loops(M, {k: frame for k in M}, wheels)
    assert len(loops) == 1
    lp = loops[0]
    assert len(lp["links"]) == 26 and [w[0] for w in lp["wheels"]] == [7, 8] and [w[3] for w in lp["wheels"]] == [10, 10]
    assert all(np.allclose(r, np.eye(4), atol=1e-9) for r in lp["rel"])
    # no slots on: every link where it is drawn; a whole slot on: where the next one is drawn
    assert all(np.allclose(m_, M[k], atol=1e-9) for k, m_ in tr.advanced(lp, 0.0).items())
    one = tr.advanced(lp, 1.0)
    assert all(np.allclose(one[k], M[lp["links"][(j + 1) % 26]], atol=1e-6) for j, k in enumerate(lp["links"]))
    # half a slot on: still a closed loop of links 30 LDU from hinge to hinge, the hinges on a wheel on its circle
    half = tr.advanced(lp, 0.5)
    Ph = np.array([half[k][:3, 3] for k in lp["links"]])
    d = np.linalg.norm(np.roll(Ph, -1, axis=0) - Ph, axis=1)
    assert 29.9 < d.min() and d.max() < 30.2
    left = Ph[Ph[:, 0] < -1.0]
    assert len(left) >= 4 and np.abs(np.linalg.norm(left[:, :2], axis=1) - R[0]).max() < 1e-6
    # which way the slots run for a turn about the axis, and a turn read off a rotation
    c, s_ = math.cos(0.4), math.sin(0.4)
    assert tr.turned_about(np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1.0]]), u) == pytest.approx(0.4)
    assert tr.turned_about(np.array([[c, s_, 0], [-s_, c, 0], [0, 0, 1.0]]), u) == pytest.approx(-0.4)
    assert lp["wheels"][0][4] == lp["wheels"][1][4] == 1.0          # laid counter-clockwise about u
    # fewer than eight links, or a row that does not close, is no loop
    assert tr.find_loops({k: M[k] for k in list(M)[:7]}, {k: frame for k in M}, wheels) == []
    assert tr.find_loops({k: M[k] for k in list(M)[:20]}, {k: frame for k in M}, wheels) == []


def test_a_loop_drawn_with_a_seam_is_still_a_loop():
    """Generated treads in official files close with a seam: a link missing, a link drawn twice, a link put in
    the other way round. Each is read as it is drawn and carried on as it is drawn."""
    C, R, N = [np.array([0.0, 0.0]), np.array([240.0, 0.0])], [30 / (2 * math.sin(math.pi / 10))] * 2, [10, 10]
    laid = tr.lay(C, R, N, 30.0)
    A = np.column_stack([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    frame = (np.zeros(3), 30.0, A)
    u = np.array([0.0, 0.0, 1.0])
    H = [np.array([p[0], p[1], 0.0]) for p in laid["points"]]
    n = laid["n"]

    def link(j, other_way_round=False):
        t = H[(j + 1) % n] - H[j]
        t = t / np.linalg.norm(t)
        m_ = np.eye(4)
        if other_way_round:                     # its bar where the next hinge is, its clips at this one
            m_[:3, :3] = np.column_stack([-t, -u, np.cross(t, u)]) @ A.T
            m_[:3, 3] = H[(j + 1) % n]
        else:
            m_[:3, :3] = np.column_stack([t, u, np.cross(t, u)]) @ A.T
            m_[:3, 3] = H[j]
        return m_

    wheels = [(7, np.zeros(3), u, 47.75, 10), (8, np.array([240.0, 0.0, 0.0]), u, 47.75, 10)]
    M = {100 + j: link(j, other_way_round=(j == 7)) for j in range(n) if j != 15}       # one missing, one reversed
    again = link(3)
    again[:3, 3] += [0.6, 0.8, 0.0]
    M[200] = again                                                                      # one drawn twice
    loops = tr.find_loops(M, {k: frame for k in M}, wheels)
    assert len(loops) == 1
    lp = loops[0]
    assert len(lp["links"]) == 26 and len(lp["B"]) == 26                # 25 places with a link, one empty
    slot = dict(zip(lp["links"], lp["slot"]))
    assert slot[200] == slot[103] and sorted(set(lp["slot"])) == [j for j in range(26) if j != 15]
    assert np.abs(lp["B"] - np.array(H)).max() < 1e-6                   # the hinge points are the loop's own
    assert [w[3] for w in lp["wheels"]] == [10, 10]
    # where it is drawn, and a slot on: the reversed link stays reversed, the twin stays with its twin, the
    # link before the gap goes into it
    assert all(np.allclose(m_, M[k], atol=1e-9) for k, m_ in tr.advanced(lp, 0.0).items())
    one = tr.advanced(lp, 1.0)
    assert np.allclose(one[114], link(15), atol=1e-6) and np.allclose(one[106], link(7), atol=1e-6)
    assert np.allclose(one[107], link(8, other_way_round=True), atol=1e-6)
    assert np.allclose(one[200][:3, 3] - one[103][:3, 3], [0.6, 0.8, 0.0], atol=1e-6)
    # an open row of links, however long, is no loop
    assert tr.find_loops({k: m_ for k, m_ in M.items() if not 110 <= k <= 118}, {k: frame for k in M}, wheels) == []


def test_a_tread_is_held_by_the_wheels_it_goes_round():
    """A link counts as lying on a sprocket where their meshes meet. Round sprockets that stand a tooth further
    round, the links lie 1.1 LDU clear of every tooth - and a finished excavator was "in 3 pieces", its two
    treads "joined to nothing: they would fall". A loop laid round wheels cannot leave them: it is one piece
    with each wheel it still goes round, however the wheel is turned; with the wheel gone it is loose."""
    from brickcad import mcp_server as m
    for rot in ([0, 0, 1, 0, 1, 0, -1, 0, 0], [0, 0, -1, 1, 0, 0, 0, -1, 0]):
        m.new_model("round")
        a = J(m.add_part("57519", "Black", at=[170, -60, -140], rot=rot))["id"]
        b = J(m.add_part("57519", "Black", at=[170, -60, 160], rot=rot))["id"]
        loop = J(m.tread([a, b]))
        assert loop["links"] == 30, loop
        ck = J(m.check())
        assert ck["pieces"] == 1 and ck["n_collisions"] == 0, (rot, ck["pieces"])
    # a wheel that is no longer within the loop is not held by it
    m.move_part(a, by=[0, 0, -460])
    assert J(m.check())["pieces"] == 2
