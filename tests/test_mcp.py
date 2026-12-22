"""Drive the MCP server over stdio like an agent would."""
import asyncio
import collections
import json
import os
import sys
from pathlib import Path

import pytest

EXE = Path(sys.executable).parent / "brickcad"


async def _run(tmp):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    params = StdioServerParameters(command=str(EXE), args=["mcp"], env={**os.environ, "BRICKCAD_OUT": str(tmp)})
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            tools = {t.name for t in (await s.list_tools()).tools}
            assert {"seats", "attach", "check", "render_model", "turn_joint"} <= tools

            async def call(tool, **args):
                res = await s.call_tool(tool, args)
                text = res.content[0].text
                return json.loads(text)
            await call("new_model", name="t")
            a = (await call("add_part", part="32524", color="Yellow"))["id"]
            pin = await call("attach", part="2780", color="Black", onto=[a])
            assert pin["verdict"]["ok"], pin
            arm = await call("attach", part="32524", color="Red", onto=[pin["id"]])
            assert arm["verdict"]["collisions"] == []
            t = await call("turn_joint", id=arm["id"], about=pin["id"], angle=30)
            assert t.get("turned") == 30.0, t
            st = await call("seats", part="3705", onto=[a], color="Black")
            assert st["n"] > 0 and "slide" in st["seats"][0]
            ax = await call("attach", part="3705", color="Black", seat=0, offset=10)
            assert "id" in ax
            loop = await call("turn_joint", id=arm["id"], about=pin["id"], angle=30)
            assert "error" in loop or loop.get("turned") == 30.0
            chk = await call("check")
            assert chk["n_collisions"] == 0, chk
            pic = await call("render_model")
            assert Path(pic["picture"]).exists()
            saved = await call("save_model", path=str(tmp / "t.mpd"))
            assert Path(saved["saved"]).exists()
            info = await call("open_model", path=str(tmp / "t.mpd"))
            assert info["parts"]


def test_mcp_roundtrip(tmp_path):
    asyncio.run(_run(tmp_path))


def test_move_part_piece_moves_everything_joined_as_one():
    """A subassembly built apart from the model is turned and brought over as one rigid piece."""
    import json
    import numpy as np
    from brickcad import mcp_server as m
    m.new_model("piece")
    s = m._sess()
    base = s.add("32316", 0, m=np.eye(4))                               # a beam: the model
    far = np.eye(4); far[:3, 3] = [400, 0, 0]
    beam = s.add("32316", 14, m=far)                                    # a second beam, apart
    pin = json.loads(m.attach("2780", "Black", onto=[beam]))["id"]      # with a pin in it
    before = {i: s.find(i).m.copy() for i in (base, beam, pin)}
    rel = np.linalg.inv(before[beam]) @ before[pin]
    r = json.loads(m.move_part(beam, piece=True, turn=[0, 1, 0, 90], by=[0, -60, 0]))
    assert sorted(r["moved"]) == sorted([beam, pin]), r
    assert np.allclose(s.find(base).m, before[base])                    # the model stays
    assert np.allclose(np.linalg.inv(s.find(beam).m) @ s.find(pin).m, rel, atol=1e-6)   # rigid
    assert np.allclose(s.find(beam).m[:3, 3], [400, -60, 0], atol=1e-6)
    assert not np.allclose(s.find(beam).m[:3, :3], before[beam][:3, :3])
    m.undo()
    assert np.allclose(s.find(pin).m, before[pin]) and np.allclose(s.find(beam).m, before[beam])


def test_flatten_submodel_keeps_world_poses():
    import json
    import numpy as np
    from brickcad import mcp_server as m
    m.new_model("flat")
    s = m._sess()
    beam = s.add("32316", 14, m=np.eye(4))
    pin = json.loads(m.attach("2780", "Black", onto=[beam]))["id"]
    world = {s.find(i).name: s.find(i).m.copy() for i in (beam, pin)}
    sub = json.loads(m.make_submodel([beam, pin], "arm"))
    r = json.loads(m.move_part(sub["id"], by=[0, -40, 60]))
    out = json.loads(m.flatten_submodel(sub["id"], step=7))
    assert out["parts"] == 2 and not out.get("error"), out
    refs = {r_.name: r_ for r_ in s.models[s.main].refs}
    assert set(refs) == set(world) and all(r_.step == 7 for r_ in refs.values())
    for name, m0 in world.items():
        want = m0.copy(); want[:3, 3] += [0, -40, 60]
        assert np.allclose(refs[name].m, want, atol=1e-6)
    m.undo()
    assert any(r_.id == sub["id"] for r_ in s.models[s.main].refs)


def test_rigid_hose_bends_between_two_holes_and_counts_as_its_part():
    """42057 step 66: a 9L rigid 3 mm hose from an angle connector's axle hole up to a cross block's. LDraw has
    it only straight (76324); a parts list calls it 75c09."""
    import json
    import numpy as np
    from brickcad import mcp_server as m
    m.new_model("hose")
    s = m._sess()
    a = s.add("32013", 15, m=np.eye(4))
    far = np.eye(4); far[:3, 3] = [120, -60, 0]
    b = s.add("32184", 0, m=far)
    ha = next(c.split()[0] for c in json.loads(m.connectors(a))["connectors"] if c.split()[1:3] == ["axle", "hole"])
    hb = next(c.split()[0] for c in json.loads(m.connectors(b))["connectors"] if c.split()[1:3] == ["axle", "hole"])
    r = json.loads(m.flex("rigid_hose_9", f"{a}:{ha[1:]}", f"{b}:{hb[1:]}", color="Black"))
    assert r.get("id") and r["part"] == "76324" and abs(r["length_ldu"] - 180.0) < 0.5, r
    assert r["ends_apart"] < 180.0
    hoses = [d for d in s.bom() if d["part"] == "76324"]
    assert len(hoses) == 1 and hoses[0]["count"] == 1                    # one hose, not its twenty segments
    assert not [d for d in s.bom() if d["part"] in ("77", "u9053")]
    short = json.loads(m.flex("rigid_hose_3", f"{a}:{ha[1:]}", f"{b}:{hb[1:]}"))
    assert short.get("error")                                            # 60 LDU cannot span the gap


def test_mirror_keeps_an_axle_pin_the_right_way_round():
    """An axle pin's two ends differ by little: turned end for end it still passed the mirror's likeness test
    and was taken, pin end where the axle end belongs (stages J and K). The best-fitting turn is taken now."""
    import json
    import numpy as np
    from brickcad import mcp_server as m
    m.new_model("mirror")
    s = m._sess()
    beam = s.add("32316", 0, m=np.eye(4))
    hole = next(c.split()[0] for c in json.loads(m.connectors(beam))["connectors"] if c.split()[1:3] == ["pin", "hole"])
    pin = json.loads(m.attach("43093", "Blue", to=[f"{beam}:{hole}"]))
    assert pin["verdict"]["joined"][beam] == {"pin": 1}, pin                 # pin end in the beam by default
    ends = pin["seat"]["ends"]
    along = int(np.argmax(np.abs(np.array(ends["pin end"]) - np.array(ends["axle end"]))))
    axis = "xyz"[along]                                                       # mirror across the pin's own axis
    r = json.loads(m.mirror([beam, pin["id"]], axis=axis, at=-100.0, step=7))
    assert len(r["made"]) == 2 and not r["unmatched"], r
    assert not r["verdict"]["collisions"] and not r["verdict"]["misaligned"], r
    b2, p2 = r["made"]
    assert s.verdict(p2)["joined"].get(b2) == {"pin": 1}                      # still its pin end, in the copy
    assert all(s.find(i).step == 7 for i in r["made"])


def test_mirror_takes_a_part_that_is_its_own_image_another_way():
    """A bent beam's axle hole is written from one of its faces, an actuator's eye too; a corner plate is its
    own image across its diagonal; a plate of 16 x 16 studs lay half an LDU from itself by sampling. None of
    them "had a mirror image" - half a car body came back without its bent beams, the designer set them by
    hand. Each copy is the source's image, corner for corner. A propeller still has none, nor a corner panel
    with a print on one wall (on average it is like its image - with the print on the other wall)."""
    import json
    import numpy as np
    from scipy.spatial import cKDTree
    from brickcad import mcp_server as m
    m.new_model("mirror2")
    s = m._sess()
    up = np.array([[0, 1, 0], [0, 0, -1], [-1, 0, 0.]])                       # as the designer's beam stood
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = up, [80, -129, -270]
    for part in ("32140", "32271", "6629", "32009", "32056", "62271c01", "2420", "3045", "6003", "91405"):
        rid = s.add(part, 4, m=M)
        r = json.loads(m.mirror([rid], axis="x", at=0))
        assert len(r["made"]) == 1 and not r["unmatched"], (part, r)
        a, b = s.find(rid), s.find(r["made"][0])
        assert b.name == a.name, part
        V = s.doc().scope.flat(a.name).tris.reshape(-1, 3)
        image = V @ a.m[:3, :3].T + a.m[:3, 3]
        image[:, 0] = -image[:, 0]
        copy = V @ b.m[:3, :3].T + b.m[:3, 3]
        assert cKDTree(copy).query(image)[0].max() < 0.5 and cKDTree(image).query(copy)[0].max() < 0.5, part
        m.remove_part(rid)
        m.remove_part(r["made"][0])
    for part in ("6041", "2345p02"):
        rid = s.add(part, 4, m=M)
        r = json.loads(m.mirror([rid], axis="x", at=0))
        assert r["unmatched"] == [rid] and not r["made"], (part, r)


def test_a_list_cut_short_says_so_before_its_rows():
    """open_connectors() was cut at sixty rows without a word, and took no limit; list_parts() named what it
    had left out after its four hundred rows; two ids in one string were one unknown part. A designer took
    the sixty free holes for all a car's side had, and the four hundred parts for the whole car."""
    import json
    from pathlib import Path
    from brickcad import mcp_server as m
    m.open_model(str(Path(__file__).parent / "fixtures" / "supercar_chassis.mpd"))
    every = json.loads(m.open_connectors(limit=0))
    assert every["n"] == len(every["connectors"]) > 60 and "more" not in every
    some = json.loads(m.open_connectors())
    assert some["n"] == every["n"] and len(some["connectors"]) == 60 and some["more"] == every["n"] - 60
    assert list(some).index("more") < list(some).index("connectors")
    few = json.loads(m.open_connectors(near=[0, -100, 0], within=200.0, limit=5))
    assert len(few["connectors"]) == 5 and few["more"] == few["n"] - 5
    assert [r["distance"] for r in few["connectors"]] == sorted(r["distance"] for r in few["connectors"])
    a, b = (r["id"] for r in json.loads(m.list_parts())["parts"][:2])
    two = json.loads(m.list_parts(part=f"{a}, {b}", joins=True))
    assert two["taken_as_ids"] == [a, b] and [r["id"] for r in two["parts"]] == [a, b]
    m.new_model("many")
    s = m._sess()
    for k in range(405):
        s.add("3005", 4, at=(20.0 * (k % 30), 0.0, 20.0 * (k // 30)))
    # every row by default now (round 27: three designers looped over the first 400 as the whole model); a page
    # asked for still says what it left out before its rows
    every_part = json.loads(m.list_parts())
    assert every_part["n"] == 405 and len(every_part["parts"]) == 405 and "more" not in every_part
    listed = json.loads(m.list_parts(limit=400))
    assert listed["n"] == 405 and len(listed["parts"]) == 400 and listed["more"] == 5 and listed["next_offset"] == 400
    assert list(listed).index("more") < list(listed).index("parts")


def test_place_on_grid_takes_a_rectangle_of_cells(tmp_path, monkeypatch):
    """A 2 x 3 tile over the cells asked for: the turn that makes its base take exactly that rectangle is
    found, instead of trying turn= to see which way round the part lies."""
    import json
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("tiles")
    json.loads(m.place_on_grid("3035", cell=[0, 0], level=0))
    a = json.loads(m.place_on_grid("26603", color="71", cell=[1, 0], to=[3, 1], level=1))
    b = json.loads(m.place_on_grid("26603", color="71", cell=[5, 4], to=[4, 2], level=1))      # corners either way round
    assert a["turn"] == 0 and a["occupies"] == [[1, 0], [3, 1]]
    assert b["turn"] == 90 and b["occupies"] == [[4, 2], [5, 4]]
    bad = json.loads(m.place_on_grid("26603", color="71", cell=[0, 5], to=[2, 7], level=1))
    assert "no turn of 26603 takes the cells" in bad["error"] and "3 x 3" in bad["error"]
    assert json.loads(m.check())["n_collisions"] == 0


def _tower_twice(m):
    """A 2x4 brick with a 2x2 on it as a submodel, placed twice: ids p3.p1, p3.p2, p4.p1, p4.p2."""
    import json
    m.new_model("dot")
    json.loads(m.add_part("3001", "Red", at=[0, 0, 0]))
    json.loads(m.add_part("3003", "Blue", at=[20, -24, 0]))
    top = json.loads(m.make_submodel(["p1", "p2"], "tower"))["id"]
    json.loads(m.duplicate([top], by=[0, 0, 80]))
    return [p["id"] for p in json.loads(m.list_parts(single=True))["parts"]]


def test_many_questions_about_one_state_cost_one_analysis():
    """A loop of inspect_part over the parts of a model (a thousand-part car: 270 seconds, several times a
    session) analyses the model once; a change makes it another model, and the answer follows it."""
    import json
    from brickcad import mcp_server as m
    m.open_model(str(Path(__file__).parent / "fixtures" / "dump_truck.mpd"))
    s = m._sess()
    ids = [p["id"] for p in json.loads(m.list_parts(single=True, limit=400))["parts"]]
    assert len(ids) > 100
    calls, real = [], s.an.check
    s.an.check = lambda *a, **k: (calls.append(k.get("subset")), real(*a, **k))[1]
    try:
        s._kept_for = None
        first = json.loads(m.inspect_part(ids[0]))
        for i in ids:
            json.loads(m.inspect_part(i))
        json.loads(m.check())
        # the first question looks at the part alone, the second makes the whole analysis, the rest read it
        assert len(calls) == 2 and calls[0] is not None and calls[1] is None, calls
        assert json.loads(m.inspect_part(ids[0])) == first                  # the same answer either way
        # an edit: the next answer is about the model as it is now
        a = json.loads(m.add_part("3001", "Red", at=first["at"]))["id"]
        hit = json.loads(m.inspect_part(ids[0]))["verdict"]["collisions"]
        assert any(a in (c["a"], c["b"]) for c in hit), hit
        s.undo()
        assert json.loads(m.inspect_part(ids[0]))["verdict"] == first["verdict"]
    finally:
        s.an.check = real


def test_list_parts_of_a_region():
    """What is where, in one call: single parts (those inside placed submodels by their dotted ids) with the
    box each takes up, by a box, by nearness, by part and colour - with what each is joined to."""
    import json
    from brickcad import mcp_server as m
    ids = _tower_twice(m)
    assert ids == ["p3.p1", "p3.p2", "p4.p1", "p4.p2"]
    top = json.loads(m.list_parts())                                        # unfiltered: as it was
    assert [p["part"] for p in top["parts"]] == ["tower.ldr", "tower.ldr"]
    box = json.loads(m.list_parts(box=[[-40, -60, 50], [40, 30, 110]], joins=True))
    assert [p["id"] for p in box["parts"]] == ["p4.p1", "p4.p2"]
    assert box["parts"][0]["low"] == [-40.0, -4.0, 60.0] and box["parts"][0]["high"] == [40.0, 24.0, 100.0]
    assert box["parts"][0]["what"] == "Brick 2 x 4" and box["parts"][0]["color"] == "Red"
    assert box["parts"][1]["joined"] == {"p4.p1": {"stud": 4}}
    assert box["they_take_up"] == dict(low=[-40.0, -28.0, 60.0], high=[40.0, 24.0, 100.0], levels=[-3.0, 3.5])
    near = json.loads(m.list_parts(near="p3.p2", within=45))
    assert [(p["id"], p["away"]) for p in near["parts"]] == [("p3.p1", 0.0), ("p4.p1", 40.0), ("p4.p2", 40.0)]
    assert [p["id"] for p in json.loads(m.list_parts(near=[20, -36, 0], within=10))["parts"]] == ["p3.p2"]
    assert [p["id"] for p in json.loads(m.list_parts(part="3003", color="Blue"))["parts"]] == ["p3.p2", "p4.p2"]
    assert [p["id"] for p in json.loads(m.list_parts(inside="p4"))["parts"]] == ["p4.p1", "p4.p2"]
    one = json.loads(m.list_parts(single=True, limit=1))
    assert one["n"] == 4 and one["more"] == 3 and len(one["parts"]) == 1
    assert "no part" in json.loads(m.list_parts(near="p99"))["error"]
    # the box agrees with inspect_part's
    b = json.loads(m.inspect_part("p4.p2"))["box"]
    assert (b["low"], b["high"]) == (box["parts"][1]["low"], box["parts"][1]["high"])


def test_parts_inside_a_placed_submodel_are_edited_by_their_dotted_ids():
    """ "p3.p2" (as check() and list_parts name a part inside a placed submodel) is taken by the editing tools:
    the change is made in the submodel, and the reply says that every copy of it changes."""
    import json
    import numpy as np
    from brickcad import mcp_server as m
    _tower_twice(m)
    s = m._sess()
    r = json.loads(m.recolour(["p3.p2"], "Green"))
    assert "error" not in r and "stands 2 times" in r["in_submodel"]["p3.p2"], r
    assert [p["color"] for p in json.loads(m.list_parts(part="3003"))["parts"]] == ["Green", "Green"]
    r = json.loads(m.recolour(["p3"], "Black"))                             # the placement: only colourless parts
    assert "nothing changes to the eye" in r["submodels"]["p3"], r
    r = json.loads(m.set_step(["p3.p2"], 2))
    assert s.find("p2", "tower.ldr").step == 2 and "in_submodel" in r
    # moved by a world offset, in a copy that stands turned: the world position follows the offset
    json.loads(m.move_part("p4", rot=[0, 0, 1, 0, 1, 0, -1, 0, 0]))
    before = np.array(json.loads(m.inspect_part("p4.p2"))["at"])
    r = json.loads(m.move_part("p4.p2", by=[0, -8, 0]))
    assert np.allclose(np.array(r["at"]) - before, [0, -8, 0]) and "in_submodel" in r, r
    assert np.allclose(json.loads(m.inspect_part("p3.p2"))["at"], [20, -32, 0])       # the other copy with it
    r = json.loads(m.snap_part("p3.p2"))
    assert r["moved_by"] == 8.0 and r["verdict"]["joined"] == {"p3.p1": {"stud": 4}}, r
    r = json.loads(m.duplicate(["p3.p2"], by=[0, -24, 0]))
    assert r["made"] == ["p3.p5"] and "in_submodel" in r, r
    assert len(json.loads(m.list_parts(part="3003"))["parts"]) == 4
    r = json.loads(m.mirror(["p3.p2"], axis="x"))                           # not done there: it says what to do
    assert "model='tower.ldr'" in r["error"] and "flatten_submodel('p3')" in r["error"], r
    r = json.loads(m.remove_part("p3.p5"))
    assert "stands 2 times" in r["in_submodel"]["p3.p5"]
    assert len(json.loads(m.list_parts(part="3003"))["parts"]) == 2
    assert "names a part, not a connector" in json.loads(m.beam_between("p3.p1", "p4.p1", place=False))["error"]


def test_faults_a_file_came_with_are_told_from_new_ones(tmp_path, monkeypatch):
    """An official set's file has faults of its own (shallow collisions, a part joined to nothing); an agent
    rebuilding it compared reviews by hand to see what it had broken. check() and review() tell the two apart:
    against the file as opened, or against the file the model is made from."""
    import json
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("came")
    json.loads(m.add_part("3001", "Red", at=[0, 0, 0]))
    json.loads(m.add_part("3001", "Red", at=[10, 0, 0]))                    # run into the first
    json.loads(m.add_part("3003", "Blue", at=[0, -200, 0]))                 # in the air
    c = json.loads(m.check())
    assert c["n_collisions"] == 1 and "compared_with" not in c              # a new model: nothing to compare with
    first = tmp_path / "first.mpd"
    json.loads(m.save_model(str(first)))
    h = json.loads(m.open_model(str(first)))["health"]
    assert h["collisions"] == 1 and h["new"] == {} and h["compared_with"] == "first.mpd as it was opened", h
    c = json.loads(m.check())
    assert c["new"] == dict(collisions=0, misaligned=0, stops_in_holes=0, loose_pieces=0), c
    assert c["already_there"]["collisions"] == 1 and c["already_there"]["loose_pieces"] == 2     # (two bricks apart)
    assert c["collisions"][0]["already_there"] is True and not c["ok"]
    rv = json.loads(m.review())
    # (every fault is still in must_fix - a file is not sound for having come with them - and told as old)
    assert not rv["ok"] and rv["since_the_file"]["new"] == {}, rv
    assert rv["since_the_file"]["already_there"] == dict(collisions=1, loose_pieces=2)
    col = [x for x in rv["must_fix"] if "collision" in x["what"]][0]
    assert col["what"] == "1 collisions (0 new, 1 the file had already)" and col["pairs"][0]["already_there"] is True
    assert [x for x in rv["must_fix"] if "joined to nothing" in x["what"]][0]["already_there"] == ["p1", "p2", "p3"]
    # a fault of the agent's own: listed first, and alone under must_fix
    a = json.loads(m.add_part("3003", "Blue", at=[200, 0, 0]))["id"]
    b = json.loads(m.add_part("3003", "Blue", at=[210, 0, 0]))["id"]
    c = json.loads(m.check())
    assert c["new"]["collisions"] == 1 and c["already_there"]["collisions"] == 1, c
    assert {c["collisions"][0]["a"], c["collisions"][0]["b"]} == {a, b} and "already_there" not in c["collisions"][0]
    rv = json.loads(m.review())
    col = [x for x in rv["must_fix"] if "collision" in x["what"]][0]
    assert col["what"] == "2 collisions (1 new, 1 the file had already)" and "already_there" not in col["pairs"][0]
    assert rv["since_the_file"]["new"] == dict(collisions=1, loose_pieces=2)
    # the same two parts standing to each other as the file's faulty pair, elsewhere: the file's fault again
    json.loads(m.add_part("3001", "Red", at=[0, 0, 300]))
    json.loads(m.add_part("3001", "Red", at=[10, 0, 300]))
    c = json.loads(m.check())
    assert c["new"]["collisions"] == 1 and c["already_there"]["collisions"] == 2, c
    # a later session opens its own save: against that, nothing is new - against the first file, it is
    second = tmp_path / "second.mpd"
    json.loads(m.save_model(str(second)))
    assert json.loads(m.open_model(str(second)))["health"]["new"] == {}
    h = json.loads(m.open_model(str(second), made_from=str(first)))["health"]
    assert h["compared_with"] == "first.mpd" and h["new"]["collisions"] == 1, h
    assert "no file" in json.loads(m.open_model(str(second), made_from=str(tmp_path / "none.mpd")))["error"]


def test_a_rectangle_of_cells_and_the_way_round(tmp_path, monkeypatch):
    """A window frame over four cells lies on them either way round - its glass to the street or to the room.
    With to= the first way was taken and turn= and face= were passed over: a shop front with its glass
    inside, a tram's windscreen backwards. They pick the way; the reply names the other one."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("t")
    m.place_on_grid("3020", "Tan", cell=[0, 0], level=0)
    kw = dict(cell=[0, 0], to=[3, 0], level=1, dry_run=True)
    d = json.loads(m.place_on_grid("60596", "White", **kw))
    assert d["turn"] == 0 and d["faces"]["glass_or_door_side"] == "+z"
    assert [w["turn"] for w in d["other_ways"]["ways"]] == [180]
    d = json.loads(m.place_on_grid("60596", "White", face="-z", **kw))
    assert d["turn"] == 180 and d["faces"]["glass_or_door_side"] == "-z"
    d = json.loads(m.place_on_grid("60596", "White", turn=180, **kw))
    assert d["turn"] == 180
    # a plain brick lies the same both ways round: nothing to choose
    d = json.loads(m.place_on_grid("3001", "Red", cell=[0, 0], to=[3, 1], level=1, dry_run=True))
    assert d["turn"] == 0 and "other_ways" not in d


def test_the_glass_of_a_tall_window_sits_in_its_frame(tmp_path, monkeypatch):
    """The glass 57895 of the 1 x 4 x 6 frame had no seat of its own: its corner pegs were read as a door's
    hinge fingers, half an LDU off the frame's, and a shop window was "misaligned" whichever seat was taken.
    It stands where the official models have it: at (0, 4, 5) in the frame 60596."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("t")
    m.place_on_grid("3020", "Tan", cell=[0, 0], level=0)
    f = json.loads(m.place_on_grid("60596", "White", cell=[0, 0], to=[3, 0], level=1))
    a = json.loads(m.attach("57895", "Trans_Clear", onto=[f["id"]]))
    assert a["verdict"]["ok"] and a["verdict"]["joined"] == {f["id"]: {"fixed": 1}}
    assert a["at"] == [40.0, -148.0, 15.0]          # the frame stands at (40, -152, 10)
    c = json.loads(m.check())
    assert c["ok"] and c["n_collisions"] == 0 and c["pieces"] == 1


def test_a_minifig_comes_with_its_verdict(tmp_path, monkeypatch):
    """minifig() promised one verdict for the whole figure and gave it under other names: read where every
    other placing tool has it, it was None."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("t")
    m.place_on_grid("3020", "Tan", cell=[0, 0], level=0)
    d = json.loads(m.minifig(cell=[0, 0], level=1))
    assert d["verdict"] == {"joined": {"p1": {"stud": 2}}, "collisions": [], "ok": True}
    away = json.loads(m.minifig(at=[400, -100, 0]))
    assert away["verdict"]["ok"] is False and "warning" in away
    assert "its feet are not on two studs" in away["verdict"]["why"]        # (said where "ok" is read)


def test_cells_and_a_side_give_the_slope_that_looks_that_way(tmp_path, monkeypatch):
    """A 2 x 4 roof slope over four cells by two, to look toward +z: of the two turns that take the cells one
    has the slope's face toward +z, the other its tall, closed back. With to= any side that pointed the way
    asked was taken, in the order the turns were tried - the back, and the slope looked the wrong way (a roof
    whose next course sat on nothing; the designer dry-ran all four turns instead). face= goes by the slope's
    face here as it does without to=. turn=0 with to= is the part unturned, not "no turn given"; and a side
    that no fitting turn can point that way is said, not passed over."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("roof")
    J = lambda **k: json.loads(m.place_on_grid("3037", "Red", level=1, dry_run=True, **k))
    for face, turn in (("+z", 180), ("-z", 0)):
        r = J(cell=[2, 2], to=[5, 3], face=face)
        assert r["turn"] == turn and r["faces"]["slope_looks_toward"] == face and "face_note" not in r
    for face, turn in (("+x", 270), ("-x", 90)):
        r = J(cell=[2, 2], to=[3, 5], face=face)
        assert r["turn"] == turn and r["faces"]["slope_looks_toward"] == face
    assert J(cell=[2, 2], to=[5, 3], turn=0)["turn"] == 0 and J(cell=[2, 2], to=[5, 3], turn=180)["turn"] == 180
    assert J(cell=[2, 2], to=[5, 3], face="+z", turn=0)["faces"]["slope_looks_toward"] == "-z"   # (turn= is kept)
    r = J(cell=[2, 2], to=[5, 3], face="+x")
    assert "slope's face" in r["face_note"] and r["faces"]["slope_looks_toward"] == "-z"
    assert J(cell=[2, 2])["occupies"] == [[2, 2], [5, 3]] and J(cell=[2, 2], face="+x")["turn"] == 270


def test_the_list_of_parts_goes_on_and_knows_a_submodel_by_its_name(tmp_path, monkeypatch):
    """list_parts stopped at its limit with nothing to ask for the rest, a submodel's name found nothing (no
    single part is called "car.ldr") and the rows of single parts had no step."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("t")
    m.new_submodel("car")
    inner = [json.loads(m.add_part("3001", "Red", [0, -24 * i, 0], model="car"))["id"] for i in range(3)]
    for i in range(5):
        m.add_part("3020", "Tan", [200 + 100 * i, 0, 0], step=2)
    car = json.loads(m.add_part("car.ldr", "Red", [0, 0, 300], step=3))["id"]
    d = json.loads(m.list_parts(part="car.ldr"))
    assert d["n"] == 3 and d["placed_as"] == {"car.ldr": [car]}
    # the place itself, before the parts inside: its id moves the whole car
    row = d["placements"]["rows"][0]
    assert row["id"] == car and row["part"] == "car.ldr" and row["parts"] == 3 and row["step"] == 3
    assert row["at"] == [0.0, 0.0, 300.0] and list(d).index("placements") < list(d).index("parts")
    # and the first row of `parts` too (a designer took that first row for the vehicle)
    assert d["parts"][0]["id"] == car and d["parts"][0]["placed_submodel"] is True
    assert [r["id"] for r in d["parts"][1:]] == [f"{car}.{i}" for i in inner]
    assert not any(r.get("placed_submodel") for r in d["parts"][1:])
    assert {r["step"] for r in d["parts"]} == {3}
    d = json.loads(m.list_parts(single=True, limit=3))
    assert d["n"] == 8 and len(d["parts"]) == 3 and d["more"] == 5 and d["next_offset"] == 3
    rest = json.loads(m.list_parts(single=True, limit=3, offset=6))
    assert rest["offset"] == 6 and len(rest["parts"]) == 2 and "more" not in rest
    assert "unknown part" in json.loads(m.list_parts(part="nosuchpart"))["error"]


def test_a_gear_put_near_a_point_where_its_shaft_is_taken_is_said():
    """attach(near=) slides a part along its shaft as near the point as it goes. Where the shaft is taken at
    that place - by what is on it already - the part ends somewhere else along it, and the reply said nothing
    of how far: "I expected the part at that point. It landed at the axle end" (a super car's designer, who
    then placed every gear with slide_to=). The reply warns, with the distance and the free stretches."""
    import json
    from pathlib import Path
    from brickcad import mcp_server as m
    m.open_model(str(Path(__file__).parent / "fixtures" / "supercar_chassis.mpd"))
    a = json.loads(m.attach("32270", onto=["p106"], near=[0, -49.6, 215.0], within=12))
    assert a["at"] == [0.0, -49.54, 139.82]
    assert a["warning"].startswith("it stands 75.2 LDU along its shaft from near= (at offset -30; near= is at offset 45.2")
    assert "[[-70.0, -30.0]]" in a["warning"]
    m.undo()
    # where the shaft is free at the point, nothing is said
    a = json.loads(m.attach("32270", onto=["p106"], near=[0, -49.6, 120.0], within=12))
    assert a["at"][2] == pytest.approx(119.82, abs=0.3) and "warning" not in a


def test_connectors_by_id_and_a_connector_made_for_one_kind_of_part(tmp_path, monkeypatch):
    """connectors(id="p1") was a TypeError (every other tool that takes a placed part calls it `id`); its rows
    named a connector "c3" where to= and open_connectors() say "p1:c3"; and a straight beam lists a "peg
    (craneArmW20)" at its middle - the beam itself, sliding in a crane arm section - that reads like something
    to attach to."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("t")
    beam = json.loads(m.add_part("32524", "Red", at=[0, 0, 0]))["id"]
    by_id = json.loads(m.connectors(id=beam, detail=True))
    assert by_id == json.loads(m.connectors(beam, detail=True)) and by_id["n"] == 8
    rows = {r["name"]: r for r in by_id["connectors"]}
    assert all(r["id"] == f"{beam}:{n}" for n, r in rows.items())
    peg = [r for r in rows.values() if r["what"].startswith("peg (")]
    assert len(peg) == 1 and "nothing else goes on it" in peg[0]["only_with"]
    assert all("only_with" not in r for r in rows.values() if "hole" in r["what"])
    assert "id" in json.loads(m.attach("2780", "Black", to=[rows["c4"]["id"]]))            # a row's id goes straight into to=
    near = json.loads(m.connectors(beam, near=[0, 0, 0]))["connectors"]
    assert near[0]["distance"] == 0.0 and near[0]["id"].startswith(beam + ":")
    lines = json.loads(m.connectors(beam))["connectors"]
    assert sum("for the one kind of part it is made for only" in x for x in lines) == 1
    of_type = json.loads(m.connectors("32524", detail=True))["connectors"]
    assert all(r["id"] == r["name"] for r in of_type)                                      # a part type's: its own name
    assert "which part" in json.loads(m.connectors())["error"]


def test_a_shaft_kept_to_the_hole_named(tmp_path, monkeypatch):
    """An axle pin asked into one hole of a beam goes on into the beam behind it - the seat with most joints -
    and no end is left for what was to go on it (four exhaust tips on a car's rear lip). only=True was for onto=
    alone, and did not hold where the part slides: the seat was kept for the joints it had as listed and then
    stood in the middle of both holes. With to= it now means the parts those connectors belong to, pose by
    pose along the hole; the reply says `also_into` when a seat took in a part nobody named."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    J = json.loads
    m.new_model("t")
    a = J(m.add_part("32524", "Black", at=[0, 0, 0]))["id"]           # the beam along z, its holes along y
    b = J(m.add_part("32524", "Red", at=[0, 20, 0]))["id"]            # the beam behind it
    hole = f"{a}:c4"
    r = J(m.attach("43093", "Blue", to=[hole]))
    assert set(r["verdict"]["joined"]) == {a, b} and r["also_into"] == [b]
    m.undo()
    ss = J(m.seats("43093", to=[hole], only=True))["seats"]
    assert [(x["kinds"], x["to"]) for x in ss] == [({"pin": 1}, [a]), ({"axle": 1}, [a])]     # the end that grips first
    r = J(m.attach("43093", "Blue", to=[hole], only=True))
    assert r["verdict"]["joined"] == {a: {"pin": 1}} and "also_into" not in r
    assert r["seat"]["ends"] == {"pin end": [0.0, 10.0, 0.0], "axle end": [0.0, -30.0, 0.0]}  # the axle end out in front
    assert J(m.check())["collisions"] == []
    m.undo()
    r = J(m.attach("43093", "Blue", onto=[a], only=True, near=[0, 0, 0], within=5))
    assert set(r["verdict"]["joined"]) == {a}                          # (it joined the beam behind as well)
    m.undo()
    r = J(m.attach("43093", "Blue", to=[hole, f"{b}:c4"], only=True))
    assert set(r["verdict"]["joined"]) == {a, b} and "also_into" not in r
    m.undo()
    r = J(m.attach("2780", "Blue", to=[hole]))                         # a pin through both: what is usually wanted
    assert r["verdict"]["joined"] == {a: {"pin": 1}, b: {"pin": 1}} and r["also_into"] == [b]
    m.undo()
    r = J(m.attach("2780", "Blue", to=[hole], only=True))
    assert r["verdict"]["joined"] == {a: {"pin": 1}} and r["at"] == [0.0, -10.0, 0.0]


def test_no_seat_at_an_axle_hole_says_it_is_one(tmp_path, monkeypatch):
    """A pin asked for at a place where the part named has an axle hole: "only 0 seats", and why - "no connector
    of the part fits a target connector" - left the builder of an excavator to find out from
    connectors(detail=True), eight calls over, that the hole of the cross block there is an axle hole. The
    reply now names what stands at near=."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    J = json.loads
    m.new_model("t")
    a = J(m.add_part("32524", at=[0, 0, 0]))["id"]
    s = J(m.seats("42003", onto=[a], limit=200, holes=True))
    k = next(x["seat"] for x in s["seats"] if any(p.startswith("c2->") for p in x["pairs"]))
    b = J(m.attach("42003", onto=[a], holes=True, seat=k))["id"]       # its axle hole in line with a hole of the beam
    hole = next(c for c in J(m.connectors(b, detail=True))["connectors"] if c["name"] == "c2")
    assert hole["what"] == "axle hole"
    r = J(m.attach("2780", onto=[a, b], near=hole["at"], within=8))
    assert f"at near= there is {b}:c2 (axle hole)" in r["why"] and "a round pin does not go in" in r["why"]
    assert r["error"] == "only 0 seats: " + r["why"]                    # (the reason where `error` alone is printed)
    r = J(m.attach("43093", onto=[a, b], near=hole["at"], within=8))    # the axle pin does go: axle end in the block
    assert r["verdict"]["joined"] == {a: {"pin": 1}, b: {"axle": 1}}


def test_a_part_drawn_twice_in_one_place_is_named(tmp_path, monkeypatch):
    """A build script run again on a saved stage draws its parts a second time where they are. The two
    collide - and in a model opened from the file that has them, that collision is one the file had already:
    a designer who filtered those out kept sixteen axles twice. check() names them apart from any collision."""
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    J = json.loads
    m.new_model("t")
    a = J(m.add_part("32524", at=[0, 0, 0]))["id"]
    b = J(m.add_part("32524", at=[0, -20, 0]))["id"]
    assert "drawn_twice" not in J(m.check())
    c = J(m.add_part("32524", "Red", at=[0, 0, 0]))["id"]                # the first again, in another colour
    assert J(m.check())["drawn_twice"] == [dict(part="32524", ids=[a, c], at=[0.0, 0.0, 0.0],
                                                how="the same part in the same place: remove_part() all but one")]
    f = tmp_path / "twice.ldr"
    m.save_model(str(f))
    m.open_model(str(f))                                                 # ... and after it was saved and opened
    r = J(m.check())
    assert [x["ids"] for x in r["drawn_twice"]] == [[a, c]] and b not in r["drawn_twice"][0]["ids"]
    m.remove_part(c)
    assert "drawn_twice" not in J(m.check())


@pytest.fixture
def mm(tmp_path, monkeypatch):
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("t")
    return m


def test_swap_many_parts_at_once_and_turn_side_studs_to_face(mm):
    """A modular's designer swapped thirty bricks for side-stud bricks one call each, then turned each by hand
    to face the street."""
    m, J = mm, json.loads
    J(m.place_on_grid("3958", "Green", cell=[0, 0], level=0))
    two = [J(m.place_on_grid("3004", "Tan", cell=[2 * k, 2], to=[2 * k + 1, 2], level=1))["id"] for k in range(2)]
    rev0 = J(m.list_parts())["rev"]
    r = J(m.swap_part(two, "11211", face="-z"))
    assert r["swapped"] == 2 and r["ids"] == two and r["verdict"]["ok"] and r["rev"] == rev0 + 1     # one change
    s = m._sess()
    for i in two:
        side = [c["axis"] for c in s.connectors(i) if c["what"] == "stud" and abs(c["axis"][1]) < 0.3]
        assert side and all(round(a[2]) == -1 for a in side)
    r = J(m.swap_part(two[0], "11211", face="+x"))                    # a 1 x 2 cannot turn a quarter in its place
    assert r.get("not_turned")
    one = J(m.place_on_grid("3005", "Tan", cell=[0, 4], level=1))["id"]
    r = J(m.swap_part(one, "87087", face="+x"))
    assert r["verdict"]["ok"] and [round(c["axis"][0]) for c in s.connectors(one)
                                   if c["what"] == "stud" and abs(c["axis"][1]) < 0.3] == [1]


def test_list_parts_rows_say_their_levels_and_boxes(mm):
    """`at` is a brick's top face: designers read it as its bottom. Rows without a filter had no box at all."""
    m, J = mm, json.loads
    J(m.place_on_grid("3958", "Green", cell=[0, 0], level=0))
    b = J(m.place_on_grid("3001", "Red", cell=[1, 1], level=4))["id"]
    plain = {x["id"]: x for x in J(m.list_parts())["parts"]}
    asked = J(m.list_parts(part=b))["parts"][0]
    assert asked["levels"] == plain[b]["levels"] == [4.0, 7.5]
    assert plain[b]["low"] == asked["low"] and plain[b]["high"] == asked["high"]
    m.new_submodel("car")
    J(m.add_part("3001", "Red", [0, 0, 0], model="car"))
    J(m.add_part("3001", "Red", [0, -24, 0], model="car"))
    car = J(m.add_part("car.ldr", "Red", [200, -100, 0]))["id"]
    whole = J(m.list_parts())
    row = {x["id"]: x for x in whole["parts"]}[car]
    assert row["high"][1] - row["low"][1] == pytest.approx(52.0, abs=0.2)      # both bricks, studs on top
    # (the box of all of them, as a filtered list says it: a campus block's builder looked for it - round 35)
    up = whole["they_take_up"]
    assert up["low"][0] == pytest.approx(-0.0, abs=0.2) and up["high"][0] == pytest.approx(240.0, abs=0.2)
    assert up["levels"][0] == pytest.approx(0.0, abs=0.01) and up["low"][1] == row["low"][1]


def test_a_rider_sits_on_a_bicycles_one_stud(mm):
    """minifig(seat=) on a bicycle said "1 stud on top: a sitting figure's legs go on two side by side": a
    rider sits on one stud by one leg's hole, half a stud aside, as in the sets."""
    m, J = mm, json.loads
    J(m.place_on_grid("3958", "Dark_Bluish_Grey", cell=[0, 0], level=0))
    b = J(m.place_on_grid("4719c01", "Red", cell=[2, 2], level=1))["id"]
    r = J(m.minifig(seat=b, torso="Blue"))
    assert "error" not in r and r["verdict"]["joined"] == {b: {"stud": 1}} and not r["verdict"]["collisions"]


def test_a_figure_sits_on_a_round_1x1_plate(mm):
    """A stool's seat, a 1 x 1 round plate: "has no stud on top" - its stud is drawn by LDraw's snapping data as
    the top of the plate's own round body. Two designers gave up the stools."""
    m, J = mm, json.loads
    J(m.place_on_grid("3958", "Dark_Bluish_Grey", cell=[0, 0], level=0))
    b = J(m.place_on_grid("3005", "Black", cell=[2, 2], level=1))["id"]
    rp = J(m.place_on_grid("4073", "Red", cell=[2, 2], level=4))["id"]
    r = J(m.minifig(seat=rp, torso="Blue"))
    assert "error" not in r and rp in r["verdict"]["joined"] and not r["verdict"]["collisions"]
    assert b != rp


def test_a_cone_goes_on_a_round_plates_open_stud_and_no_id_is_no_part(mm):
    m, J = mm, json.loads
    J(m.place_on_grid("3958", "Green", cell=[0, 0], level=0))
    rp = J(m.place_on_grid("4073", "Gold", cell=[2, 2], level=1))["id"]
    c = J(m.place_on_grid("4589", "Gold", cell=[0, 0], level=0, on=rp))
    assert "error" not in c and rp in c["verdict"]["joined"]
    n = len(J(m.list_parts())["parts"])
    e = J(m.place_on_grid("3005", "Red", cell=[0, 0], level=1, on=None))
    assert "on=None" in e["error"] and len(J(m.list_parts())["parts"]) == n


def test_remove_many_parts_or_a_whole_figure_at_once(mm):
    m, J = mm, json.loads
    J(m.place_on_grid("3958", "Green", cell=[0, 0], level=0))
    f = J(m.minifig(cell=[1, 1], level=1))
    rev0 = J(m.list_parts())["rev"]
    r = J(m.remove_part(f["ids"]))                                      # the dict minifig() gave
    assert r["n"] == len(f["ids"]) and r["rev"] == rev0 + 1 and len(J(m.list_parts())["parts"]) == 1
    a, b = (J(m.place_on_grid("3005", "Red", cell=[k, 4], level=1))["id"] for k in (0, 2))
    r = J(m.remove_part(f"{a},{b},p999"))
    assert sorted(r["removed"]) == sorted([a, b]) and r["not_found"] == ["p999"]


def test_seats_say_which_way_the_part_would_point(mm):
    """A claw hung below an eave, a dish sat bowl up, a bracket's plate went down into a table: nothing said
    which way each would point until it was placed."""
    m, J = mm, json.loads
    p = J(m.add_part("3020", "Red", [0, 0, 0]))["id"]
    r = J(m.seats("3020", "Blue", onto=[p]))
    above = [x for x in r["seats"] if x["box"] == [[x["at"][0] - 40, -12.0, -20.0 + x["at"][2]],
                                                   [x["at"][0] + 40, 0.0, 20.0 + x["at"][2]]]]
    below = [x for x in r["seats"] if x["box"][0][1] == 4.0 and x["box"][1][1] == 16.0]     # hung under it
    assert above and below and all(x["its_top_faces"] == "up" for x in above + below)


def test_a_pose_puts_back_only_what_the_poses_move(mm):
    """A leaf turned after two poses were kept: each pose would have turned it back."""
    m, J = mm, json.loads
    a = J(m.add_part("3001", "Red", [0, 0, 0]))["id"]
    b = J(m.add_part("3001", "Blue", [200, 0, 0]))["id"]
    J(m.keep_pose("closed"))
    J(m.move_part(b, by=[0, 0, 40]))
    J(m.keep_pose("open"))
    J(m.move_part(a, by=[20, 0, 0]))                                   # by hand, after both
    r = J(m.show_pose("closed"))
    assert r["moved"] == 1 and r["left_as_they_are_now"]["parts"] == [a]
    at = {x["id"]: x["at"] for x in J(m.list_parts())["parts"]}
    assert at[a] == [20.0, 0.0, 0.0] and at[b] == [200.0, 0.0, 0.0]
    assert [x["parts_that_stand_elsewhere_now"] for x in J(m.show_pose())["poses"]] == [0, 1]


def test_a_figures_never_made_colours_come_first_in_its_reply(mm):
    """Two designers printed the first few hundred characters of minifig()'s reply: the colours no set had came
    at its end, and both wrote that such colours were taken in silence."""
    m, J = mm, json.loads
    J(m.place_on_grid("3958", "Green", cell=[0, 0], level=0))
    r = m.minifig(cell=[2, 2], level=1, torso="Sand_Green", legs="Dark_Orange")
    assert list(json.loads(r))[:2] == ["never_made_in", "ids"]          # (first in every reply since round 30)


def test_a_part_with_something_over_its_studs_says_its_true_top(mm):
    """6157's wheel pins stand 4 LDU over its studs: top_level said 2.5 for a plate whose face is at 3, and the
    brick put there went 4 LDU into it. Set on one stud by its middle hole, its studs are half a stud aside."""
    m, J = mm, json.loads
    J(m.place_on_grid("3958", "Green", cell=[0, 0], level=0))
    r = J(m.place_on_grid("6157", "Black", cell=[1, 1], level=1))
    assert r["top_level"] == 2.0 and r["its_studs_off_the_grid"]["by_ldu"] == [10.0, 10.0]
    face_y = -8.0 * r["top_level"]
    s = m._sess()
    tops = [c["at"][1] + c["length"] / 2 for c in s.connectors(r["id"]) if c["what"] == "stud" and c["axis"][1] < -0.9]
    assert tops and all(abs(y - face_y) < 0.05 for y in tops)
    for p_ in ("3001", "3020", "3070b", "4073", "2412b", "3062b", "4589"):     # the rest as before
        m.new_model("u")
        J(m.place_on_grid("3958", "Green", cell=[0, 0], level=0))
        q = J(m.place_on_grid(p_, "Red", cell=[2, 2], level=1))
        assert q["top_level"] == (4.0 if p_ in ("3001", "3062b", "4589") else 2.0) and "its_studs_off_the_grid" not in q


def test_a_towball_socket_goes_on_by_the_ball(mm):
    """attach() stacked a towball socket plate on the towball plate by four studs; the ball seat was in no list
    without using= - a farm's trailer was placed by hand, half a stud off, to join."""
    m, J = mm, json.loads
    tb = J(m.add_part("3731", "Black", [0, 0, 0]))["id"]
    s = J(m.seats("3730", "Black", onto=[tb]))
    assert s["seats"][0]["kinds"] == {"ball": 1} and "ball_joint" in s and s["seats"][1]["kinds"] == {"stud": 4}
    r = J(m.attach("3730", "Black", onto=[tb]))
    assert r["verdict"]["joined"] == {tb: {"ball": 1}} and r["at"] == [0.0, 0.0, -70.0]       # 3.5 studs out
    p = J(m.add_part("3020", "Red", [0, -200, 0]))["id"]
    plain = J(m.attach("3020", "Blue", onto=[p]))
    assert "ball_joint" not in plain


def test_to_takes_parts_as_onto_does_and_a_string_as_a_list(mm):
    """attach(beam, to=[pin_top, pin_seat], to_all=True) - parts named where connectors go - fell over in an
    unpacking error (a treehouse's swing); to="p3:c2" was read one letter at a time."""
    m, J = mm, json.loads
    J(m.place_on_grid("3958", "Dark_Bluish_Grey", cell=[0, 0], level=0))                  # a 6 x 6 plate
    a = J(m.place_on_grid("3005", "Red", cell=[0, 0], level=1))["id"]
    b = J(m.place_on_grid("3005", "Red", cell=[1, 0], level=1))["id"]
    by_parts = J(m.seats("3022", "Blue", to=[a, b], to_all=True))
    by_onto = J(m.seats("3022", "Blue", onto=[a, b], to_all=True))
    assert by_parts["n"] == by_onto["n"] > 0 and "every one" in by_parts["to_were_parts"]
    assert [x["at"] for x in by_parts["seats"]] == [x["at"] for x in by_onto["seats"]]
    assert all(set(x["to"]) >= {a, b} for x in by_parts["seats"])                       # on both bricks
    r = J(m.attach("3022", "Blue", to=[a, b], to_all=True))
    assert set(r["verdict"]["joined"]) >= {a, b} and "to_were_parts" in r
    mixed = J(m.seats("3022", "Blue", to=[a, f"{b}:c0"]))
    assert "names connectors" in mixed["error"] and "onto=" in mixed["error"]
    with pytest.raises(ValueError, match="names connectors"):
        m._sess().seats("3022", to=[a])
    m.undo()
    one = J(m.seats("3005", "Blue", to=f"{a}:c1"))                                       # a string: its stud
    assert one["n"] > 0 and all(x["to"] == [a] for x in one["seats"])


def test_lift_off_takes_a_plain_string(mm):
    """lift_off("p673") read the id one letter at a time and failed."""
    m, J = mm, json.loads
    J(m.place_on_grid("3958", "Dark_Bluish_Grey", cell=[0, 0], level=0))
    roof = J(m.place_on_grid("3001", "Red", cell=[0, 0], level=1))["id"]
    assert J(m.lift_off(roof)) == J(m.lift_off([roof])) and "error" not in J(m.lift_off(roof))


def test_duplicate_and_mirror_say_the_copies_ids(mm):
    """duplicate's copies were under `made` alone: a designer looked for `ids` and found the copies by box."""
    m, J = mm, json.loads
    J(m.place_on_grid("3958", "Dark_Bluish_Grey", cell=[0, 0], level=0))
    b = J(m.place_on_grid("3001", "Red", cell=[0, 0], level=1))["id"]
    d = J(m.duplicate([b], by=[0, 0, 40], times=2))
    assert d["ids"] == d["made"] and len(d["ids"]) == 2
    rows = {r_["id"] for r_ in J(m.list_parts())["parts"]}
    assert set(d["ids"]) <= rows
    mi = J(m.mirror([b], axis="x", at=60.0))
    assert mi["ids"] == mi["made"] and len(mi["ids"]) == 1


def test_plan_steps_lists_what_stays_hidden_with_its_count(mm, monkeypatch):
    """`still_hidden` was a dict {parts, what}: a designer took its length - 2 - for the parts still hidden."""
    m, J = mm, json.loads
    J(m.place_on_grid("3958", "Dark_Bluish_Grey", cell=[0, 0], level=0))
    b = J(m.place_on_grid("3001", "Red", cell=[0, 0], level=1))["id"]
    rows = [dict(part=b, step=2), dict(part="p9", step=3, model="roof.ldr")]
    monkeypatch.setattr(m, "_bring_forward_all", lambda s, model, max_parts=None: dict(brought_forward=[],
                                                                                        still_hidden=rows))
    r = J(m.plan_steps(max_parts=8))
    assert r["still_hidden"] == rows and r["n_still_hidden"] == 2 and "views=" in r["still_hidden_what"]


def test_plan_steps_keeps_to_max_parts_after_moving_parts_later(mm):
    """the street block's car: plan_steps(keep_steps=False, max_parts=12) moved its two mudguards from step 1 into
    the step of the plate that locks them, a full step - 14 parts. That step is cut again now, where it can
    still be built with nothing in the air (round 32)."""
    m, J = mm, json.loads
    m.open_model(str(Path(__file__).parent / "fixtures" / "car_mudguards_moved_later.mpd"))
    r = J(m.plan_steps(keep_steps=False, max_parts=12))
    assert r.get("moved_later") and r["cut_again"][0]["cut_into"] == [12, 2]
    sizes = collections.Counter(p["step"] for p in J(m.list_parts())["parts"])
    assert max(sizes.values()) <= 12 and "biggest_step" not in r
    assert J(m.assembly_check())["in_that_order"] is True


def test_plan_steps_brings_a_hidden_figure_forward_whole(mm):
    """a figure put in a kiosk after its roof: plan_steps brought its legs forward to the page of the floor, and
    its torso and head stayed under the roof, hidden (round 32's town square). The figure goes whole."""
    m, J = mm, json.loads
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    J(m.place_on_grid("3958", "Tan", cell=[10, 10], level=0, step=1))
    J(m.wall("Red", [[10, 10], [15, 15]], level=1, courses=6, step=2))           # a room: four walls ...
    J(m.place_on_grid("3958", "Blue", cell=[10, 10], level=19, step=4))         # ... and its roof
    f = J(m.minifig(cell=[12, 12], level=1, face=0, torso="Red", legs="Blue", headgear="3901", step=5))
    J(m.plan_steps(max_parts=10))
    steps = {p["id"]: p["step"] for p in J(m.list_parts())["parts"]}
    fig = {steps[v] for v in f["ids"].values()}
    assert len(fig) == 1 and fig.pop() < max(steps.values())             # in one step, before the roof


def test_plan_steps_settles_where_a_hidden_part_has_no_better_page(mm):
    """A gelato shop's roof: a figure's arm and hand, hidden on their page, were "brought forward" to step 72 from
    step 72 - put half a step before their own, alone there, and numbered anew the same - by every plan_steps(),
    so the merged seaside town's file never settled (round 34's merge). A part with the same parts in its step
    and before it as it had was not moved: it is said to be still hidden, and nothing changes."""
    m, J = mm, json.loads
    src = Path(__file__).resolve().parent / "fixtures" / "seaside_block_F.mpd"
    J(m.open_model(str(src)))
    for _ in range(2):
        r = J(m.plan_steps(model="f_roof.ldr"))
        assert not r.get("changed") and not r.get("brought_forward"), r
        assert "p2605" in {x["part"] for x in r["still_hidden"]}


def test_a_figure_brought_forward_is_not_cut_by_the_steps_of_max_parts(mm):
    """Brought forward whole, a figure's ten parts were then cut into steps of six: an arm in one step and its hand
    in the next, and of two figures brought forward together a leg in the step after its hips - assembly_check()
    then said the plan_steps() just made was not in order (a city centre's site planner, round 33). A piece that
    goes in whole stays in one step."""
    m, J = mm, json.loads
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    J(m.place_on_grid("3958", "Tan", cell=[10, 10], level=0, step=1))
    J(m.wall("Red", [[10, 10], [15, 15]], level=1, courses=6, step=2))
    J(m.place_on_grid("3958", "Blue", cell=[10, 10], level=19, step=4))
    f = J(m.minifig(cell=[12, 12], level=1, face=0, torso="Red", legs="Blue", headgear="3901", step=5))
    r = J(m.plan_steps())                                                 # (six parts to a step)
    assert {x["part"] for x in r["brought_forward"]} >= set(f["ids"].values())
    steps = {p["id"]: p["step"] for p in J(m.list_parts())["parts"]}
    assert len({steps[v] for v in f["ids"].values()}) == 1
    assert J(m.assembly_check())["in_that_order"]


def test_a_bar_attached_onto_the_top_of_a_column_of_round_bricks_stays_in_that_brick(mm):
    """a bar attached onto the top round brick of a column slid on down the hollow into every brick under it, and
    stood 12 LDU out of the top - no room for the sign (round 32's street block). It goes into the brick named."""
    m, J = mm, json.loads
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    ids = [J(m.place_on_grid("3062b", "Black", cell=[4, 4], level=lv))["id"] for lv in (0, 3, 6)]
    r = J(m.attach("30374", "Black", onto=[ids[-1]]))
    assert r["verdict"]["joined"] == {ids[-1]: {"bar": 1}} and r["verdict"]["collisions"] == []
    assert r["kept_to_the_parts_named"]["would_have_gone_into"] == ids[:2] and "also_into" not in r
    top = min(c["at"][1] - c["length"] / 2 for c in m._sess().connectors(r["id"], None) if c["what"] == "bar")
    assert top <= -76.0 - 40.0                                   # 40 LDU and more out of the column's top stud


def test_attach_has_a_dry_run(mm):
    """attach(dry_run=True) was a TypeError - the other placing tools have one (round 32's rail depot placed,
    checked and undid by hand)."""
    m, J = mm, json.loads
    p = J(m.place_on_grid("3958", "72", cell=[0, 0], level=0))["id"]
    n0 = len(J(m.list_parts())["parts"])
    d = J(m.attach("3001", "Red", onto=[p], dry_run=True))
    assert d["dry_run"].startswith("nothing was placed") and d["verdict"]["joined"] == {p: {"stud": 8}}
    assert len(J(m.list_parts())["parts"]) == n0 and not m._sess()._redo
    r = J(m.attach("3001", "Red", onto=[p]))
    assert r["id"] == d["id"] and r["at"] == d["at"]


def test_list_parts_rows_say_how_a_part_is_turned(mm):
    """which stall a turntable's deck faced was read off a plate's box: the rows had no turn (round 32's rail
    depot). A row says the turn about the upright as place_on_grid's turn= has it, or the rotation."""
    m, J = mm, json.loads
    J(m.place_on_grid("3958", "72", cell=[0, 0], level=0))
    ids = [J(m.place_on_grid("3001", "Red", cell=[0, t // 45], level=1, turn=t))["id"] for t in (90, 180, 270)]
    side = J(m.add_part("3001", "Blue", at=[300, -50, 0], rot=[1, 0, 0, 0, 0, -1, 0, 1, 0]))["id"]
    rows = {r["id"]: r for r in J(m.list_parts())["parts"]}
    assert [rows[i]["turn"] for i in ids] == [90.0, 180.0, 270.0] and "turn" not in rows["p1"]
    assert rows[side]["rot"] == [1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0]
    assert J(m.list_parts(part="3001"))["parts"][0]["turn"] == 90.0


def test_a_door_on_hinge_bricks_swings_on_a_hinge(mm):
    """a rail depot's doors hung on 3830/3831 were listed as turning on a pin, and the designer took them for
    fixed (round 32): the peg of a hinge brick in its socket is a hinge, and drive() swings the leaf."""
    m, J = mm, json.loads
    J(m.place_on_grid("3004", "White", cell=[4, 4], to=[5, 4], level=0))
    b = J(m.place_on_grid("3831", "White", cell=[4, 4], to=[5, 4], level=3))["id"]
    t = J(m.attach("3830", "Red", onto=[b]))["id"]
    J(m.place_on_grid("3004", "Red", cell=[6, 4], to=[7, 4], level=6))
    row = next(r for r in J(m.mechanism())["turns_freely"] if r["part"] == t)
    assert row["swings_on"] == "a hinge" and row["about"] == b and not row.get("on_a_friction_pin")
    assert J(m.review())["facts"]["swings_on_hinges"]
    assert J(m.drive(t, -60))["reached"]


def test_one_copy_of_a_submodel_standing_twice_is_posed_alone(mm):
    """A fire station's two bays were one door submodel placed twice: drive(<the hand wheel in one>, apply=True)
    said `reached`, and the scene was left with both doors shut - the warning first in the reply was missed, and
    the advice was to drive every copy or flatten the submodel (round 34: "a way to pose one copy of a submodel
    that is used twice" was its designer's most missed). own_copy() gives that placement a submodel of its own,
    its parts under the same ids, and a pose applied to a part of a submodel that stands once is written in the
    submodel's own lines - posed in the scene, what it meets there met."""
    m, J = mm, json.loads
    m.new_submodel("flap.ldr")
    J(m.place_on_grid("3004", "White", cell=[4, 4], to=[5, 4], level=0, model="flap.ldr"))
    b = J(m.place_on_grid("3831", "White", cell=[4, 4], to=[5, 4], level=3, model="flap.ldr"))["id"]
    t = J(m.attach("3830", "Red", onto=[b], model="flap.ldr"))["id"]
    one = J(m.add_part("flap.ldr", at=[0, 0, 0]))["id"]
    two = J(m.add_part("flap.ldr", at=[200, 0, 0]))["id"]
    leaf = lambda pid: J(m.list_parts(part=pid))["parts"][0]["low"]          # (it turns about its origin)
    at1, at2 = leaf(f"{one}.{t}"), leaf(f"{two}.{t}")
    r = J(m.drive(f"{one}.{t}", -60, apply=True))
    assert r["applied"] is False and "own_copy('%s')" % one in r["warning"] and leaf(f"{one}.{t}") == at1
    c = J(m.own_copy(one))
    assert c["now"] == "flap_2.ldr" and c["others_still_place"] == {"submodel": "flap.ldr", "times": 1}
    r = J(m.drive(f"{one}.{t}", -60, apply=True))               # (the same dotted id names the same leaf)
    assert r["applied"] is True and r["posed_inside"]["submodels"] == ["flap_2.ldr"] and "warning" not in r
    assert leaf(f"{one}.{t}") != at1 and leaf(f"{two}.{t}") == at2
    assert "already_its_own" in J(m.own_copy(one)) and "already_its_own" in J(m.own_copy(two))
    m.undo()
    assert leaf(f"{one}.{t}") == at1
    assert "not a placed submodel" in J(m.own_copy(b, model="flap.ldr"))["error"]


def test_a_hand_wheel_past_the_end_of_its_shaft_and_a_stud_under_a_worm_are_said(mm):
    """A fire station's door gear (round 34): a hand wheel asked on the end of its shaft, which was too short,
    answered "all 8 candidate seats collide, most often with p17" - the designer looked for what was in the way;
    and a worm asked into the gap between its two bearings went 80 LDU out past them, "there it would collide
    with p22" - a plate's stud under the gap, 0.9 LDU into it. The first says where the shaft ends and how much
    longer an axle would have to be; the second how deep, and that it is a stud."""
    m, J = mm, json.loads
    J(m.place_on_grid("3958", "Light_Bluish_Grey", cell=[7, -3], level=0))
    for k in (-1, 2):                                   # (two columns, a bearing on each)
        J(m.place_on_grid("3005", "Red", cell=[9, k], level=1))
        J(m.place_on_grid("3005", "Red", cell=[9, k], level=4))
    a = J(m.place_on_grid("6541", "71", cell=[9, -1], level=7))["id"]
    b = J(m.place_on_grid("6541", "71", cell=[9, 2], level=7))["id"]
    ha = J(m.connectors(a, near=[190, -70, -10]))["connectors"][0]["id"]
    hb = J(m.connectors(b, near=[190, -70, 50]))["connectors"][0]["id"]
    sh = J(m.attach("3705", "Black", to=[ha, hb], to_all=True, slide_to=[190, -70, 20]))["id"]    # (z -20 .. 60)
    k = J(m.attach("4185", "71", onto=[sh], slide_to=[190, -70, -30], dry_run=True))
    assert k["past_its_end"]["its_end"] == [190.0, -70.0, -20.0] and k["past_its_end"]["longer_by_studs"] == 1
    assert "past the end of %s" % sh in k["warning"]
    w = J(m.attach("4716", "71", onto=[sh], slide_to=[190, -70, 20]))
    assert w["at"] == [190.0, -70.0, 20.0] and "warning" not in w
    k = J(m.attach("4185", "71", onto=[sh], slide_to=[190, -70, -30]))
    assert "past the end of %s" % sh in k["error"] and k["past_its_end"]["on_it_ldu"] == 0.0
    # a plate's stud under the gap: the worm goes elsewhere, and the reply says how deep and that it is a stud
    m.undo()
    for k in (0, 1):                                    # (the gap filled up to just under the shaft)
        J(m.place_on_grid("3005", "Red", cell=[9, k], level=1))
    for lev in (4, 5, 6):
        J(m.place_on_grid("3023", "Red", cell=[9, 0], to=[9, 1], level=lev))
    m.remove_part(sh)
    sh = J(m.attach("3706", "Black", to=[ha, hb], to_all=True, slide_to=[190, -70, 20]))["id"]    # (z -40 .. 80)
    w = J(m.attach("4716", "71", onto=[sh], slide_to=[190, -70, 20]))
    assert w["at"] != [190.0, -70.0, 20.0] and "LDU - a stud of it runs into the part" in w["warning"], w


def test_a_part_that_collides_says_which_other_turns_go_in_clear(mm):
    """A seaside bookshop's designer (round 34): a cup's handle went 0.9 LDU into its neighbour, and there was no
    way to know which way round it would go in but a loop of dry runs - in that cell none did. The reply of a
    placing that collides says which of the other turns go in clear there, or that none does."""
    m, J = mm, json.loads
    J(m.place_on_grid("3958", "Light_Bluish_Grey", cell=[0, 0], level=0))
    J(m.place_on_grid("3005", "Red", cell=[2, 3], level=1))
    r = J(m.place_on_grid("3899", "White", cell=[2, 2], level=1))
    assert r["verdict"]["collisions"] and "undo() first" in r["other_turns_here"]["what"]
    assert [x["turn"] for x in r["other_turns_here"]["clear"]] == [90, 180, 270]
    m.undo()
    for c in ([1, 2], [3, 2], [2, 1]):
        J(m.place_on_grid("3005", "Red", cell=c, level=1))
    r = J(m.place_on_grid("3899", "White", cell=[2, 2], level=1, dry_run=True))
    assert r["would"]["collide_with"] and "none of its other three turns" in r["other_turns_here"]
    assert "other_turns_here" not in J(m.place_on_grid("3899", "White", cell=[2, 2], level=1, turn=90, dry_run=True))


def test_slide_to_finds_the_stud_hole_it_names_among_a_slabs_many(mm):
    """A post office's designer (round 34) hung lamps under a slab with attach(4073, onto=[slab], slide_to=<under
    it>): the seats looked at were the first 12 of the slab's 168, and each lamp went on a stud 40 to 140 LDU
    from the point - on top of the slab, one over a wall in the storey below."""
    m, J = mm, json.loads
    for c in ([0, 0], [13, 0], [0, 5], [13, 5]):
        J(m.place_on_grid("3005", "Red", cell=c, level=0))
        J(m.place_on_grid("3005", "Red", cell=c, level=3))
    slab = J(m.place_on_grid("3456", "White", cell=[0, 0], to=[13, 5], level=6))["id"]      # 6 x 14 on four posts
    for pt in ([110, -48, 50], [250, -48, 90], [30, -48, 30]):
        r = J(m.attach("4073", "Black", onto=[slab], slide_to=pt))
        assert r["at"] == [float(v) for v in pt] and list(r["verdict"]["joined"]) == [slab]


def test_a_tray_is_carried_on_the_hand_as_level_as_it_goes_clear(mm):
    """A seaside restaurant's designer (round 34) took 665 calls of arm, wrist and turn to find a serving tray
    29635 held level - it is held on the outside of the hand, its stud hole over it, not by a bar in the clip,
    which align= knew alone. Now align= turns the arm and wrist for that too: a round plate exactly level, the
    tray as near level as is clear of the figure (exactly level it runs into the head - said)."""
    m, J = mm, json.loads
    J(m.place_on_grid("3958", "Light_Bluish_Grey", cell=[0, 0], level=0))
    f = J(m.minifig(cell=[2, 2], level=1))["ids"]
    p = J(m.attach("4073", "White", onto=[f["hand_right"]], align=["up", "up"]))
    assert p["held"]["off_by_deg"] == 0.0 and p["verdict"]["joined"] == {f["hand_right"]: {"pin": 1}}
    assert "its hole goes over the outside of the hand" in p["held"]["what"]
    # (and it turns on the hand's peg, as the hand in the wrist: "rigid with each other" before)
    r = J(m.turn_joint(p["id"], about=f["hand_right"], angle=40))
    assert r["turned"] == 40.0 and r["moved"] == [p["id"]] and r["verdict"]["ok"]
    m.undo()
    m.undo()
    t = J(m.attach("29635", "Tan", onto=[f["hand_right"]], align=["up", "up"]))
    assert t["verdict"]["ok"] and 0.0 < t["held"]["off_by_deg"] <= 15.0 and "degrees off" in t["held"]["what"]
    assert f["head"] in {x["id"] for x in t["held"]["exactly_so_runs_into"]}
    m.undo()
    c = J(m.attach("11610", "Tan", onto=[f["hand_right"]], align=["up", "up"]))      # (a bar in the clip, as before)
    assert c["held"]["off_by_deg"] == 0.0 and c["verdict"]["joined"] == {f["hand_right"]: {"clip": 1}}


def test_a_surfboard_is_held_upright_by_the_socket_under_it(mm):
    """A lifeguard station's designer (round 34) wanted a surfboard 90397 held upright beside the figure: "no way
    to pick the direction". align= now holds a part by the square socket under it too, the socket over the tip
    of the hand's C (as deep as the socket goes), clear of the arm."""
    m, J = mm, json.loads
    J(m.place_on_grid("3958", "Light_Bluish_Grey", cell=[0, 0], level=0))
    f = J(m.minifig(cell=[2, 2], level=1))["ids"]
    b = J(m.attach("90397", "White", onto=[f["hand_right"]], align=[[0, 0, -1], "up"]))
    assert b["held"]["off_by_deg"] == 0.0 and b["verdict"]["ok"]
    assert b["verdict"]["joined"] == {f["hand_right"]: {"pin": 1}}


def test_a_dish_asked_to_the_middle_of_a_2x2_plate_hears_it_went_on_one_stud(mm):
    """A post office's designer (round 34) put a clock's dish on a 2 x 2 plate with slide_to at its middle: it went
    on one stud, 14 LDU off, and the face over it was off centre in the render. The reply says how far across, and
    that a jumper gives a stud in the middle; on the jumper it is where it was asked."""
    m, J = mm, json.loads
    J(m.place_on_grid("3958", "Light_Bluish_Grey", cell=[0, 0], level=0))
    pl = J(m.place_on_grid("3022", "Black", cell=[2, 2], to=[3, 3], level=1))["id"]
    c = J(m.list_parts(part=pl))["parts"][0]["at"]
    d = J(m.attach("3960", "Pearl_Gold", onto=[pl], slide_to=[c[0], c[1] - 8, c[2]]))
    assert d["off_slide_to"]["ldu"] == 14.1 and "87580" in d["off_slide_to"]["what"]
    m.undo()
    jp = J(m.attach("87580", "Black", onto=[pl]))["id"]
    j = J(m.list_parts(part=jp))["parts"][0]["at"]
    d = J(m.attach("3960", "Pearl_Gold", onto=[jp], slide_to=[j[0], j[1] - 8, j[2]]))
    assert "off_slide_to" not in d and d["at"][0] == j[0] and d["at"][2] == j[2]


def test_a_second_part_where_the_first_fills_all_it_fits_is_told_so(mm):
    """A post office's designer (round 34): "only one 2496 wheel would seat on the 2495" - the second heard "no
    connector of the part fits a target connector". The one 2496 is both wheels on their axle, in the truck's two
    clips: the refusal names what fills them."""
    m, J = mm, json.loads
    tr = J(m.place_on_grid("2495", "Red", cell=[2, 2], level=10, face="-z"))["id"]
    w = J(m.attach("2496", "Black", onto=[tr]))
    assert w["verdict"]["joined"] == {tr: {"clip": 2}}
    r = J(m.attach("2496", "Black", onto=[tr]))
    assert "filled already" in r["error"] and f"by {w['id']} (2496 at" in r["error"] and "alone holds 2" in r["error"]


def test_a_part_joining_nothing_is_told_the_cell_that_puts_its_hole_on_a_stud(mm):
    """A lifeguard station's designer (round 34) put plant leaves 2417 on a round pot by the pot's cell: "joined to
    nothing" - `cell` is the corner of the leaves' base, their middle hole three cells in from it. The reply now
    tries the cells that put a hole of the part on a free stud near it, its middle hole first."""
    m, J = mm, json.loads
    J(m.place_on_grid("3958", "Light_Bluish_Grey", cell=[0, 0], level=0))
    pot = J(m.place_on_grid("3941", "Reddish_Brown", cell=[2, 2], level=1))["id"]
    r = J(m.place_on_grid("2417", "Green", cell=[2, 2], level=4))
    fit = r["a_hole_on_a_stud"]
    assert "refused" in r["error"] and "join nothing" in r["error"] and fit["joins"] == {pot: {"stud": 1}}
    r = J(m.place_on_grid("2417", "Green", cell=fit["cell"], level=4))
    assert r["verdict"]["joined"] == {pot: {"stud": 1}} and r["verdict"]["collisions"] == []
    assert r["at"][0] == 70.0 and r["at"][2] == 70.0                    # (its middle over the pot's stud)


def test_attach_takes_a_seat_that_check_calls_tight(mm):
    """a rail depot's brick on three pins out of a turntable's base: attach(slide_to=) said "all 2 candidate seats
    collide" - with the turntable's top, less than 0.9 LDU in, which check() calls tight - where add_part() at
    the very pose was clean (round 32). When no seat is clear of everything, the seats are judged again as the
    check judges them, and the reply says so (`tight`)."""
    m, J = mm, json.loads
    J(m.place_on_grid("3811", "Dark_Bluish_Grey", cell=[32, 32], level=0))
    for i in (40, 41, 42, 43):
        J(m.place_on_grid("3794", "Dark_Bluish_Grey", cell=[i, 43], level=0, to=[i, 44]))
    # (the turntable ring is seated by the pins and the rail below it, not by a stud: the join guard
    #  refuses a bare rest on the plates below until then, so it goes in as a loose part)
    tb = J(m.add_part("18939", "Light_Bluish_Grey", at=[840, -42, 960], turn="y-90",
                     allow_unjoined=True))["id"]
    J(m.add_part("18938", "Black", at=[840, -42, 960], allow_unjoined=True))
    pins = [J(m.attach("2780", "Black", to=[f"{tb}:{c}"], prefer=[840, -22, 900]))["id"] for c in ("c2", "c4", "c6")]
    r = J(m.attach("3701", "Dark_Bluish_Grey", to=[p + ":c0" for p in pins], to_all=True,
                   align=[[0, -1, 0], [0, -1, 0]], slide_to=[840, -32, 880]))
    assert "error" not in r, r
    assert r["at"] == [840.0, -32.0, 880.0] and set(r["verdict"]["joined"]) == set(pins) | {"p2", "p3", "p4", "p5"}
    assert r["verdict"]["collisions"] == [] and "check() calls that tight" in r["tight"]


def test_every_tool_is_registered_under_its_own_name():
    """Each tool is registered under its own name and nothing else is. A helper written between a tool's decorator
    and its def takes the decorator: plan_steps was no MCP tool from round 27 to round 31 (its helper
    _submodels_in_one_step was one instead), and in round 31, before it was committed, part_info neither. A
    script that imports the module never notices. The README's count is the server's."""
    import asyncio
    import inspect
    from brickcad import mcp_server as m
    names = {t.name for t in asyncio.run(m.mcp.list_tools())}
    assert not sorted(n for n in names if n.startswith("_"))
    public = {n for n, f in vars(m).items() if inspect.isfunction(f) and f.__module__ == m.__name__
              and not n.startswith("_")}
    assert public - names == {"main"}
    readme = (Path(__file__).resolve().parent.parent / "README.md").read_text()
    assert f"with {len(names)} tools in all" in readme
