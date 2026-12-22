"""brickcad studio: the data its page is drawn from (meshes, scene, build plan, motions) and its server."""
import base64
import json
import math
from pathlib import Path

import numpy as np
import pytest

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture()
def studio(tmp_path, monkeypatch):
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    monkeypatch.setenv("BRICKCAD_CACHE", str(tmp_path / "cache"))
    from brickcad import mcp_server as m
    from brickcad.studio.server import Studio
    return m, Studio(port=0)


def test_display_meshes_smooth_grouped_with_logos_where_they_fit(studio):
    """A part as the page draws it: welded, smooth-shaded, grouped by colour, studs with the raised logo - not
    on a baseplate (1,024 logos would be 1.2 million triangles), and the high-resolution primitives only
    where a circle is large enough to show its sides (not a brick's studs and tubes)."""
    from brickcad.studio.meshes import mesh_bytes, unpack, LOGO_MAX_STUDS
    m, _ = studio
    m.new_model("t")
    scope = m._sess().doc().scope
    tris = {}
    for part in ("3001.dat", "3811.dat", "56145.dat"):
        for q in ("photo", "smooth", "plain"):
            head, arr = unpack(mesh_bytes(scope, part, q))
            n = len(arr["pos"])
            assert arr["idx"].max() < n and len(arr["idx"]) == 3 * head["tris"]
            assert sum(g["count"] for g in head["groups"]) == len(arr["idx"]) and head["groups"][0]["color"] == 16
            lens = np.linalg.norm(arr["nrm"].astype(float) / 127, axis=1)
            assert np.all(np.abs(lens - 1) < 0.03)
            assert "lines" not in arr
            tris[(part, q)] = head["tris"]
    assert tris[("3001.dat", "photo")] > 10 * tris[("3001.dat", "plain")]         # eight studs with logos
    assert tris[("3001.dat", "smooth")] == tris[("3001.dat", "plain")]           # (studs, tubes: small circles)
    assert tris[("3811.dat", "photo")] == tris[("3811.dat", "smooth")]           # 1,024 studs: no logos
    assert tris[("56145.dat", "smooth")] > tris[("56145.dat", "plain")]          # a wheel rim: 48-sided
    assert LOGO_MAX_STUDS < 1024
    head, arr = unpack(mesh_bytes(scope, "3001.dat", "plain", lines=True))
    assert arr["lines"].shape[1:] == (2, 3) and len(arr["line_colors"]) == len(arr["lines"])
    # a flat face keeps its own normal; a curved one is smooth: the top of a 2 x 4 brick points up (-y)
    pos, nrm = arr["pos"], arr["nrm"].astype(float) / 127
    top = (np.abs(pos[:, 1] - pos[:, 1].min()) < 1e-3)
    assert np.allclose(nrm[top][np.abs(nrm[top][:, 1]) > 0.9][:, 1], -1.0, atol=0.02)


def test_scene_and_the_plan_of_its_building(studio):
    """The crane as the page builds it: every instance in one unit of the replay, 29 steps from the file, a
    pile on the desk for each unit (resting on it: its lowest point on the model's floor), the way most go
    in found by the assembly check, and bags of at most about 48 parts."""
    m, st = studio
    m.open_model(str(FIX / "tower_crane.mpd"))
    sc = st.scene()
    assert sc["n_parts"] == 119 and len(sc["units"]) == 119 and sc["floor_y"] == 0.0 and len(sc["strings"]) == 8
    plan = st.build()
    assert plan["source"] == "model" and len(plan["steps"]) == 29
    seen = sorted(i for u in plan["units"].values() for i in u["parts"])
    assert seen == list(range(119))
    assert sum(u["how"] == "as the assembly check found" for u in plan["units"].values()) > 90
    s = m._sess()
    insts, _ = s._instances_of(s.main)
    for uid, u in list(plan["units"].items())[:40]:
        P = np.asarray(u["pile"], float).reshape(4, 4).T @ np.linalg.inv(np.asarray(u["m"], float).reshape(4, 4).T)
        low = -math.inf
        for k in u["parts"]:
            f = s.doc().scope.flat(insts[k].part)
            lo, hi = f.bbox()
            c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            M = P @ insts[k].m
            low = max(low, float((c @ M[:3, :3].T + M[:3, 3])[:, 1].max()))
        assert abs(low - plan["floor_y"]) < 0.5, uid
    per_bag = {}
    for u in plan["units"].values():
        per_bag[u["bag"]] = per_bag.get(u["bag"], 0) + len(u["parts"])
    assert plan["bags"] == len(per_bag) >= 3 and max(per_bag.values()) <= 60


def test_a_big_submodel_is_built_in_its_own_steps(studio, tmp_path):
    """A model whose main model places one submodel holding everything: the replay goes in and follows the
    submodel's steps, each of its parts a unit of its own."""
    m, st = studio
    lines = ["0 FILE main.ldr", "0 main", "1 16 0 0 0 1 0 0 0 1 0 0 0 1 body.ldr", "0 FILE body.ldr", "0 body"]
    for step in range(3):
        for k in range(3):
            lines.append(f"1 4 {k * 80} {-24 * step} 0 1 0 0 0 1 0 0 0 1 3001.dat")
        lines.append("0 STEP")
    p = tmp_path / "boxed.mpd"
    p.write_text("\n".join(lines) + "\n")
    m.open_model(str(p))
    plan = st.build()
    assert plan["opened"] == ["p1"] and len(plan["steps"]) == 3
    assert all(u.startswith("p1.") for u in plan["units"]) and len(plan["units"]) == 9
    assert [len(s["units"]) for s in plan["steps"]] == [3, 3, 3]


def test_a_motion_end_to_end_with_its_strings(studio):
    """The crane's trolley crank from one end of its travel to the other: frames close enough that nothing
    turns more than about 60 degrees between two, the trolley among what moves, the strings as rods in every
    frame; the steering wheel of the roadster both ways to its stops."""
    m, st = studio
    m.open_model(str(FIX / "tower_crane.mpd"))
    d = st.motion(dict(part="p88"))
    assert d["range"] == [-648.0, 480.0] and not d["free"] and d["n_frames"] >= 20
    s = m._sess()
    _, owners = s._instances_of(s.main)
    assert any(owners[i] == "p79" for i in d["moving"]) and len(d["rods"]) == d["n_frames"] and len(d["rods"][0]) == 8
    mats = np.frombuffer(base64.b64decode(d["mats"]), np.float32).reshape(d["n_frames"], len(d["moving"]), 12)
    R = mats[:, :, :9].reshape(d["n_frames"], -1, 3, 3).astype(float)
    worst = max(math.degrees(math.acos(np.clip((np.trace(R[i - 1, j] @ R[i, j].T) - 1) / 2, -1, 1)))
                for i in range(1, len(R)) for j in range(R.shape[1]))
    assert worst < 65.0
    lst = st.motions()
    assert {x["part"] for x in lst["motions"]} == {"p27", "p88"}
    m.open_model(str(FIX / "steer_roadster.mpd"))
    d = st.motion(dict(part="p57"))
    assert d["range"] == [-49.0, 49.0] and d["n_frames"] >= 12 and all(e.get("by") for e in d["ends"])


def test_the_server_its_page_and_its_guards(studio):
    """The page and its scripts are served, nothing outside the studio's folder is; the scene and a mesh come
    as the page reads them; a POST without the studio's header (what a page of another site would send) is
    refused; the selection the page posts is what studio_selection() tells an agent. The page opens in real time:
    path tracing waits until the person turns it on."""
    from starlette.testclient import TestClient
    m, st = studio
    m.open_model(str(FIX / "tower_crane.mpd"))
    m._S["studio"] = st
    c = TestClient(st.app())
    r = c.get("/")
    assert r.status_code == 200 and '"three"' in r.text and "importmap" in r.text
    assert 'id="btn-pt" class="toggle"' in r.text
    assert "this.ptEnabled = false;" in c.get("/static/js/stage.js").text
    assert "dataset.want === '1'" in c.get("/static/js/main.js").text
    assert c.get("/static/js/main.js").status_code == 200
    assert c.get("/static/vendor/three.module.min.js").status_code == 200
    assert c.get("/static/../server.py").status_code == 404
    assert c.get("/static/%2e%2e/server.py").status_code == 404
    sc = c.get("/api/scene").json()
    assert sc["n_parts"] == 119
    b = c.get("/api/mesh", params=dict(key="3001.dat")).content
    assert b[:4] == b"BCM1"
    assert c.post("/api/selection", json=dict(ids=["p27"])).status_code == 403
    assert c.post("/api/selection", json=dict(ids=["p27", "p88"]), headers={"X-Brickcad": "1"}).json()["ids"] == ["p27", "p88"]
    sel = json.loads(m.studio_selection())
    assert sel["ids"] == ["p27", "p88"] and sel["parts"][0]["part"] == "44294" and sel["rev_now"] == sel["picked_in_rev"]
    assert c.post("/api/open", json=dict(path="/nonexistent.mpd"), headers={"X-Brickcad": "1"}).json()["error"]
    m._S.pop("studio", None)


def test_the_tools_on_the_same_model_over_http(studio):
    """With mcp=True the studio also serves brickcad's MCP tools at /mcp (streamable HTTP): an agent that
    connects there works on the model the page shows."""
    from starlette.testclient import TestClient
    m, st = studio
    m.open_model(str(FIX / "tower_crane.mpd"))
    hdr = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
    init = {"jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}}
    # (the MCP transport only answers requests addressed to this machine: DNS-rebinding protection)
    with TestClient(st.app(with_mcp=True), base_url="http://127.0.0.1:8766") as c:
        assert c.get("/api/session").json()["parts"] >= 119
        r = c.post("/mcp", json=init, headers=hdr)
        assert r.status_code == 200
        body = r.text
        data = json.loads(body[body.index("{"):body.rindex("}") + 1]) if "data:" in body else r.json()
        assert data["result"]["serverInfo"]["name"] == "brickcad"


def test_an_agents_studio_from_the_first_part(studio):
    """open_studio() before the first part: an empty model is a scene, a plan and a list of motions like any
    other; the page shows the agent's session, so it opens no other model (that would take the agent's model
    away); and what is worked out while an edit comes in is not kept for the revision it was asked for."""
    from starlette.testclient import TestClient
    from brickcad.studio.server import Studio
    m, _ = studio
    m.new_model("street_house")
    st = Studio(port=0, shared=True)
    c = TestClient(st.app())
    assert c.get("/api/session").json()["shared"] is True
    assert c.get("/api/scene").json()["n_parts"] == 0
    assert c.get("/api/build").json()["steps"] == []
    assert c.get("/api/motions").json()["motions"] == []
    r = c.post("/api/open", json=dict(path=str(FIX / "tower_crane.mpd")), headers={"X-Brickcad": "1"})
    assert r.status_code == 400 and "agent" in r.json()["error"] and m._sess().main == "street_house.ldr"
    calls = []

    def work(s):
        calls.append(1)
        if len(calls) == 1:
            m.add_part("3001", color="Red")          # an edit that comes in meanwhile
        return len(calls)

    assert st._cached("probe", None, work) == 1
    assert st._cached("probe", None, work) == 2      # (not kept: worked out again)
    assert st._cached("probe", None, work) == 2      # (kept)
    # (asked for "the interface", an agent is pointed from the plain editing page to the studio)
    assert "open_studio" in m.open_viewer.__doc__ and "open_studio" in m.INSTRUCTIONS


def _edit(c, op, status=200, **body):
    r = c.post("/api/edit", json=dict(op=op, **body), headers={"X-Brickcad": "1"})
    assert r.status_code == status, (op, r.status_code, r.text)
    return r.json()


def test_editing_by_hand_on_the_page(studio, tmp_path):
    """The person builds in the studio by hand, in the session the agent works in: a part put down, another on
    one of its seats, moved a stud, turned a quarter (exactly), recoloured; several parts deleted in one step
    that one undo takes back (and picks again); a seat taken after the model changed is refused; saved where
    the page asks. The agent sees all of it with changes(since=rev)."""
    from starlette.testclient import TestClient
    from brickcad.studio.server import Studio
    m, _ = studio
    m.new_model("by_hand")
    st = Studio(port=0, shared=True)
    c = TestClient(st.app())
    assert c.post("/api/edit", json=dict(op="undo")).status_code == 403
    assert c.get("/static/js/edit.js").status_code == 200
    a = _edit(c, "add", part="3001", color=4)["id"]
    r = _edit(c, "seats", part="3001", color=1, ids=[a])
    assert len(r["seats"]) >= 8 and r["key"] == "3001.dat" and len(r["seats"][0]["m"]) == 16
    b = _edit(c, "attach", seat=0)
    assert b["verdict"]["joined"] == {a: {"stud": 8}}
    b = b["id"]
    assert "list them again" in _edit(c, "attach", 400, seat=1)["error"]
    assert _edit(c, "move", ids=[b], by=[20, 0, 0])["verdict"]["joined"][a] == {"stud": 6}
    _edit(c, "rotate", ids=[b], axis=[0, -1, 0], deg=90)
    s = m._sess()
    R = s.find(b).m[:3, :3]
    assert set(np.unique(R)) <= {-1.0, 0.0, 1.0} and s.verdict(b)["joined"]
    assert _edit(c, "recolor", ids=[a, b], color="Green")["colour"] == "Green"
    assert "3001" == _edit(c, "search", q="brick 2 x 4", limit=5)["parts"][0]["part"]
    assert _edit(c, "check")["check"]["n_collisions"] == 0
    rev = s.rev
    _edit(c, "remove", ids=[a, b])
    assert not s.model().refs and s.rev == rev + 1
    r = _edit(c, "undo")
    assert r["ok"] and sorted(r["touched"]) == sorted([a, b]) and len(s.model().refs) == 2
    assert "error" in _edit(c, "move", 400, ids=["p99"], by=[1, 0, 0])
    r = _edit(c, "save")
    assert r["need_path"] and r["suggest"].endswith("by_hand.mpd")
    out = tmp_path / "kept"
    assert _edit(c, "save", path=str(out))["saved"].endswith("kept.mpd")
    assert "3001.dat" in (tmp_path / "kept.mpd").read_text()
    # (the agent: what the person did)
    ch = json.loads(m.changes(0))
    assert {x["id"] for x in ch["added"]} == {a, b}


def test_editing_inside_a_submodel_and_showing_it_alone(studio, tmp_path):
    """A part inside a submodel placed twice: recoloured there (both copies change), picked in both copies and
    moved once, the whole placement moved as one, the submodel shown by itself and its own parts edited; the
    selection posted from a submodel shown alone is what studio_selection() tells the agent."""
    from starlette.testclient import TestClient
    m, st = studio
    m.open_model(str(FIX / "robot_hatch.mpd"))
    m._S["studio"] = st
    c = TestClient(st.app())
    sc = c.get("/api/scene").json()
    inner = [i for i in sc["instances"] if i["id"].startswith("p69.")]
    other = [i for i in sc["instances"] if i["id"].startswith("p70.")]
    assert len(inner) == len(other) == 6
    pid = inner[0]["id"]
    _edit(c, "recolor", ids=[pid], color="Blue")
    sc = c.get("/api/scene").json()
    tail = pid.split(".", 1)[1]
    assert {i["color"] for i in sc["instances"] if i["id"] in (pid, f"p70.{tail}")} == {1}
    s = m._sess()

    def at(i):      # (where a part is on the desk: the scene's matrices go column by column)
        return np.array(next(x["m"] for x in c.get("/api/scene").json()["instances"] if x["id"] == i)[12:15])
    w0, l0 = at(pid), s.find(tail, "arm.ldr").m[:3, 3].copy()
    _edit(c, "move", ids=[pid, f"p70.{tail}"], by=[20, 0, 0])    # (one line of arm.ldr, picked twice)
    assert list(np.round(at(pid) - w0, 3)) == [20, 0, 0]          # (moved as seen in p69 - once, not twice)
    assert abs(float(np.linalg.norm(s.find(tail, "arm.ldr").m[:3, 3] - l0)) - 20) < 1e-6
    before = s.find("p69").m[:3, 3].copy()
    _edit(c, "move", ids=["p69"], by=[0, 0, 20])
    assert list(s.find("p69").m[:3, 3] - before) == [0, 0, 20] and s.find("p70").m[2, 3] == 20
    arm = c.get("/api/scene", params=dict(model="arm.ldr")).json()
    assert arm["n_parts"] == 6 and all("." not in i["id"] for i in arm["instances"])
    y0 = float(s.find(tail, "arm.ldr").m[1, 3])
    _edit(c, "move", ids=[tail], by=[0, -8, 0], model="arm.ldr")
    assert float(s.find(tail, "arm.ldr").m[1, 3]) == y0 - 8
    c.post("/api/selection", json=dict(ids=[tail], model="arm.ldr"), headers={"X-Brickcad": "1"})
    sel = json.loads(m.studio_selection())
    assert sel["model"] == "arm.ldr" and sel["parts"][0]["id"] == tail and "gone" not in sel["parts"][0]
    c.post("/api/selection", json=dict(ids=["p69"]), headers={"X-Brickcad": "1"})
    sel = json.loads(m.studio_selection())
    assert sel["parts"][0]["submodel"] == "arm.ldr" and sel["parts"][0]["parts"] == 6
    assert "no model" in _edit(c, "undo", 400, model="nothing.ldr")["error"]
    m._S.pop("studio", None)


def test_the_page_reads_the_model_between_changes(studio):
    """An agent's tool call and an edit from the page take turns, and the page reads the model only between
    them: a read that comes while a change is under way waits for it."""
    import threading
    import time
    m, st = studio
    m.new_model("turns")
    m.add_part("3001", color="Red")
    held = threading.Event()

    def tool_call():
        with m._EDIT:
            held.set()
            time.sleep(0.4)
            m._sess().add("3001", "Blue", at=[0, -24, 0])
    t = threading.Thread(target=tool_call)
    t.start()
    held.wait()
    t0 = time.time()
    sc = st.scene()
    assert time.time() - t0 > 0.3 and sc["n_parts"] == 2
    t.join()


def test_several_agents_each_have_a_studio_of_their_own(studio):
    """Another agent's studio has the port asked for: this one is served on the next free port, and the url
    open_studio gives out is the one it really has (it used to give out the other agent's page)."""
    import urllib.request
    from brickcad.studio.server import Studio, listen
    m, _ = studio
    m.new_model("mine")
    other, port = listen("127.0.0.1", 0)              # (another agent's studio, on the port this one asks for)
    st = Studio(port=port, shared=True)
    url = st.start(background=True)
    try:
        assert st.port != port and url == f"http://127.0.0.1:{st.port}/"
        info = json.loads(urllib.request.urlopen(url + "api/session", timeout=10).read())
        assert info["model"] == "mine.ldr" and info["shared"]
        # open_studio: the agent's own page - and a new one once that has stopped, not the url of a page gone
        m._S.pop("studio", None)
        first = json.loads(m.open_studio(port=port))["url"]
        assert first != f"http://127.0.0.1:{port}/" and json.loads(m.open_studio(port=port))["url"] == first
        old = m._S["studio"]
        old.server.should_exit = True
        old.thread.join(10)
        again = json.loads(m.open_studio(port=port))["url"]
        assert m._S["studio"] is not old
        assert json.loads(urllib.request.urlopen(again + "api/session", timeout=10).read())["model"] == "mine.ldr"
    finally:
        for s_ in (st, m._S.pop("studio", None)):
            if s_ is not None and getattr(s_, "server", None) is not None:
                s_.server.should_exit = True
                s_.thread.join(10)
        other.close()


def test_models_are_saved_in_the_folder_the_agent_works_in(studio, tmp_path, monkeypatch):
    """A model saved by name goes into the folder the agent works in (its project: where its client started
    the server), and save_model says where in full; the page's Save suggests a name not taken there, asks before
    replacing another file, names that folder and lists the models in it."""
    from starlette.testclient import TestClient
    m, st = studio
    proj = tmp_path / "project"
    (proj / "stages").mkdir(parents=True)
    monkeypatch.chdir(proj)
    m.new_model("boat")
    m.add_part("3001", color="Red")
    saved = json.loads(m.save_model("boat.mpd"))["saved"]
    assert saved == str((proj / "boat.mpd").resolve()) and (proj / "boat.mpd").exists()
    (proj / "stages" / "hull.ldr").write_text("0 hull\n")
    c = TestClient(st.app())
    assert c.get("/api/session").json()["folder"] == str(proj)
    here = c.get("/api/examples").json()["here"]
    assert {x["name"] for x in here} == {"boat.mpd", str(Path("stages") / "hull.ldr")}
    m.new_model("ship")
    (proj / "ship.mpd").write_text("0 another model\n")
    r = _edit(c, "save")
    assert r["need_path"] and r["suggest"] == str((proj / "ship-2.mpd").resolve())
    r = _edit(c, "save", path="ship.mpd")                 # (the other file: not replaced unasked)
    assert r["exists"] and (proj / "ship.mpd").read_text() == "0 another model\n"
    r = _edit(c, "save", path="ship.mpd", replace=True)
    assert r["saved"] == str((proj / "ship.mpd").resolve()) and "ship.ldr" in (proj / "ship.mpd").read_text()
    assert _edit(c, "save")["saved"] == r["saved"]        # (then saved there again without asking)


def test_pictures_drawn_on_one_thread_after_another(tmp_path):
    """The MCP server runs each tool call on a worker thread of a pool: pictures drawn one after another on
    different threads (the GL context made current on each). The second used to take the process down - run in
    a process of its own here, so a crash fails this test rather than the whole run."""
    import subprocess
    import sys
    code = """
import sys, threading
from brickcad.session import Session, render
s = Session.open(sys.argv[1])
for k in range(3):
    t = threading.Thread(target=render, args=(s, f"{sys.argv[2]}/p{k}.png"), kwargs=dict(size=(160, 120)))
    t.start(); t.join()
print("drawn", flush=True)
"""
    r = subprocess.run([sys.executable, "-c", code, str(FIX / "robot_hatch.mpd"), str(tmp_path)],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and "drawn" in r.stdout, (r.returncode, r.stderr[-800:])
    assert all((tmp_path / f"p{k}.png").exists() for k in range(3))


def test_an_assemblys_pieces_in_the_scene_and_in_a_motion(studio):
    """A linear actuator that LDraw gives as one part is four pieces that move against each other. The scene
    lists them each by itself, as the mechanism does, and counts them as the one part they are: a motion's
    frames are numbered by the mechanism's list, and the scene was numbered by the file's lines - in every
    model with an actuator or a shock absorber the wrong parts moved. Each piece in its own colour where the
    assembly's file gives it one."""
    m, st = studio
    m.open_model(str(FIX / "actuator_arm_one_part.ldr"))
    sc = st.scene()
    rows = sc["instances"]
    assert len(rows) == 12 and sc["n_parts"] == 9
    assert [(r["id"], r["part"], r.get("of"), r.get("piece"), r.get("paint")) for r in rows[4:8]] == [
        ("p5", "92694.dat", "92693c01-f1.dat", 0, None), ("p5", "92697.dat", "92693c01-f1.dat", 1, None),
        ("p5", "92695.dat", "92693c01-f1.dat", 2, 25), ("p5", "92696.dat", "92693c01-f1.dat", 3, 72)]
    assert rows[4]["of_title"].startswith("Technic Linear Actuator") and "of_title" not in rows[5]
    assert all("of" not in r for r in rows[:4] + rows[8:])
    # the plan of its building: the actuator is one unit of four meshes, put down as one
    plan = st.build()
    assert plan["units"]["p5"]["parts"] == [4, 5, 6, 7]
    assert sorted(i for u in plan["units"].values() for i in u["parts"]) == list(range(12))
    d = st.motion(dict(part="p5", about="p5"))
    assert d["range"] == [-7200.0, 0.0] and 0.0 in d["q"]
    assert [rows[i]["id"] + ":" + rows[i]["part"] for i in d["moving"]] == [
        "p5:92694.dat", "p5:92697.dat", "p5:92695.dat", "p5:92696.dat", "p7:32524.dat", "p9:3673.dat"]
    # at the far end the piston stands 60 LDU further out of its cylinder than as built
    mats = np.frombuffer(base64.b64decode(d["mats"]), np.float32).reshape(d["n_frames"], len(d["moving"]), 12)
    j_cyl, j_rod = d["moving"].index(5), d["moving"].index(7)
    gap = lambda f: float(np.linalg.norm(mats[f, j_rod, 9:12] - mats[f, j_cyl, 9:12]))
    assert gap(0) - gap(d["q"].index(0.0)) == pytest.approx(60.0, abs=0.01)


def test_the_next_motion_goes_on_from_where_the_last_left_the_model(studio):
    """One motion over, the next begins where it left the model - nothing is put back between the two. The
    page says which motions were made before (`pose`); the reply carries where every part stands before this
    one begins (`stand`), and its frames go on from there: the first shown is that pose exactly. An actuator
    wound half out has half its travel left each way; wound out again, all of it back. The model's own lines
    are not touched, and a step that cannot be made is said and left out."""
    m, st = studio
    m.open_model(str(FIX / "actuator_arm_one_part.ldr"))
    s = m._sess()
    rev = s.rev
    rows = st.scene()["instances"]
    half = [dict(part="p5", about="p5", mode="turn", q=-3600.0)]
    d = st.motion(dict(part="p5", about="p5", pose=half))
    assert d["pose"] == [dict(part="p5", asked=-3600.0, done=-3600.0)] and d["range"] == [-3600.0, 3600.0]
    A = np.frombuffer(base64.b64decode(d["stand"]["mats"]), np.float32).reshape(-1, 12)
    at = {k: A[j] for j, k in enumerate(d["stand"]["moved"])}
    was = lambda k: np.array(rows[k]["m"], float).reshape(4, 4).T[:3, 3]
    assert {5, 6, 7, 9, 11} <= set(at) and not {0, 1, 2, 3, 8, 10} & set(at)
    assert float(np.linalg.norm(was(7) - was(5))) == pytest.approx(90.0, abs=1e-3)
    assert float(np.linalg.norm(at[7][9:12] - at[5][9:12])) == pytest.approx(120.0, abs=1e-3)
    mats = np.frombuffer(base64.b64decode(d["mats"]), np.float32).reshape(d["n_frames"], len(d["moving"]), 12)
    f0 = d["q"].index(0.0)
    assert max(float(np.abs(mats[f0, j] - at[k]).max()) for j, k in enumerate(d["moving"]) if k in at) < 1e-4
    d = st.motion(dict(part="p5", about="p5", pose=half + half))
    assert d["range"] == [0.0, 7200.0] and [n["done"] for n in d["pose"]] == [-3600.0, -3600.0]
    d = st.motion(dict(part="p5", about="p5", pose=[dict(part="p1", mode="turn", q=30.0)]))
    assert d["range"] == [-7200.0, 0.0] and "part of the frame" in d["pose"][0]["error"] and d["stand"] is None
    assert s.rev == rev and getattr(s, "_stand", None) is None
    assert "stand" not in st.motion(dict(part="p5", about="p5"))


def test_motions_are_kept_and_one_asked_for_twice_is_worked_out_once(studio, monkeypatch):
    """What the server has worked out it keeps, the oldest let go first. The parts' meshes were kept in the
    same place as the motions and all of it was thrown out at 64 things: a model of 60 kinds of part kept
    one motion at a time, and going back to a motion seen before - or to the one worked out ahead while the
    person looked at the model - worked it out again (half a minute for a car's drive train). What the page
    asks for ahead has a lane of its own, so that the person's own choice does not wait behind it; the very
    same motion asked for by both at once is worked out once."""
    import threading
    from brickcad.studio import motions as _motions
    m, st = studio
    m.open_model(str(FIX / "steer_roadster.mpd"))
    calls = []
    real = _motions.motion_frames
    monkeypatch.setattr(_motions, "motion_frames", lambda *a, **k: (calls.append(a[1]), real(*a, **k))[1])
    out = {}
    ts = [threading.Thread(target=lambda n=n, kw=kw: out.__setitem__(n, st.motion(dict(part="p57", **kw))))
          for n, kw in (("ahead", dict(ahead=True)), ("person", {}))]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert calls == ["p57"] and out["ahead"] is out["person"] and out["person"]["range"] == [-49.0, 49.0]
    assert not st.working
    # more than 64 meshes later the motion is still there
    keys = sorted({r["key"] for r in st.scene()["instances"]})
    for q in ("plain", "smooth", "photo"):
        for k in keys:
            st.mesh(k, q)
            st.mesh(k, q, lines=True)
    assert len(st.meshes) == 6 * len(keys) > 64
    assert st.motion(dict(part="p57")) is out["person"] and calls == ["p57"]
    # ... and the oldest things go first, one at a time
    for i in range(60):
        st._keep(("filler", i), dict(n=i))
    assert len(st.cache) == 48 and ("filler", 59) in st.cache and ("filler", 0) not in st.cache


def test_a_huge_scene_is_planned_a_block_at_a_time(studio, tmp_path, monkeypatch):
    """A scene of more parts than scene.BIG is planned lightly (round 36: a campus of 375,000 parts had 352,871
    units, each with its way in worked out - 163 s before its build bar could be used): the biggest submodels
    opened first, no more units than UNITS_MOST, each brought in from above, every part in one unit once, each
    unit's pile on the desk. The page asks for what moves only when its Motion tab is opened, and a frame where only
    the view moved leaves its batches as they are."""
    from starlette.testclient import TestClient
    from brickcad.studio import scene as S
    m, st = studio
    lines = ["0 FILE main.ldr", "0 main", "1 16 0 0 0 1 0 0 0 1 0 0 0 1 block_a.ldr",
             "1 16 400 0 0 1 0 0 0 1 0 0 0 1 block_b.ldr", "1 4 -200 -24 0 1 0 0 0 1 0 0 0 1 3001.dat",
             "0 FILE block_a.ldr", "0 block_a", "1 16 0 0 0 1 0 0 0 1 0 0 0 1 house.ldr",
             "1 16 0 0 200 0 0 1 0 1 0 -1 0 0 house.ldr",
             "0 FILE block_b.ldr", "0 block_b", "1 16 0 0 0 1 0 0 0 1 0 0 0 1 house.ldr"]
    lines += [f"1 15 {k * 40} 0 -120 1 0 0 0 1 0 0 0 1 3020.dat" for k in range(10)]
    lines += ["0 FILE house.ldr", "0 house"]
    lines += [f"1 4 {k * 80 - 200} {-24 * (c + 1)} {c % 2 * 20} 1 0 0 0 1 0 0 0 1 3001.dat"
              for c in range(4) for k in range(6)]
    p = tmp_path / "town.mpd"
    p.write_text("\n".join(lines) + "\n")
    m.open_model(str(p))
    n = st.scene()["n_parts"]
    assert n == 2 * 24 + 24 + 10 + 1
    monkeypatch.setattr(S, "BIG", 50)
    monkeypatch.setattr(S, "UNITS_MOST", 20)
    plan = st.build()
    assert "from above" in plan["ways"] and plan["opened"] == ["p1", "p2"]
    # (the two blocks opened - 14 units - and not their houses: 14 + 3 x 23 would be past 20)
    assert len(plan["units"]) == 14 and sum(len(u["parts"]) == 24 for u in plan["units"].values()) == 3
    assert sorted(i for u in plan["units"].values() for i in u["parts"]) == list(range(n))
    assert sorted(u for s_ in plan["steps"] for u in s_["units"]) == sorted(plan["units"])
    s = m._sess()
    insts, _ = s._instances_of(s.main)
    for uid, u in plan["units"].items():
        P = np.asarray(u["pile"], float).reshape(4, 4).T @ np.linalg.inv(np.asarray(u["m"], float).reshape(4, 4).T)
        low = -math.inf
        for k in u["parts"]:
            lo, hi = s.doc().scope.flat(insts[k].part).bbox()
            c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            M = P @ insts[k].m
            low = max(low, float((c @ M[:3, :3].T + M[:3, 3])[:, 1].max()))
        assert abs(low - plan["floor_y"]) < 0.5, uid
    # the page: what moves asked for only when the tab is opened (over BIG_SCENE parts), a frame where only the view
    # moved draws without putting the batches right again, and anything that changes the parts says so
    c = TestClient(st.app())
    js = c.get("/static/js/main.js").text
    assert "const BIG_SCENE = 40000;" in js and "<= BIG_SCENE) prefetchMotions(" in js
    stage = c.get("/static/js/stage.js").text
    assert "addEventListener('change', () => this.touchView())" in stage and "if (this.partsDirty) {" in stage
    assert stage.count("this.partsDirty = true;") == 2 and "st.partsDirty = true;" in js
    # ... and the renderer does not go through every part again for each pass (the model's frame left as it stood),
    # a huge scene's batches are drawn with coarse copies of their shapes while the view moves, glass is batched,
    # and a scene of more than BIG_SCENE parts is drawn without logos on its studs unless the person asks for them
    assert "for (const o of this.scene.children) if (o !== this.ld) o.updateMatrixWorld();" in stage
    assert "this.scene.matrixWorldAutoUpdate = false;" in stage and "this.scene.matrixWorldAutoUpdate = true;" in stage
    assert "if (coarse) this.batches.coarse(true);" in stage and "if (coarse) this.batches.coarse(false);" in stage
    batches = c.get("/static/js/batches.js").text
    assert "export const COARSE_FROM = 40000;" in batches and "export function coarsen(" in batches
    assert "if (this.count > COARSE_FROM) this._makeCoarse();" in batches
    assert "mat.transparent || mat.map) continue;" in batches and "mat.transmission > 0 ||" not in batches
    assert "(sc.n_parts || sc.instances.length) > BIG_SCENE ? 'smooth' : 'photo'" in js and "app.logosChosen = true;" in js
    # ... and while the view moves, the parts near the camera keep their own shapes (the far ones coarse): the
    # stage hands the batches its camera
    assert "this.batches.view = { camera: this.camera, canvas: this.canvas };" in stage
    assert "export const COARSE_PX = 1;" in batches and "if (on) this._nearAndFar();" in batches


# the page's own batches.js run in Node, with the three.js and three-mesh-bvh the page loads (its vendor folder)
NEAR_AND_FAR_JS = r"""
import * as THREE from 'three';
import { coarsen, Batches } from './batches.js';
const out = {};

// (geometries put together into one, indexed: positions and normals)
function merged(...gs) {
  const pos = [], nrm = [], idx = [];
  for (const g0 of gs) {
    const g = g0.index ? g0 : g0;
    const base = pos.length / 3;
    pos.push(...g.attributes.position.array); nrm.push(...g.attributes.normal.array);
    for (const i of g.index.array) idx.push(base + i);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute(nrm, 3));
  g.setIndex(idx);
  return g;
}
const box = (w, h, d, x, y, z) => new THREE.BoxGeometry(w, h, d).translate(x, y, z);

// a box alone: its coarse copy is the box (every corner where three faces meet stays where it was)
const b0 = box(40, 24, 20, 0, 12, 0), c0 = coarsen(b0);
c0.computeBoundingBox(); b0.computeBoundingBox();
out.box = { tris: c0.index.count / 3, err: c0.userData.err, min: c0.boundingBox.min.toArray(), max: c0.boundingBox.max.toArray(),
  own_min: b0.boundingBox.min.toArray(), own_max: b0.boundingBox.max.toArray() };

// a brick: the box with a stud on top (a cylinder 12 across and 4 high) - the stud is gathered, the box's corners stay
const stud = new THREE.CylinderGeometry(6, 6, 4, 16).translate(10, -2, 0);
const brick = merged(box(40, 24, 20, 0, 12, 0), stud);
const c1 = coarsen(brick);
c1.computeBoundingBox(); brick.computeBoundingBox();
// (how far each of the box's eight corners is from the nearest corner of the copy)
const P1 = c1.attributes.position.array, gaps = [];
for (const x of [-20, 20]) for (const y of [0, 24]) for (const z of [-10, 10]) {
  let best = Infinity;
  for (let i = 0; i < P1.length; i += 3) best = Math.min(best, Math.hypot(P1[i] - x, P1[i + 1] - y, P1[i + 2] - z));
  gaps.push(best);
}
out.brick = { tris: c1.index.count / 3, own_tris: brick.index.count / 3, err: c1.userData.err, corner_gaps: gaps,
  top: c1.boundingBox.min.y };

// a row of bricks, 0.4 mm to the LDU as the page stands them: one before the camera, one behind it, the rest far off
const scene = new THREE.Scene(), mat = new THREE.MeshStandardMaterial(), meshes = [];
const at = [[0, 0, 0], [0, 0, 900]];
for (let i = 1; i <= 40; i++) at.push([i * 2000, 0, -3000]);
for (const [x, y, z] of at) {
  const m = new THREE.Mesh(brick, mat);
  m.position.set(x, y, z); m.scale.setScalar(0.4);
  scene.add(m); meshes.push(m);
}
scene.updateMatrixWorld(true);
const B = new Batches(scene);
B.build(meshes);
B._makeCoarse();
await new Promise((res) => { const w = () => (B.coarseReady ? res() : setTimeout(w, 5)); w(); });
const cam = new THREE.PerspectiveCamera(30, 1.6, 5, 1e6);
cam.position.set(0, 60, 300); cam.lookAt(0, 0, 0);
B.view = { camera: cam, canvas: { clientHeight: 800 } };
const b = B.list[0];
const row = (arr, i) => Array.from(arr.slice(16 * i, 16 * i + 16));
const zero = (arr, i) => row(arr, i).every((v) => v === 0);
const same = (a, i, c, j) => row(a, i).every((v, k) => v === c[16 * j + k]);
B.coarse(true);
out.moving = { batches: B.list.length, cls: Array.from(b.cls), near_count: b.near.count,
  near_is_first: b.near.count >= 1 && same(b.near.instanceMatrix.array, 0, b.mesh.instanceMatrix.array, 0),
  first_zero_in_far: zero(b.far.instanceMatrix.array, 0), behind_zero_in_far: zero(b.far.instanceMatrix.array, 1),
  last_in_far: same(b.far.instanceMatrix.array, at.length - 1, b.mesh.instanceMatrix.array, at.length - 1),
  shown: [b.mesh.visible, b.far.visible, b.near.visible], far_geometry_is_coarse: b.far.geometry === b.coarse,
  near_geometry_is_own: b.near.geometry === b.geo };
B.coarse(false);
out.still = { shown: [b.mesh.visible, b.far.visible, b.near.visible] };
// the brick before the camera moved far off (an edit): the next moving frame draws it coarse, where it now stands
meshes[0].position.set(90000, 0, -3000); scene.updateMatrixWorld(true);
B.sync([]);
B.coarse(true);
out.moved = { cls0: b.cls[0], near_count: b.near.count,
  first_in_far: same(b.far.instanceMatrix.array, 0, b.mesh.instanceMatrix.array, 0) && !zero(b.mesh.instanceMatrix.array, 0) };
B.coarse(false);
// and hidden: drawn by neither
meshes[1].visible = false;
B.sync([]);
B.coarse(true);
out.hidden = { cls1: b.cls[1], zero_in_far: zero(b.far.instanceMatrix.array, 1), near_count: b.near.count };
B.coarse(false);
// no camera given: every part coarse (as round 36 drew them all while the view moved)
B.view = null; meshes[1].visible = true; B.sync([]);
B.coarse(true);
out.no_view = { classes: [...new Set(b.cls)], near_count: b.near.count };
B.coarse(false);
console.log(JSON.stringify(out));
"""


def test_while_the_view_moves_the_parts_near_it_keep_their_own_shapes(tmp_path):
    """A huge scene turned: the far parts are drawn with coarse copies, the near ones with their own shapes (round
    36 drew all of them coarse - close up, a brick went out of shape as soon as the view moved). A coarse copy keeps
    a box's corners where they were and knows its error; the parts near the camera and in view are its near twin's,
    those near and behind it are drawn by neither twin, the far ones by the far twin; a part moved or hidden is
    where it is. Run with the page's own batches.js, three.js and three-mesh-bvh, in Node."""
    import shutil
    import subprocess
    node = shutil.which("node")
    if not node:
        pytest.skip("no Node to run the page's JavaScript with")
    web = Path(__file__).parent.parent / "src" / "brickcad" / "web" / "studio"
    for name, f in (("three", "three.module.min.js"), ("three-mesh-bvh", "three-mesh-bvh.min.js")):
        d = tmp_path / "node_modules" / name
        d.mkdir(parents=True)
        shutil.copy(web / "vendor" / f, d / f)
        (d / "package.json").write_text(json.dumps({"name": name, "type": "module", "exports": f"./{f}"}))
    shutil.copy(web / "js" / "batches.js", tmp_path / "batches.js")
    (tmp_path / "package.json").write_text(json.dumps({"type": "module"}))
    (tmp_path / "near_and_far.mjs").write_text(NEAR_AND_FAR_JS)
    r = subprocess.run([node, "near_and_far.mjs"], cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout.strip().splitlines()[-1])
    # a box: twelve triangles, every corner where it was, no error
    bx = out["box"]
    assert bx["tris"] == 12 and bx["err"] < 1e-4
    assert np.allclose(bx["min"], bx["own_min"], atol=1e-4) and np.allclose(bx["max"], bx["own_max"], atol=1e-4)
    # a brick: fewer triangles, the box's eight corners where they were, the stud gathered within a cell (its top
    # pressed towards the box's: the error says how far)
    br = out["brick"]
    assert br["tris"] < br["own_tris"] and max(br["corner_gaps"]) < 1e-4
    assert -4 - 1e-4 <= br["top"] < 0 and 0 < br["err"] <= 6 and br["err"] >= br["top"] + 4 - 1e-4
    # moving: the brick before the camera with its own shape (the near twin), the one behind it drawn by neither,
    # those far off coarse; the batch's own mesh not drawn
    mv = out["moving"]
    assert mv["batches"] == 1 and mv["cls"][0] == 2 and mv["cls"][1] == 3 and set(mv["cls"][2:]) == {1}
    assert mv["near_count"] == 1 and mv["near_is_first"] and mv["first_zero_in_far"] and mv["behind_zero_in_far"]
    assert mv["last_in_far"] and mv["shown"] == [False, True, True]
    assert mv["far_geometry_is_coarse"] and mv["near_geometry_is_own"]
    assert out["still"]["shown"] == [True, False, False]
    # moved far off: coarse, where it now stands; hidden: drawn by neither twin
    assert out["moved"] == {"cls0": 1, "near_count": 0, "first_in_far": True}
    assert out["hidden"] == {"cls1": 1, "zero_in_far": True, "near_count": 0}
    # no camera: every part coarse
    assert out["no_view"] == {"classes": [1], "near_count": 0}


def test_socket_activation_serves_the_inherited_socket(tmp_path):
    """systemd socket activation (OpenCode serve / the host unit): LISTEN_FDS + fd 3 is served as it is, with no
    bind of our own - so the first connection starts the studio and no process runs while it is unused."""
    import os
    import socket
    import subprocess
    import sys
    import time
    import urllib.request
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    sock.listen(16)
    port = sock.getsockname()[1]
    script = (
        "import os, sys, socket, time\n"
        "fd = int(sys.argv[1])\n"
        "os.dup2(fd, 3)\n"
        "os.environ['LISTEN_FDS'] = '1'\n"
        "os.environ['LISTEN_PID'] = str(os.getpid())\n"
        "from brickcad.studio.server import Studio\n"
        "st = Studio(port=0)\n"
        "url = st.start(background=True)\n"
        "print(url, flush=True)\n"
        "while True:\n"
        "    time.sleep(1)\n"
    )
    env = {**os.environ, "BRICKCAD_OUT": str(tmp_path)}
    proc = subprocess.Popen([sys.executable, "-c", script, str(sock.fileno())], pass_fds=(sock.fileno(),),
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    try:
        line = ""
        t0 = time.time()
        while time.time() - t0 < 40:
            line = proc.stdout.readline()
            if line.startswith("http://"):
                break
            if proc.poll() is not None:
                break
        assert line.startswith("http://127.0.0.1:%d/" % port), (line, proc.stderr.read() if proc.poll() is not None else "")
        info = json.loads(urllib.request.urlopen(line.rstrip() + "api/session", timeout=15).read())
        assert "model" in info and info.get("shared") is False
    finally:
        sock.close()
        proc.terminate()
        try:
            proc.wait(10)
        except Exception:
            proc.kill()
