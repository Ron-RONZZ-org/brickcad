"""What an agent asks of a huge scene, answered without going through all of it (round 36: on a campus of 375,000
parts a map of 8 x 8 cells was the whole campus checked first - 108 s - and inspect_part of one of its blocks did
not come back in hours)."""
import json

import numpy as np
import pytest

from brickcad import mcp_server as m
from brickcad.session import Session


def J(s):
    return json.loads(s)


def _town(tmp_path, at_a=(100, 0, 0)):
    """main places block_a (p1: two houses, p1 and p2 - the second turned) and block_b (p2: a house and a row of
    plates); a house is four courses of six 2 x 4 bricks, each course half a brick along."""
    lines = ["0 FILE main.ldr", "0 main",
             f"1 16 {at_a[0]} {at_a[1]} {at_a[2]} 1 0 0 0 1 0 0 0 1 block_a.ldr",
             "1 16 600 0 0 1 0 0 0 1 0 0 0 1 block_b.ldr",
             "0 FILE block_a.ldr", "0 block_a", "1 16 0 0 0 1 0 0 0 1 0 0 0 1 house.ldr",
             "1 16 0 0 200 0 0 1 0 1 0 -1 0 0 house.ldr",
             "0 FILE block_b.ldr", "0 block_b", "1 16 0 0 0 1 0 0 0 1 0 0 0 1 house.ldr"]
    lines += [f"1 15 {k * 40 - 200} 0 -120 1 0 0 0 1 0 0 0 1 3020.dat" for k in range(10)]
    lines += ["0 FILE house.ldr", "0 house"]
    lines += [f"1 4 {k * 80 - 200} {-24 * (c + 1)} {c % 2 * 20} 1 0 0 0 1 0 0 0 1 3001.dat"
              for c in range(4) for k in range(6)]
    p = tmp_path / "town.mpd"
    p.write_text("\n".join(lines) + "\n")
    return p


def _cells(r):
    """{(i, k): character} of a plan() map."""
    i0, _ = r["i"]
    out = {}
    for row in r["map"]:
        k = int(row[2:5])
        for n, ch in enumerate(row[6:]):
            out[(i0 + n, k)] = ch
    return out


def test_a_map_of_a_few_cells_reads_the_parts_over_them(tmp_path, monkeypatch):
    """plan(cells=...) checks and reads only the parts over those cells (and a cell round them): every cell of it as
    the map of the whole model has it, the same parts in each, the same free studs - and its free studs by level are
    those of the cells asked for."""
    m.open_model(str(_town(tmp_path)))
    s = m._sess()
    n_all = len(s._parts(s.main)[0])
    seen = []
    real = s.an.check

    def check(insts, *a, **k):
        seen.append(len(insts))
        return real(insts, *a, **k)

    box = [[-4, -3], [3, 2]]                 # (across the middle of block_a's first house)
    for level in (3, 6, 9, 12):
        for by in ("box", "shape"):
            whole = J(m.plan(level, ids=True, by=by))
            monkeypatch.setattr(s.an, "check", check)
            few = J(m.plan(level, cells=box, ids=True, by=by))
            monkeypatch.setattr(s.an, "check", real)
            assert "error" not in few and "error" not in whole
            assert seen and seen[-1] < n_all          # (the parts over those cells alone were checked)
            a, b = _cells(whole), _cells(few)
            inside = [(i, k) for i in range(box[0][0], box[1][0] + 1) for k in range(box[0][1], box[1][1] + 1)]
            assert set(b) == set(inside)
            assert all(b[c] == a.get(c, ".") for c in inside), level
            who_a, who_b = whole.get("who", {}), few.get("who", {})
            assert {c: v for c, v in who_a.items() if tuple(map(int, c.split(","))) in set(inside)} == who_b
            assert few["free_studs"] == sum(1 for c in inside if a.get(c) == "o")
            # (counted in the cells asked for: no more than in the whole model, level by level)
            for lv, n_ in few["free_studs_by_level"].items():
                assert 0 < n_ <= whole["free_studs_by_level"][lv]
    assert sum(J(m.plan(12, cells=box))["free_studs_by_level"].values()) < \
        sum(J(m.plan(12))["free_studs_by_level"].values())


def test_inspect_a_submodel_placed_inside_another(tmp_path):
    """inspect_part of a placed submodel answers for one placed inside another too ("p1.p2": where it stands in
    the model, its parts and what it joins) - it said "this works on the parts of one model" - and the
    whole model's connectors are not worked out for it."""
    m.open_model(str(_town(tmp_path, at_a=(100, 0, 0))))
    s = m._sess()
    owners = s._parts(s.main)[1]
    # (block_a's two houses, as the file numbers them: "p1.<the house>")
    houses = sorted({o.rsplit(".", 1)[0] for o in owners if o.startswith("p1.")}, key=lambda o: int(o.split(".p")[-1]))
    assert len(houses) == 2
    r = J(m.inspect_part(houses[1]))
    assert "error" not in r, r
    assert r["submodel"] == "house.ldr"
    assert r["at"] == [100.0, 0.0, 200.0]
    assert r["rot"] == [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]
    assert len(r["parts"]) == 24 and r["parts"][0].startswith(houses[1] + ".") and "n_parts" not in r
    assert r["parts"][0].endswith(" 3001.dat")
    assert isinstance(r["verdict"], dict) and "error" not in r["verdict"]
    assert ("world", s.main) not in s._kept_now()
    top = J(m.inspect_part("p1"))
    assert top["submodel"] == "block_a.ldr" and top["at"] == [100.0, 0.0, 0.0]
    assert len(top["parts"]) == 48 and top["parts"][0].startswith(houses[0] + ".")
    # (and a part of it as ever: its own connectors)
    one = J(m.inspect_part(r["parts"][2].split(" ")[0]))
    assert one["part"] == "3001.dat" and one["connectors"]


def _holes_in_line_every_pair(s, insts, owners, sub):
    """The holes in line as found before round 36: each hole of `sub` against every hole of the rest."""
    from brickcad.connect import test_pair
    w = s.an.world(insts, s.doc().scope, lambda i: i.role not in ("part", "chain"))
    fem = np.array([c.kind == "cyl" and not c.male for c in w.conns], bool)
    mine = np.array([int(k) in sub for k in w.inst], bool)
    a_idx, b_idx = np.where(fem & mine)[0], np.where(fem & ~mine)[0]
    out = set()
    if not len(a_idx) or not len(b_idx):
        return out
    An = w.A / np.maximum(np.linalg.norm(w.A, axis=1, keepdims=True), 1e-9)
    for i in a_idx:
        d = w.O[b_idx] - w.O[i]
        par = np.abs(An[b_idx] @ An[i]) > 0.999
        ax = d @ An[i]
        lat = np.linalg.norm(d - np.outer(ax, An[i]), axis=1)
        for j in b_idx[par & (lat < 1.0) & (np.abs(ax) < 90)]:
            jt = test_pair(w, int(i), int(j), align=True)
            if jt is not None and jt.kind == "align":
                out.add(owners[int(w.inst[j])].split(".")[0])
    return out


@pytest.mark.parametrize("name", ["actuator_arm.ldr", "arm_between_faces.ldr", "automaton_bird.mpd"])
def test_holes_in_line_are_found_by_a_tree_as_by_every_pair(name):
    """The parts whose holes are in line with a part's (a pin through both would join them) are found by a tree of
    the holes' places, as by looking at every pair - a placed block of 82,000 parts took hours that way."""
    from pathlib import Path
    path = Path(__file__).parent / "fixtures" / name
    s = Session.open(str(path))
    insts, owners = s._parts(s.main)
    tops = sorted({o.split(".")[0] for o in owners})
    got = 0
    for t in tops:
        sub = {k for k, o in enumerate(owners) if o == t or o.startswith(t + ".")}
        a = s._holes_in_line(insts, owners, sub)
        assert a == _holes_in_line_every_pair(s, insts, owners, sub), t
        got += len(a)
    assert got > 0


@pytest.mark.parametrize("name", ["gear_2stage.ldr", "drawbridge_worm.mpd", "belt_fan.mpd", "parallelogram.ldr"])
def test_the_mechanism_takes_the_check_physics_has_made(name, monkeypatch):
    """physics() checks the whole model once: the mechanism it works out on the same parts takes that check instead
    of making one of its own (a campus of 375,000 parts checked twice: a minute more) - and says what it said."""
    from pathlib import Path
    from brickcad import motion
    path = str(Path(__file__).parent / "fixtures" / name)
    strip = lambda d: {k: v for k, v in d.items() if k != "seconds"}

    def run(reuse):
        s = Session.open(path)
        n = len(s._parts(s.main)[0])
        whole = []
        real = s.an.check

        def check(insts, *a, **k):
            if len(insts) == n and k.get("subset") is None:
                whole.append(k.get("depth", True))
            return real(insts, *a, **k)
        monkeypatch.setattr(s.an, "check", check)
        if not reuse:
            monkeypatch.setattr(motion, "_kept_check", lambda *a: None)
        out = strip(s.physics()), strip(s.mechanism(None, None))
        monkeypatch.undo()
        return out, whole

    (ph, mech), whole = run(True)
    (ph0, mech0), whole0 = run(False)
    assert json.dumps(ph, sort_keys=True, default=str) == json.dumps(ph0, sort_keys=True, default=str)
    assert json.dumps(mech, sort_keys=True, default=str) == json.dumps(mech0, sort_keys=True, default=str)
    assert mech.get("motions")
    assert whole0.count(False) == 2 and whole.count(False) == 1


def test_what_the_checks_keep_is_kept_for_a_model_that_big(monkeypatch):
    """What a check keeps - each pair of connectors' joint, each overlapping pair's verdict, each part's connectors
    where it stands - was let go past fixed sizes (600,000, 400,000, 200,000) before every check: a campus of
    375,000 parts, with 2,250,000 pairs of connectors, had it all let go each time, and the check after each edit
    tested every pair again. It is let go now only past a few times what a model of the size being worked on needs
    (Analyzer.room, which the session gives as it opens and reads its model) - and a smaller model opened after it
    lets go of the big one's."""
    from pathlib import Path
    monkeypatch.setenv("BRICKCAD_DISK_MEMO", "0")
    s = Session.open(str(Path(__file__).parent / "fixtures" / "automaton_bird.mpd"))
    an = s.an
    insts, _ = s._parts(s.main)
    assert an.room == len(insts) == s.count_parts()
    scope = s.doc().scope
    first = an.check(insts, scope, depth=False)
    jm, nm = an._joint_memo, an._narrow_memo
    wm = jm["world"]
    for memo, n in ((jm, 600001), (nm, 400001), (wm, 200001)):
        memo.update({("filler", k): None for k in range(n)})        # (as a big model fills them)
    an.room = 100000                                                  # a model of 100,000 parts: kept
    again = an.check(insts, scope, depth=False)
    assert len(jm) > 600001 and len(nm) > 400001 and len(wm) > 200001
    assert [(j.a, j.b, j.kind) for j in again.joints] == [(j.a, j.b, j.kind) for j in first.joints]
    an.room = len(insts)                                              # a small one again: let go
    an.check(insts, scope, depth=False)
    assert len(jm) < 600001 and len(nm) < 400001 and len(wm) < 200001


def test_a_model_the_file_has_not_is_said_with_those_it_has(tmp_path):
    """A submodel named that the file has not: the answer says so and names those it has - render_model(model=
    "block_ss.ldr", frame=a box) of another file answered "frame (a box): block_ss.ldr", list_parts "block_ss.ldr"
    (the campus's mender took the first for a box that framed nothing; round 36)."""
    m.open_model(str(_town(tmp_path)))
    r = J(m.render_model(model="block_ss.ldr", frame=[[-100, -100, -100], [100, 100, 100]]))
    assert r["error"].startswith("frame (a box): no model 'block_ss.ldr' in this file (its models: main.ldr, ")
    r = J(m.list_parts(model="block_ss.ldr"))
    assert r["error"].startswith("no model 'block_ss.ldr' in this file (its models: main.ldr, ")
    assert "block_a.ldr" in r["error"] and "house.ldr" in r["error"]


@pytest.mark.parametrize("name", ["automaton_bird.mpd", "drawbridge_worm.mpd", "heli_engine_rotor.mpd"])
def test_close_pairs_found_a_slab_at_a_time_are_the_same(name, monkeypatch):
    """Past SLABS_FROM points the pairs of connectors that come close are looked for in slabs across the model,
    each on a thread of its own (a campus of 375,000 parts: 8 s became 2): the very pairs one tree finds - and
    so the very joints, the tube among four studs among them (its tree built when it is asked of)."""
    from pathlib import Path
    from brickcad import connect as C
    monkeypatch.setenv("BRICKCAD_DISK_MEMO", "0")
    s = Session.open(str(Path(__file__).parent / "fixtures" / name))
    insts, _ = s._parts(s.main)
    scope = s.doc().scope
    w = s.an.world(insts, scope, lambda i: i.role not in ("part", "chain"))
    r = 1.2 + C.LOOSE[0]
    k1, k2 = {}, {}
    one = C.candidate_pairs(w, r, k1)
    monkeypatch.setattr(C, "SLABS_FROM", 2)
    for threads in (2, 3, 8):
        P, _ = C._samples(w)
        a = C.cKDTree(P).query_pairs(r, output_type="ndarray")
        b = C._close_pairs(P, r, threads=threads)
        K = np.int64(len(P))
        assert np.array_equal(np.unique(a[:, 0] * K + a[:, 1]), np.unique(b[:, 0] * K + b[:, 1]))
    assert np.array_equal(C.candidate_pairs(w, r, k2), one) and len(one)
    j1, _ = C.find_joints(insts, s.an.cdb, scope, skip=lambda i: i.role not in ("part", "chain"))
    monkeypatch.setattr(C, "SLABS_FROM", 10 ** 12)
    j0, _ = C.find_joints(insts, s.an.cdb, scope, skip=lambda i: i.role not in ("part", "chain"))
    key = lambda js: sorted((j.a, j.b, j.ca, j.cb, j.kind) for j in js)
    assert key(j1) == key(j0)


def test_a_tube_among_four_studs_is_found_by_slabs_too(monkeypatch):
    """The round plate sunk among a round brick's four studs, held by its tube (round 34): found when the close
    pairs are looked for a slab at a time as well - the tree it asks of built then."""
    from brickcad import connect as C
    monkeypatch.setenv("BRICKCAD_DISK_MEMO", "0")
    m.new_model("dish")
    s = m._sess()
    b = s.add("3941", "White")
    p = s.add("6141", "White", at=[0, -8, 0])
    s.add("4740", "White", at=[0, -16, 0])
    insts, owners = s._parts(s.main)
    scope = s.doc().scope
    solid = lambda i: i.role not in ("part", "chain")
    key = lambda js: sorted((owners[j.a], owners[j.b], j.kind) for j in js)
    plain, _ = C.find_joints(insts, s.an.cdb, scope, skip=solid)
    monkeypatch.setattr(C, "SLABS_FROM", 2)
    slabs, _ = C.find_joints(insts, s.an.cdb, scope, skip=solid)
    assert key(slabs) == key(plain)
    assert sorted((a, b_) for a, b_, k in key(plain) if k == "stud").count(tuple(sorted((b, p)))) == 4


def test_a_scene_of_pieces_is_not_said_to_stand_a_negative_distance_from_tipping(tmp_path, monkeypatch):
    """A scene of several pieces is weighed a piece at a time: one on a riser touches no floor, and the whole
    scene's centre of mass against the parts that do touch it is no distance to tip by. review() said of the
    campus "it stands, but only -1330.6 LDU from tipping over"; it says that of a model in one piece only."""
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("two")
    s = m._sess()
    s.add("3001", "Red")
    s.add("3001", "Blue", at=[1000, -100, 0])                 # (on a riser that is not there)
    r = J(m.review())
    assert not any("from tipping over" in x["what"] for x in r["look_at"])
    assert any(x["what"].startswith("the model is in 2 pieces") for x in r["must_fix"])
    assert r["facts"]["stands"] and "tip_margin_ldu" not in r["facts"]
    m.new_model("one")
    s = m._sess()
    s.add("3001", "Red")
    s.add("3001", "Blue", at=[40, -24, 0])                     # (half over the edge of the one under it)
    s.add("3001", "Blue", at=[60, -48, 0])
    r = J(m.review())
    st = J(m.physics())["stability"]
    assert st["stands"] and st["tip_margin_ldu"] < 10 and st["pieces"] == 1
    assert any("from tipping over" in x["what"] for x in r["look_at"])
    assert r["facts"]["tip_margin_ldu"] == st["tip_margin_ldu"]
