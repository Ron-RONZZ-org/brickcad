import numpy as np
from brickcad import mcp_server as m


def test_seats_names_the_part_blocking_a_better_seat():
    m.new_model("blk")
    s = m._sess()
    beam = s.add("32524", 14, m=np.eye(4))                       # 7L beam, holes along z
    p1 = s.attach("2780", 0, onto=[beam], seat=s.seats("2780", color=0, onto=[beam])[0])
    pins = [p1]
    for dz in (-20.0, -40.0):                                     # two more pins in the next holes
        P = s.find(p1).m.copy(); P[2, 3] += dz
        pins.append(s.add("2780", 0, m=P))
    three = s.seats("32523", color=14, to=[f"{p}:c0" for p in pins], to_all=True)   # a 3L beam on all three
    assert three
    M = three[0].m
    zs = [s.find(p).m[2, 3] for p in pins]
    B = np.eye(4); B[:3, 3] = [M[0, 3], M[1, 3] - 10, min(zs) - 15]   # a stray brick over its end
    junk = s.add("3005", 4, m=B)
    ss = s.seats("32523", color=14, onto=pins)
    info = s.seats_info.get("blocked")
    assert info and info["blocked_by"][0]["part"] == junk and info["joints"] == 3, (
        [len(x.joints) for x in ss], s.seats_info)


def test_open_connectors_lists_free_holes_and_pin_ends():
    import json
    m.new_model("oc")
    s = m._sess()
    beam = s.add("32524", 14, m=np.eye(4))
    pin = s.attach("2780", 0, onto=[beam], seat=s.seats("2780", color=0, onto=[beam])[0])
    rows = json.loads(m.open_connectors([0, 0, 0], 80, "pin hole"))["connectors"]
    assert len([r for r in rows if r["id"].startswith(beam + ":")]) == 6      # 7 holes, one has the pin
    free_pin = [r for r in json.loads(m.open_connectors([0, 0, 0], 80, "pin"))["connectors"] if r["id"] == f"{pin}:c0"]
    assert free_pin and 18 <= free_pin[0]["free"] <= 24                     # the end sticking out


def test_turn_a_rigid_group_on_a_shared_hinge():
    # two uprights on one axle, tied together by a joiner: turning one about the axle turns the group
    from pathlib import Path
    from brickcad.session import Session
    s = Session.open(Path(__file__).parent / "fixtures" / "cab_hinge.mpd")
    r = s.turn("p53.p39", "p53.p32", 30.0)
    assert {"p53.p39", "p53.p43", "p53.p40"} <= set(r["moved"]) and r["verdict"]["ok"]   # ids as the main model names them


def test_close_loop_solves_a_four_bar_linkage():
    # 9390 step 12: a thin beam hanging on an axle and the cab uprights on another must meet at one hole line
    import json
    from pathlib import Path
    from brickcad import mcp_server as m
    m.open_model(str(Path(__file__).parent / "fixtures" / "linkage_9390.mpd"))
    r = json.loads(m.seats("32073", "71", to=["p55:c2", "p53.p39:c0"], to_all=True))
    assert r["n"] == 0 and "close_loop(" in r.get("close_loop", ""), r
    listed = json.loads(m.close_loop("p55:c2", "p53.p39:c0"))       # two mirror branches: nothing turned yet
    assert "turned" not in listed and len(listed["solutions"]) == 2, listed
    out = json.loads(m.close_loop("p55:c2", "p53.p39:c0", solution=0))
    degs = sorted(round(t["degrees"], 1) for t in out["turned"])
    assert degs == [-59.4, 8.0] and out["off_axis"] < 0.1 and not out["verdict"]["collisions"], out
    a = json.loads(m.attach("32073", "71", to=["p55:c2", "p53.p39:c0", "p53.p43:c0"], to_all=True))
    assert a["verdict"]["ok"], a
