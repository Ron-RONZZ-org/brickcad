import json
import numpy as np
import pytest
from brickcad import mcp_server as m


def test_link_spans_two_balls_and_swing_distance():
    m.new_model("bl")
    s = m._sess()
    # two towballs on axles, 160 LDU apart along z (balls along -x from their axle ends)
    a = s.add("2736", 71, m=np.eye(4))
    M = np.eye(4); M[:3, 3] = [0, 0, 160]
    b = s.add("2736", 71, m=M)
    ss = s.seats("32293", color=0, to=[f"{a}:c1", f"{b}:c1"], to_all=True)
    assert ss, "a 160-LDU link should span two balls 160 apart"
    st = ss[0]
    assert {j.to if hasattr(j, "to") else j["to"] for j in st.joints} >= set() and len(st.joints) == 2
    # the cups face the balls' stems (from part origin to ball): socket axis -Y
    cup = st.m[:3, :3] @ np.array([0, -1.0, 0])
    stem = s.find(a).m[:3, :3] @ np.array([-12.0, 0, 0])
    assert cup @ stem / np.linalg.norm(stem) > 0.9


def test_flexible_axle_bends_between_two_holes():
    m.new_model("fa")
    s = m._sess()
    R = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float)       # 1/2 pins pointing up
    A = np.eye(4); A[:3, :3] = R
    B = A.copy(); B[0, 3] = 80
    a, b = s.add("4274", 1, m=A), s.add("4274", 1, m=B)
    r = json.loads(m.flex("flex_axle_7", f"{a}:c1", f"{b}:c1"))
    assert r["length_ldu"] == pytest.approx(140, abs=0.5) and r["segments"] == 27
    sub = s.models[s._model_name(r["submodel"])]
    ys = [ref.m[1, 3] for ref in sub.refs]
    assert min(ys) < -25                                           # it arches up over the gap
    C = A.copy(); C[0, 3] = 300
    far = s.add("4274", 1, m=C)
    assert "error" in json.loads(m.flex("flex_axle_7", f"{a}:c1", f"{far}:c1"))


OMR42044 = __import__("pathlib").Path(__file__).parents[1] / "corpus" / "omr" / "42044-1.mpd"


@pytest.mark.skipif(not OMR42044.exists(), reason="OMR copy of 42044")
def test_swing_to_distance_closes_the_42044_four_bar():
    # the step-8 arm (an axle turning in a beam, two thin beams and a towball on it) turned off, then closed
    # again so its ball is 160 LDU from the step-4 ball: back to the official angle
    from brickcad.session import Session
    o = Session.open(OMR42044)
    m.new_model("fb")
    s = m._sess()
    ids = {}
    for r in o.models[o.main].refs[:44]:
        if r.id != "p35":
            ids[r.id] = s.add(r.name, r.color, m=r.m, step=r.step)
    ball0 = s.find(ids["p30"]).m[:3, 3].copy()
    s.turn(ids["p26"], ids["p7"], 40.0)
    r = s.swing_to(ids["p26"], ids["p7"], f"{ids['p13']}:c1", distance=160)
    assert abs(r["turned"] + 40.0) < 0.1
    assert np.linalg.norm(s.find(ids["p30"]).m[:3, 3] - ball0) < 0.5


def test_link_on_one_tow_ball_takes_the_asked_orientation():
    """42057 step 25: a 9L link's cup on a tow-ball pin under a beam. Held by one ball it turns any way: the
    poses along the connectors' axes all ran into the ball's stem ("all 4 candidate seats collide"), and
    align= found nothing. Now the asked orientation is built about the ball."""
    import json
    import numpy as np
    from brickcad import mcp_server as m
    m.new_model("ball")
    s = m._sess()
    beam = s.add("32523", 15, m=np.eye(4))
    hole = next(c.split()[0] for c in json.loads(m.connectors(beam))["connectors"] if c.split()[1:3] == ["pin", "hole"])
    pin = json.loads(m.attach("6628", "Black", onto=[beam], to=[f"{beam}:{hole}"]))["id"]
    ball = next(c.split()[0] for c in json.loads(m.connectors(pin))["connectors"] if c.split()[1] == "ball")
    r = json.loads(m.seats("32293", "Black", to=[f"{pin}:{ball}"], using=[1]))
    assert r["n"] >= 1, r
    ax = np.array(json.loads(m.inspect_part(pin))["rot"]).reshape(3, 3) if False else None
    # the link's length (local z) along world x, whatever way the pin points
    a = json.loads(m.attach("32293", "Black", to=[f"{pin}:{ball}"], using=[1], align=[[0, 0, 1], [1, 0, 0]]))
    assert a.get("id") and a["verdict"]["ok"] and pin in a["verdict"]["joined"], a
    z = s.find(a["id"]).m[:3, :3] @ np.array([0, 0, 1.0])
    assert z @ np.array([1.0, 0, 0]) > 0.97
