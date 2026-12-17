"""Linear actuators as a designer needs them told: one through its whole stroke, whether it holds its load,
an idle one as a rigid link in the motions of the others, and a drive through a lead screw in steps that fit
what the piston moves."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from brickcad import actuate, kinematics, motion
from brickcad import mcp_server as m
from brickcad.session import Session

FIX = Path(__file__).parent / "fixtures"
J = json.loads


def test_an_actuator_that_does_not_hold_its_load_is_named():
    """An excavator an agent built: the side beams that carry the boom's pivot and the hinge of its actuator
    are each on one pin. Every check passed and the knob moved the piston - and the boom sagged wherever the
    screw stood. With every screw still: can the load at the piston's end move against the actuator?"""
    m.open_model(str(FIX / "tracked_excavator.mpd"))
    (row,) = actuate.loads_not_held(m._sess())
    assert (row["input"], row["piston"], row["body"], row["load"]) == ("p338", "p340", "p339", "p143")
    assert row["moves"].startswith("with every screw still, p143 turns against the actuator about a line along")
    assert row["why"][0].startswith("the hinge the actuator's body turns on is not fixed: it is carried by p105")
    assert row["how"]
    look = [x for x in J(m.review())["look_at"] if x["what"].startswith("an actuator does not hold what it pushes")]
    assert len(look) == 1 and [a["load"] for a in look[0]["actuators"]] == ["p143"]
    # actuators on a firm triangle: nothing to say
    for name in ("loader_twin_actuators.mpd", "crane_actuator.mpd", "excavator_arm.mpd", "dump_truck.mpd", "actuator_arm.ldr"):
        m.open_model(str(FIX / name))
        assert actuate.loads_not_held(m._sess()) == [], name


def test_an_actuator_goes_through_its_whole_stroke():
    """How far does the piston go before something ends it, what does it move by how much, how long does a
    hand turn - and does it hold? The bucket's actuator uses a fifth of its stroke: the bucket's linkage is
    out of reach at 20 LDU (its dead point), the same 64 degrees whatever the step."""
    m.open_model(str(FIX / "tracked_excavator.mpd"))
    r = J(m.actuator_stroke("p191"))
    assert (r["ldu_per_turn"], r["stroke_ldu"], r["piston_out_now_ldu"]) == (3.75, 100.0, 0.0)
    assert r["out"]["piston_went_ldu"] == 20.0 and r["out"]["turns_of_its_input"] == pytest.approx(5.33, abs=0.02)
    assert "stretch" in r["out"]["ends"] and r["in"]["ends"] == "the end of its own stroke"
    assert r["reach"]["piston_out_ldu"] == [0.0, 20.0] and "only 20 of the 100 LDU" in r["reach"]["says"]
    bucket = r["moves"][0]
    assert bucket["parts"] == ["p196"] and bucket["sweep_deg"] == pytest.approx(64.4, abs=0.3)
    assert all("the actuator itself" in x["this_is"] for x in r["moves"][1:])
    assert r["holds"]["held"] is True
    train = {x["part"]: x for x in r["turned_through"]}
    assert abs(train["p327"]["turns_per_turn_of_the_screw"]) == pytest.approx(1.0, abs=0.01)
    assert train["p327"]["turns_for_the_whole_stroke"] == pytest.approx(26.7, abs=0.2)
    # the stick's: ended by a part it meets, named; the bucket's input, rolling along on the stick, is no
    # shaft of its train
    r = J(m.actuator_stroke("p182"))
    assert r["out"]["piston_went_ldu"] == pytest.approx(72.7, abs=0.6)
    assert r["out"]["ends"] == "p192 meets p187" and r["out"]["meets"] == [{"a": "p192", "b": "p187"}]
    stick = next(x for x in r["moves"] if "p188" in x["parts"])
    assert stick["sweep_deg"] == pytest.approx(74.5, abs=0.8)
    assert all(abs(x["turns_per_turn_of_the_screw"]) > 0.5 for x in r["turned_through"])
    assert "p142 is no linear actuator of the model" in J(m.actuator_stroke("p142"))["error"]
    assert "no part 'p999'" in J(m.actuator_stroke("p999"))["error"]


def test_a_stroke_whose_way_ran_out_of_time_is_at_least_what_was_gone(monkeypatch):
    """The lift of an official bulldozer: 14 LDU out, where its linkage would stretch, and 20 LDU in when the
    750 seconds of that way ran out, the piston still going - "only 35 of the 100 LDU of stroke can be gone
    as the model stands". A way that the time ended has no end found: what was gone is the least of it."""
    m.open_model(str(FIX / "tracked_excavator.mpd"))
    real = motion.drive

    def drive(s, part, by=0.0, **k):
        # (the way the piston goes out, cut short as the clock would: some of it gone, no end found)
        d = real(s, part, by=by / 8.0, **k)
        if abs((d.get("through_actuator") or {}).get("piston_went_ldu", 0.0)) > 1.0:
            d["stopped"] = {"time_ran_out": True}
        return d

    whole = J(m.actuator_stroke("p182"))
    assert "at_least" not in whole["reach"] and "ends" in whole["out"] and "ends" in whole["in"]
    monkeypatch.setattr(actuate.motion, "drive", drive)
    r = J(m.actuator_stroke("p182", budget=40))
    assert "ends" not in r["out"] and "the 20 seconds for this way ran out" in r["out"]["not_found"]
    assert r["in"]["ends"] == whole["in"]["ends"]
    gone = r["reach"]["piston_out_ldu"][1] - r["reach"]["piston_out_ldu"][0]
    assert 5.0 < gone < 0.5 * whole["out"]["piston_went_ldu"] and r["reach"]["at_least"] is True
    assert r["reach"]["says"] == (f"at least {gone:.0f} of the 100 LDU of stroke: the way out has no end found (the "
                                  f"seconds ran out first: a larger budget), so how much further the piston goes "
                                  f"there is not known")


def test_an_idle_actuator_is_a_rigid_link_in_anothers_motion():
    """The stick's knob turned and the stick stopped after 5 degrees: "p191 is at the end of its travel" - the
    bucket's actuator, drawn with its piston in. Its input rolls on a standing gear as the stick swings, which
    passed for "its input is turned" as long as the shafts that stood still at first were held there for the
    question. Nothing turns that input: the actuator stays the length it has, and the stick goes on.
    (And nothing turns the boom's: with the bucket's actuator rigid the motion that is left would turn that
    screw too - it is asked about as well, and is the second rigid link.)"""
    m.open_model(str(FIX / "tracked_excavator.mpd"))
    m.shift("p286", "p283")                                                # ring A in the stick's gear
    d = J(m.drive("p287", by=3600))
    assert d["done"] == 3600.0 and d["reached"] and "stopped" not in d
    assert [a["piston"] for a in d["driver"]["actuators_held_by_their_screws"]["actuators"]] == ["p191", "p340"]
    ta = d["through_actuator"]
    assert ta["input"] == "p182" and ta["piston_went_ldu"] == 37.5 and ta["input_turned_turns"] == pytest.approx(10.0, abs=0.02)
    stick = next(r for r in d["moves"] if "p188" in r["parts"])
    bucket = next(r for r in d["moves"] if "p196" in r["parts"])
    assert stick["turned"] == pytest.approx(38.0, abs=0.4) and bucket["turned"] == stick["turned"]


def test_a_drive_through_a_screw_takes_steps_that_fit_what_it_moves():
    """A linear actuator takes 27 turns of its input for its stroke: at a degree of the input a step, five
    turns were 1,800 steps of a hundredth of a degree of the bucket each. The step is the one that takes the
    fastest link half a degree - and where the piston stands after it is the same."""
    s = Session.open(str(FIX / "tracked_excavator.mpd"))
    ends = []
    for kw in ({}, {"step": 2.0}):
        got = {}
        d = motion.drive(s, "p191", 1800, collisions=False, probe=lambda **k: got.update(k), **kw)
        fr, g, owners = got["frames"], got["g"], got["owners"]
        sc = next(x for x in g.screws if owners[x.pb] == "p191")
        (Ra, ta), (Rb, tb) = g._pose(fr[-1][1], sc.a), g._pose(fr[-1][1], sc.b)
        went = float(((Rb @ sc.p + tb) - (Ra @ sc.p + ta)) @ kinematics._unit(Ra @ sc.u + Rb @ sc.u))
        step = max(math.degrees(fr[i + 1][0] - fr[i][0]) for i in range(len(fr) - 1))
        ends.append((len(fr), step, d["done"], went, next(r["turned"] for r in d["moves"] if "p196" in r["parts"])))
    (n, step, done, went, bucket), (n2, step2, done2, went2, bucket2) = ends
    assert n < 120 and 20.0 < step < 45.0 and (n2, round(step2, 6)) == (901, 2.0)
    assert done == done2 == 1800.0 and went == pytest.approx(18.75, abs=2e-3) and went2 == pytest.approx(18.75, abs=2e-3)
    assert bucket == bucket2


def test_the_short_way_along_a_motion_is_the_way_it_can_go():
    """mechanism() follows each motion a short way to say what swings and what slides in what. An arm on an
    actuator drawn with its piston in: the positive way pushes the piston further in, the sweep ended where it
    began, and the piston's row lost its `slides_in` - once a slider was no longer let pass a twentieth of an
    LDU beyond its end. The short way is then the other way."""
    m.open_model(str(FIX / "actuator_arm.ldr"))
    mech = J(m.mechanism())
    (piston,) = [r for r in mech["motions"][0]["moves"] if r.get("slides_in")]
    assert piston["slides_in"] == {"against": "p5", "along": [0.0, -0.8, 0.6], "stroke": "travel() of the driver gives it"}
    assert set(piston["parts"]) == {"p6", "p11"}


def test_a_stroke_ends_on_the_turn_whatever_the_step():
    """The 60 LDU of a small actuator are 20 turns of its input, and a drive through a screw is taken in
    steps of an eighth of a turn. The nut of an actuator that swings as it works ran ahead of its screw by a
    thousandth of a degree of thread a step, the end of the stroke was found to a thousandth of a step of
    84 degrees - and the travel read [-7199.8, 0]. A pose says where a nut is on its screw: it is brought
    there in every one, and the last piece of a step is gone to where the slider's end is."""
    s = Session.open(str(FIX / "actuator_arm_one_part.ldr"))
    assert motion.travel(s, "p5", about="p5")["range"] == [-7200.0, 0.0]
    for kw in ({}, {"step": 30.0}):
        got = {}
        d = motion.drive(s, "p5", -7300.0, about="p5", collisions=False, probe=lambda **k: got.update(k), **kw)
        fr, g = got["frames"], got["g"]
        (sc,) = g.screws
        assert d["done"] == -7200.0 and "end of its travel" in d["stopped"]["why"]
        for _, T, _ in fr[::max(1, len(fr) // 12)] + [fr[-1]]:
            assert float(np.abs(g._screw_gaps(T)).max()) < 1e-6           # the thread, in every pose
        (Ra, ta), (Rb, tb) = g._pose(fr[-1][1], sc.a), g._pose(fr[-1][1], sc.b)
        out = float(((Rb @ sc.p + tb) - (Ra @ sc.p + ta)) @ kinematics._unit(Ra @ sc.u + Rb @ sc.u))
        assert abs(out) == pytest.approx(60.0, abs=1e-6)                  # on the end of the stroke
        assert math.degrees(fr[-1][0]) == pytest.approx(-7200.0, abs=0.005)


def test_free_for_an_instant_is_not_loose():
    """The joints of a model drawn by hand are a hair off, and by the numbers a load then moves against its
    actuator with every screw still - by a millionth of what the machine slews. Of 25 official sets with
    actuators five were named for that. A load is loose when it gets somewhere: followed a little way with
    every screw still, the boom that sags goes on, and what a screw holds stays where it is."""
    m.open_model(str(FIX / "tracked_excavator.mpd"))
    s = m._sess()
    mech, insts, owners, rep, mname = motion.build(s, None, None)
    ids = {v: k for k, v in enumerate(owners)}
    g = mech.group_of(mech.body_of(ids["p143"]))
    scs = [sc for sc in g.screws if sc.rel is not None]
    body = lambda p: mech.body_of(ids[p])
    # the boom on its module: free about the pin either side of it, whatever the screws do
    held = g.held
    try:
        g.held = list(held) + [sc.rel for sc in scs]
        J, _, G, _ = g.build({})
        N = g._null(np.vstack([J, G, g._held_rows({})]))
    finally:
        g.held = held
    k, kb = g.col[body("p143")], g.col[body("p339")]
    v = N @ (N[k:k + 3] - N[kb:kb + 3])[0]                  # a motion with the screws still that turns it
    assert actuate._really_goes(g, mech, v, body("p143"), body("p339"), scs) >= actuate.GOES
    # the stick is moved by its screw alone: the same question of the motion that works that screw
    stick = next(sc for sc in scs if owners[sc.pa] == "p182")
    drv = next(d for d in g.drivers() if body("p188") in (d["a"], d["b"]) and d["mode"] == "turn"
               and mech.body_of(stick.pb) not in (d["a"], d["b"]))
    V, _ = g.velocity({}, drv)
    k, kb = g.col[body("p188")], g.col[mech.body_of(stick.pc)]
    assert V is not None and float(np.abs(V[k:k + 3] - V[kb:kb + 3]).max()) > 1.0     # (it does turn against it)
    assert actuate._really_goes(g, mech, V, body("p188"), mech.body_of(stick.pc), scs) == 0.0


def test_a_piston_set_by_eye_is_still_its_actuators(tmp_path):
    """An official model has its actuators as their pieces - a body, the input in its end, a piston in its
    bore - each wherever the builder of the file put it, the numbers written to three places. The piston's own
    place is its head, far out: turned one degree about the body's end to meet the hole it is pinned in, it
    stands 4 LDU off the bore's line. At 1.5 LDU and one degree let pass, the two actuators that tilt 42131's
    blade (1.7 LDU off) and both of 42114's (1.2 degrees) were no actuators: their pistons loose parts, the
    blade free to nod. Now: 1.5 LDU and what a turn of 0.02 about the body's end makes of it out there, and
    three degrees of direction."""
    def model(deg, about="end", side=0.0, out=50.0):
        a = math.radians(deg)
        c, s = math.cos(a), math.sin(a)
        far = 170.0 + out
        at = (side, -far * s, far * c) if about == "end" else (side, 0.0, far)
        p = tmp_path / f"act_{deg}_{about}_{side}.ldr"
        p.write_text("0 An actuator in its pieces\n"
                     "1 25 0 0 0 0 1 0 -1 0 0 0 0 1 47157.dat\n"
                     "1 16 0 0 0 1 0 0 0 1 0 0 0 1 62271c01.dat\n"
                     f"1 72 {at[0]:.3f} {at[1]:.3f} {at[2]:.3f} 1 0 0 0 {c:.3f} {-s:.3f} 0 {s:.3f} {c:.3f} 62274c01.dat\n")
        return motion.build(Session.open(str(p)), None, None)[0]
    for deg, about in ((0.0, "end"), (1.2, "end"), (2.0, "head")):
        (sc,) = model(deg, about).screws
        assert sc.out[1] == 100.0 and sc.out[0] == pytest.approx(50.0, abs=0.2), (deg, about)
        assert sc.rel is not None and sc.rel.kind == "cyl" and sc.rel.lim is not None
    assert model(2.5, "end").screws == []                   # 9.6 LDU off the bore's line out there
    assert model(5.0, "head").screws == []                  # not along the bore
    assert model(0.0, side=12.0).screws == []               # nor in it: beside it


def test_a_hold_the_motion_comes_to_go_against_is_let_go_on_the_way(monkeypatch):
    """A second excavator an agent built: the boom's actuator lies almost along the boom (the boom swings 4.3
    degrees in two turns of the knob, the actuator 4.2), and where the stroke begins the eye of its piston
    stands still on the boom's beam - a joint held for not being needed. From there on it turns, a ten
    thousandth of the knob's turning. Held, it was fought at every step: each pull back onto the joints took
    all its rounds, 25 of the stroke's 27 turns were followed in the 30 seconds a stroke has, and the reply was
    "0.99 turns: the time ran out". A sweep lets go of the hold where the pull back first drags."""
    m.open_model(str(FIX / "tracked_excavator_2.mpd"))
    builds, rounds = [0], []
    build, project = kinematics.Group.build, kinematics.Group.project

    def counted(self, T):
        builds[0] += 1
        return build(self, T)

    def timed(self, T, drv, hold=(), iters=12):
        k = builds[0]
        out = project(self, T, drv, hold, iters)
        rounds.append(builds[0] - k)
        return out

    monkeypatch.setattr(kinematics.Group, "build", counted)
    monkeypatch.setattr(kinematics.Group, "project", timed)
    d = m._sess().drive("p283", 360.0 * 8, collisions=False, budget=120.0)
    assert d["reached"] and d["done"] == pytest.approx(2880.0)
    (piston,) = [r for r in d["moves"] if r.get("slides_in")]
    assert piston["slides_in"]["piston_out_ldu"] == pytest.approx([0.0, 30.0], abs=0.05)
    assert len(rounds) > 100
    # (five that take longer and longer as the hold comes to be fought, the last of them all its rounds: there
    # the hold is let go. It was every other pull back from then on, 13 builds each.)
    assert sum(1 for n in rounds if n > 6) <= 8, sorted(rounds)[-12:]
    assert sum(1 for n in rounds if n > 12) <= 2


def test_a_push_on_one_actuators_load_does_not_go_through_anothers_screw():
    """The second excavator, its stick pushed by hand. The stick's own actuator is an idle screw, a rigid link
    - and with it rigid the stick can still turn if the whole arm does, on the boom's actuator. The first
    motion had not touched that screw, so it was not asked about: the push "went -5 degrees", the boom's
    piston 8.7 LDU out and its knob 280 degrees round; the other way it was "stopped: the boom's actuator is
    at the end of its travel". A screw is asked about in whatever motion is left: none of the three has
    anything to turn it, and the stick is held by its own."""
    m.open_model(str(FIX / "tracked_excavator_2.mpd"))
    for by, push in ((-5, True), (5, True), (-5, False)):
        d = J(m.drive("p296", by=by, push=push))
        assert d["done"] == 0.0 and not d["reached"] and "stopped" not in d
        assert d["locked"].startswith("an actuator's screw holds it: p296 is moved by the piston p292")
        assert d["held_by_actuator"]["piston"] == "p292"
    assert J(m.drive("p257", by=-5, push=True))["held_by_actuator"]["piston"] == "p283"     # the boom, as before
    assert J(m.drive("p314", by=5, push=True))["held_by_actuator"]["piston"] == "p309"      # the bucket
    d = J(m.drive("p474", by=720))                                         # and the knob still raises the boom
    assert d["done"] == 720.0 and d["reached"]
