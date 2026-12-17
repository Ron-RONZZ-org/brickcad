"""The room of what moves (brickcad.room): a motion's travel noted in the model, what comes to stand in its way
named when it is placed and when the model is looked over, and what is put on a moving part taken along."""
import json
from pathlib import Path

import pytest

from brickcad import mcp_server as m
from brickcad import room

FIX = Path(__file__).parent / "fixtures"
J = json.loads
SWING = "p3 turned against p2"


@pytest.fixture(autouse=True)
def _own_cache(tmp_path, monkeypatch):
    """The kept poses of a test go into its own folder, not beside the parts library's cache."""
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    monkeypatch.setattr(room, "_cache_file", lambda s, model=None: tmp_path / "rooms.pkl")


def _door():
    """A door (p3) in its frame (p2) on a baseplate (p1): it opens 152 degrees."""
    m.new_model("door")
    base = J(m.add_part("3811", "2", at=[0, 0, 0]))["id"]
    frame = J(m.attach("60596", "15", onto=[base]))["id"]
    door = J(m.attach("60616b", "70", onto=[frame]))["id"]
    assert (base, frame, door) == ("p1", "p2", "p3")
    return base, frame, door


def test_a_doors_swing_is_noted_and_what_stands_in_it_is_named(tmp_path):
    base, frame, door = _door()
    assert J(m.room())["noted"] == 0 and "room(keep=True)" in J(m.room())["says"]
    k = J(m.room(keep=True))
    assert k["noted"] == 1 and k["motions"][0]["motion"] == SWING and k["motions"][0]["travel"] == [0.0, 152.0]
    assert k["motions"][0]["high_end"] == "meets: p2 and p3" and "floor" not in k        # (no vehicle: no floor)
    again = J(m.room(keep=True))
    assert again["noted"] == 0 and again["in_all"] == 1 and again["noted_before"][0]["travel"] == [0.0, 152.0]
    r = J(m.room())
    assert r["ok"] and r["motions"] == [dict(motion=SWING, what="60616b Door 1 x 4 x 6 Smooth with Chamfer",
                                             unit="degrees", noted=[0.0, 152.0], now=[0.0, 152.0], free=True)]
    # a brick where the door comes on its way open: no collision as the model stands, and said when it is placed
    b = J(m.attach("3003", "4", onto=[base], near=[-310, -24, 220]))
    v = b["verdict"]
    assert v["ok"] and v["collisions"] == []
    (hit,) = v["in_the_room_of"]
    assert (hit["part"], hit["motion"], hit["meets"], hit["unit"]) == (b["id"], SWING, door, "degrees")
    assert 30 <= hit["at"] <= 50 and "in_the_room_of" in v["room_says"]
    r = J(m.room())
    (row,) = r["motions"]
    assert not r["ok"] and not row["free"] and row["now"][0] == 0.0 and 30 <= row["now"][1] <= 50
    assert row["in_its_room"] == [dict(part=b["id"], meets=door, from_=row["now"][1])]
    assert "1 noted motion no longer has the travel noted" in r["says"]
    # ... and the review will not pass it
    rv = J(m.review())
    (must,) = [x for x in rv["must_fix"] if "motions noted with their travel" in x["what"]]
    assert must["motions"][0]["in_its_room"][0]["part"] == b["id"] and not rv["ok"]
    # asked of a part that is not placed
    q = J(m.room(part="3003", at=[-310, -24, 220]))
    assert not q["clear"] and q["in_the_room_of"][0]["motion"] == SWING and q["in_the_room_of"][0]["travel"] == [0.0, 152.0]
    assert J(m.room(part="3003", at=[-100, -24, 20]))["clear"]
    # the note is the model's: saved with it, there when it is opened again
    out = tmp_path / "door.ldr"
    m.save_model(str(out))
    assert "0 !BRICKCAD ROOM p3 p2 turn 0 152 0 60616b Door 1 x 4 x 6 Smooth with Chamfer" in out.read_text()
    m.open_model(str(out))
    r = J(m.room())
    assert r["noted"] == 1 and not r["ok"] and r["motions"][0]["in_its_room"][0]["part"] == b["id"]
    # the brick out of the way: free again; undo brings the note back with the model
    m.remove_part(b["id"])
    assert J(m.room())["ok"] and "noted_motions" in J(m.review())["facts"]
    f = J(m.room(forget=[door]))
    assert f["forgotten"] == [SWING] and J(m.room())["noted"] == 0
    assert J(m.room(forget=["p99"]))["forgotten"] == []
    m.undo()
    assert J(m.room())["noted"] == 1


def test_what_is_put_on_a_moving_part_goes_with_it():
    base, frame, door = _door()
    J(m.room(keep=True))
    # a column of bricks that the door's leaf meets at 76 degrees
    b = J(m.attach("3005", "4", onto=[base], near=[-300, -24, 240]))
    col = [b["id"]]
    for _ in range(4):
        col.append(J(m.attach("3005", "4", onto=[col[-1]]))["id"])
    assert b["verdict"]["in_the_room_of"][0]["at"] == 76.0
    # a knob on the door's handle: it is the door's now - and it reaches the column before the leaf does
    knob = J(m.attach("4073", "14", onto=[door]))
    v = knob["verdict"]
    assert v["goes_with"] == [SWING] and v["collisions"] == [] and "in_the_room_of" not in v
    met = v["on_its_way_meets"]
    assert {r["meets"] for r in met} <= set(col) and all(r["part"] == knob["id"] and r["at"] == 64.0 for r in met)
    assert "goes_with" in v["room_says"] and "on_its_way_meets" in v["room_says"]
    # its poses are kept with the door's: what is laid where the knob comes is in the door's room
    (sw,) = [x for x in room.swept(m._sess()) if not x.error]
    assert [o for o, _, _ in sw.ids] == [door, knob["id"]] and sw.added == {knob["id"]}
    r = J(m.room())                                   # (driven anew, contacts looked at: something was put on it)
    (row,) = r["motions"]
    assert not row["free"] and 55 <= row["now"][1] <= 66
    assert {x["meets"] for x in row["in_its_room"]} >= {knob["id"]} or {x["part"] for x in row["in_its_room"]} >= {knob["id"]}
    # taken off again, it is taken out of the kept poses
    m.remove_part(knob["id"])
    (sw,) = [x for x in room.swept(m._sess()) if not x.error]
    assert [o for o, _, _ in sw.ids] == [door] and sw.added == set()
    # a part that holds the door to what stands is said as such
    for c in col:
        m.remove_part(c)
    assert J(m.room())["ok"]


def test_a_wheel_at_full_lock_has_its_room():
    """A small car with steering: its front tyres go through more room than they stand in. A part laid in that
    room is named, and cover() says it of its panels."""
    m.open_model(str(FIX / "steer_car.mpd"))
    k = J(m.room(keep=True))
    assert k["noted"] == 5 and k["motions"][0]["travel"] == [-28.0, 28.0] and len(k["floor"]["studs"]) == 20
    steer = k["motions"][0]["motion"]
    r = J(m.room())
    assert r["ok"] and [w["tyre"] for w in r["wheels"]] == ["p30", "p36"]
    w = r["wheels"][0]
    assert w["moved_by"] == [steer] and w["comes_up_studs"] == 0.0            # (no springs on this one)
    lo, hi = w["goes_through"]
    assert lo[2] < -118 - 8 and hi[2] > -42 + 8 and lo[0] < 73 - 20           # further than where it stands
    # (the four that only turn in themselves go through no room but their own)
    assert sum(1 for x in r["motions"] if x.get("turns_in_itself")) == 4
    # a brick ahead of the tyre, clear of it as it stands
    q = J(m.room(part="3004", at=[90, 0, -134]))
    (hit,) = q["in_the_room_of"]
    assert (hit["motion"], hit["meets"], hit["is_a"]) == (steer, "p30", "58090") and "as_it_stands" not in hit
    assert 0 < abs(hit["at"]) <= 28 and J(m.room(part="3004", at=[90, 0, -178]))["clear"]
    # a panel beside the wheel: those that lie in the wheel's room are said, and are not counted as ready
    c = J(m.cover(corners=[[113, -48, -148], [113, -48, -12], [113, 38, -12], [113, 38, -148]], outward="+x", limit=5))
    rows = c["panels"]
    in_room = [x for x in rows if x.get("in_the_room_of")]
    assert in_room and all(x["in_the_room_of"][0]["meets"] == "p30" for x in in_room)
    assert c["can_be_laid_as_they_lie"] == sum(1 for x in rows if x.get("pins_ready", 0) >= 2 and not x.get("runs_into")
                                               and not x.get("in_the_room_of"))
    assert "in_the_room_of: a noted motion comes to where the panel would lie" in c["read"]
    # (the tyre it would run into as the model stands is runs_into's, not the room's)
    assert all(not any(h.get("as_it_stands") and h["meets"] in (x.get("runs_into") or []) for h in x["in_the_room_of"])
               for x in in_room)


def test_two_motions_of_one_wheel_and_the_floor_under_a_body():
    """A front wheel of the super car's chassis: its steering and its spring. Lock and bump together take it
    further than either - and a car's profile says how far its tyres come up, over the floor it stands on."""
    m.open_model(str(FIX / "supercar_chassis.mpd"))
    s = m._sess()
    recs = room.rooms(s)
    for line in ("0 !BRICKCAD ROOM p55 p13 turn -65 65 0 32073 Technic Axle 5",
                 "0 !BRICKCAD ROOM p28 p28 slide -20 0 0 4254 Technic Shock Absorber 6.5L"):
        key, rec = room.parse(line)
        recs[key] = rec
    s.model(None).floor = room._line_of_top(s)
    sws = room.swept(s)
    assert [x.title() for x in sws] == ["p55 turned against p13", "p28 slid",
                                        "p28 slid, with p55 turned against p13 at -65",
                                        "p28 slid, with p55 turned against p13 at 65",
                                        "p55 turned against p13, with p28 slid at -20"]
    r = J(m.room(thorough=True))
    assert r["ok"] and [x["free"] for x in r["two_at_once"]] == [True, True, True]
    tyre = {w["tyre"]: w for w in r["wheels"]}
    assert tyre["p31"]["comes_up_studs"] == 2.5 and tyre["p31"]["moved_by"] == ["p55 turned against p13", "p28 slid"]
    assert tyre["p45"]["comes_up_studs"] == 0.0                          # (the other front wheel: only steered here)
    assert J(m.room())["ok"]                                            # (not driven again: nothing was put on them)
    # over the tyre, within its bump: said with the spring's travel there
    lies = dict(part="64392", rot=[0, -1, 0, -1, 0, 0, 0, 0, -1])           # (a panel lying flat, as cover() lays it)
    (hit,) = J(m.room(at=[160, -136.9, -210], **lies))["in_the_room_of"]
    assert (hit["motion"], hit["meets"], hit["at"], hit["unit"]) == ("p28 slid", "p31", -6.5, "ldu")
    # two studs higher: only lock and bump together reach it
    far = J(m.room(at=[160, -176.9, -210], **lies))["in_the_room_of"]
    assert far and all("with" in h for h in far)
    assert J(m.room(at=[160, -216.9, -210], **lies))["clear"]
    # the profile of a car: the floor under its top line, and each tyre's way up
    st = J(m.describe_model(like="car"))["style"]
    top = st["top_line"]
    assert len(top["floor"]) == len(top["here"]) == 16 and "above_the_floor_studs" in top
    # ... and what line that floor lets a body have: as much of it as high as the roof as on the sets, the nose
    # higher than any of theirs - which is the chassis', and said
    low = top["a_stud_above_the_floor"]
    assert (low["as_high_as_the_roof"], low["lower_end_in_wheels"]) == (0.55, 1.46)
    assert low["theirs"] == dict(as_high_as_the_roof=[0.263, 0.671], lower_end_in_wheels=[0.91, 1.42])
    assert low["here"]["lower_end_in_wheels"] == 1.32 and "flush with it and not on it" in low["says"]
    wh = {w["tyre"]: w for w in st["wheels"]}
    assert wh["p31"]["comes_up_studs"] == 2.5 and "nothing_over_it" in wh["p31"]
    # laid where only lock and bump together come: each motion alone has its travel, the pairs have not
    m.add_part("64392", "Red", at=[160, -176.9, -210], rot=lies["rot"])
    r = J(m.room())
    assert not r["ok"] and all(x["free"] for x in r["motions"]) and not all(x["free"] for x in r["two_at_once"])
    assert r["says"].startswith("each noted motion has its travel when it goes alone; ")
    m.undo()
    # laid lower, in the spring's way: one motion lost its travel - the pairs are no motions of their own
    m.add_part("64392", "Red", at=[160, -136.9, -210], rot=lies["rot"])
    r = J(m.room())
    assert [x["motion"] for x in r["motions"] if not x["free"]] == ["p28 slid"]
    assert r["says"].startswith("1 noted motion no longer has the travel noted (and ")
    (must,) = [x for x in J(m.review())["must_fix"] if "motions noted with their travel" in x["what"]]
    assert must["what"].startswith("1 of the motions noted with their travel no longer has it (and ")


def test_a_noted_motion_whose_part_only_turns_in_its_holes_now_is_no_must_fix(tmp_path):
    """A round lamp on the axle of an axle pin, its turning noted; then the lamp is changed for another kind
    and the pin is all that is left of the motion: "a pin or axle that only turns in its holes". That was "1
    of the motions noted with their travel no longer has it" and a must-fix of review() - four tail lights a
    designer had changed on a super car's body. Nothing goes with the pin: it goes through no room but its
    own, and the reply says how the note is dropped."""
    import shutil
    f = tmp_path / "lamp.ldr"
    shutil.copy(FIX / "lamp_on_an_axle_pin.ldr", f)
    m.open_model(str(f))
    (noted,) = J(m.room(keep=True))["motions"]
    assert (noted["motion"], noted["travel"]) == ("p2 turned against p1", "goes on round")
    m.remove_part("p3")
    # (the poses kept for the motion are of the pin alone and stand as they were: asked in a new session - as
    # after the model was saved and opened again - the motion is followed anew)
    m._sess().__dict__.pop("_room_swept", None)
    (tmp_path / "rooms.pkl").unlink(missing_ok=True)
    r = J(m.room())
    (row,) = r["motions"]
    assert r["ok"] and row["free"] and row["turns_in_itself"] and row["now"] == "goes on round"
    assert row["moves_nothing_now"] == ('p2 only turns in its holes now, and nothing goes with it: '
                                        'room(forget=["p2"]) drops the note')
    assert not [x for x in J(m.review())["must_fix"] if "motions noted" in x["what"]]
    # (forgotten by the name room() prints as well as by the driver's id: a designer handed the name back)
    assert J(m.room(forget=["p3 turned"]))["forgotten"] == [] and "p2 turned against p1" in J(m.room(forget=["p3 turned"]))["says"]
    assert J(m.room(forget=["p2 turned against p1"]))["forgotten"] == ["p2 turned against p1"] and J(m.room())["noted"] == 0


def test_the_floor_is_the_chassis_line_and_stays_when_a_body_is_on(tmp_path):
    """The floor is the line of the chassis' top, for a body's line to be set against. keep="again" took it
    anew with the motions: with a body on, the floor was the body itself, and a delivered car's top lay "0.2
    studs above the floor" from end to end. It carries the number of parts it was noted on, stays when the
    model has grown by a quarter since, is taken anew by keep="floor" alone - and describe_model says when
    nothing was built on it."""
    m.open_model(str(FIX / "steer_car.mpd"))
    k = J(m.room(keep=True))
    n = k["floor"]["noted_on_parts"]
    assert n == room._n_parts(m._sess()) and "kept" not in k["floor"]
    for i in range(n // 3 + 2):                                             # a "body": a pile of bricks over it
        m.add_part("3001", "Red", at=[0, -200 - 24 * i, 0])
    k2 = J(m.room(keep="again"))
    assert k2["floor"]["studs"] == k["floor"]["studs"] and k2["floor"]["noted_on_parts"] == n
    assert f"noted on {n} parts" in k2["floor"]["kept"] and 'keep="floor"' in k2["floor"]["kept"]
    # saved and opened again: the count is kept with the line
    m.save_model(str(tmp_path / "car.mpd"))
    m.open_model(str(tmp_path / "car.mpd"))
    assert m._sess().model(None).floor["parts"] == n
    k3 = J(m.room(keep="floor"))
    assert k3["floor"]["noted_on_parts"] == room._n_parts(m._sess()) > n
    assert max(k3["floor"]["studs"]) > max(k["floor"]["studs"]) + 5
    # a car's profile says when nothing was built on the floor since it was noted (a larger car: it has a profile)
    m.open_model(str(FIX / "supercar_chassis.mpd"))
    s = m._sess()
    n = room._n_parts(s)
    s.model(None).floor = dict(room._line_of_top(s), parts=n)
    top = J(m.describe_model(like="car"))["style"]["top_line"]
    assert top["floor_noted_on_parts"] == n and "against itself" in top["floor_says"]
    for i in range(n // 10):
        m.add_part("3001", "Red", at=[0, -400 - 24 * i, 0])
    assert "floor_says" not in J(m.describe_model(like="car"))["style"]["top_line"]
