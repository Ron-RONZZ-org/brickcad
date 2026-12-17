"""A script run again gets the answers of the calls it makes as before from the run before (replay.py), and a
submodel unchanged since the step planner, the assembly check or the booklet check last went through it is not
gone through again (modelmemo.py): the answers are those working them out again gives."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = r'''
import json, os, sys
from brickcad import mcp_server as m
variant = sys.argv[1]
log = []
def call(name, *a, **k):
    r = getattr(m, name)(*a, **k)
    log.append([name, r])
    return r
call("new_model", "town")
call("new_submodel", "house.ldr")
call("wall", "Tan", [[0, 0], [9, 0]], level=0, courses=4, model="house.ldr")
call("wall", "Tan", [[0, 0], [0, 7]], level=0, courses=4, model="house.ldr")
for i in range(10):
    call("add_part", "3001", "1" if variant == "changed" and i == 5 else "4", at=[40 * i + 20, -24, 200],
         model="house.ldr")
call("check", model="house.ldr")
call("save_model", os.path.join(os.environ["BRICKCAD_OUT"], "town.mpd"))
call("add_part", "house.ldr", "16", at=[0, 0, 0])
call("add_part", "house.ldr", "16", at=[400, 0, 0])
if variant == "undo":
    for _ in range(3):
        call("undo")
call("list_parts", part="3001")
call("check")
call("save_model", os.path.join(os.environ["BRICKCAD_OUT"], "town2.mpd"))
print(json.dumps(log))
'''


def _run(tmp, variant, replay):
    env = {**os.environ, "BRICKCAD_OUT": str(tmp), "BRICKCAD_REPLAY": "1" if replay else "0",
           "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    p = subprocess.run([sys.executable, str(tmp / "script.py"), variant], env=env, capture_output=True, text=True,
                       timeout=300)
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(p.stdout.strip().splitlines()[-1]), (tmp / "town2.mpd").read_text(), p.stderr


@pytest.fixture
def m(tmp_path, monkeypatch):
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("scene")
    return m


@pytest.mark.parametrize("variant", ["changed", "undo"])
def test_a_script_run_again_gets_the_answers_working_them_out_gives(tmp_path, variant):
    (tmp_path / "script.py").write_text(SCRIPT)
    cold, cold_file, _ = _run(tmp_path, variant, replay=False)
    _run(tmp_path, "same", replay=True)                     # (what is kept: the script as it was)
    again, again_file, err = _run(tmp_path, "same", replay=True)
    assert "calls were answered from the runs before" in err
    same, same_file, _ = _run(tmp_path, "same", replay=False)
    assert again == same and again_file == same_file      # all of it answered from the run before
    # a call changed half way (or undo() past where the model was put back from): from there on worked out
    got, got_file, err = _run(tmp_path, variant, replay=True)
    assert "calls were answered from the runs before" in err
    assert got == cold and got_file == cold_file
    if variant == "changed":                                # (where it went another way: the sixth 3001, call 10)
        assert "call 10 (add_part) was the first that was not" in err


SAVES = r'''
import json, os, sys
from brickcad import mcp_server as m
variant = sys.argv[1]
out = os.path.join(os.environ["BRICKCAD_OUT"], "block.mpd")
m.new_model("block")
m.wall("Tan", [[0, 0], [9, 0]], level=0, courses=3)
m.save_model(out)                                          # (along the way: the same file as at the end)
for i in range(6):
    m.add_part("3001", "1" if variant == "late" and i == 5 else "4", at=[40 * i + 20, -96, 200])
m.check()
m.save_model(out)
'''


def test_a_script_that_saves_along_the_way_is_answered_up_to_what_changed(tmp_path):
    """An inn's script saved its model three stages in and again after each stage, the same file each time: the
    first save was keyed by what the file held before - the last run's end - and from it on nothing matched once
    anything had changed (46 of 370 calls answered; 25 of 363 of a restaurant's, round 34). A file a call writes
    is not in its key: a run after a change answers every call up to the change."""
    import re
    (tmp_path / "saves.py").write_text(SAVES)
    env = {**os.environ, "BRICKCAD_OUT": str(tmp_path), "BRICKCAD_REPLAY": "1",
           "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}

    def run(variant):
        p = subprocess.run([sys.executable, str(tmp_path / "saves.py"), variant], env=env, capture_output=True,
                           text=True, timeout=300)
        assert p.returncode == 0, p.stderr[-2000:]
        got = re.search(r"(\d+) of (\d+) calls were answered", p.stderr)
        return (int(got.group(1)), int(got.group(2))) if got else (0, None), p.stderr
    run("same")
    # (eleven calls, the two saves always made: nine answered when nothing changed; when the sixth part changed,
    # the seven before it - and back to the script as it was, all nine: both are kept)
    for variant, want in (("same", 9), ("late", 7), ("late", 9), ("same", 9)):
        (n, of), err = run(variant)
        assert of == 11 and n == want, (variant, n, of, err[-600:])
        if want == 7:
            assert "call 9 (add_part) was the first that was not" in err


PROBED = r'''
import json, os, sys
from brickcad import mcp_server as m
variant = sys.argv[1]
log = []
def call(name, *a, **k):
    r = getattr(m, name)(*a, **k)
    log.append([name, r])
    return r
call("new_model", "town")
call("new_submodel", "house.ldr")
call("wall", "Tan", [[0, 0], [9, 0]], level=0, courses=4, model="house.ldr")
if variant == "probe":
    for probe in ("describe_model", "list_parts", "check", "review"):
        call(probe, model="house.ldr")
call("seats", "3001", "4", near=[60, -96, 0], model="house.ldr", limit=4)
call("attach", "3001", "4", near=[60, -96, 0], seat=0, model="house.ldr")
ids = []
for i in range(6):
    ids.append(json.loads(call("add_part", "3001", "4", at=[40 * i + 20, -24, 200], model="house.ldr"))["id"])
call("save_model", os.path.join(os.environ["BRICKCAD_OUT"], "stage.mpd"))     # (a state kept before and after)
for c in (("1", "4") if variant in ("same", "probe", "blue") else ("2", "4")):
    call("recolour", [ids[2]], c, model="house.ldr")
call("check", model="house.ldr")
call("save_model", os.path.join(os.environ["BRICKCAD_OUT"], "town1.mpd"))
call("undo")                    # (put back before the save, its history is a state further back: the first save's)
call("list_parts", model="house.ldr")
call("add_part", "3001", "14", at=[300, -48, 200], model="house.ldr")
call("check", model="house.ldr")
call("save_model", os.path.join(os.environ["BRICKCAD_OUT"], "town2.mpd"))
print(json.dumps(log))
'''


def test_a_script_goes_on_from_a_run_before_once_the_model_stands_as_it_stood(tmp_path):
    """A probe put in early (describe_model, list_parts, check, review: they change nothing) had every call after
    it worked out again. Where the session stands as it stood before the same call in a run before, that run's
    answer is taken, and its answers from there on; undo() is keyed by this run's own calls, whose undo history
    is its own - two recolourings that come back to the same model, the one undone each time another - and, the
    model put back from a state kept before a save, its history is made again from a state kept further back (from
    nothing, a restaurant's script spent 40 of its 48 seconds on one undo). Every answer, and the file, as working
    them all out gives. Round 35."""
    import re
    (tmp_path / "script.py").write_text(PROBED)
    env = {**os.environ, "BRICKCAD_OUT": str(tmp_path), "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}

    def run(variant, replay=True):
        p = subprocess.run([sys.executable, str(tmp_path / "script.py"), variant], capture_output=True, text=True,
                           env={**env, "BRICKCAD_REPLAY": "1" if replay else "0"}, timeout=600)
        assert p.returncode == 0, p.stderr[-2000:]
        got = re.search(r"(\d+) of (\d+) calls were answered", p.stderr)
        sync = re.search(r"it stood so again (\d+) time", p.stderr)
        return (json.loads(p.stdout.strip().splitlines()[-1]), (tmp_path / "town2.mpd").read_text(),
                int(got.group(1)) if got else 0, int(sync.group(1)) if sync else 0, p.stderr)

    cold = {v: run(v, replay=False)[:2] for v in ("probe", "green")}
    run("same")                                               # (what is kept: the script without the probes)
    log, text, answered, synced, err = run("probe")
    assert (log, text) == cold["probe"], err[-1500:]
    assert "gave another answer" not in err
    # 25 calls: the three before the probes and the 18 after them answered but for the undo (this run's own
    # history) and the three saves: the first call after the probes found the model as the run before had it
    assert len(log) == 25 and synced >= 1 and answered == 3 + 18 - 4, (answered, synced, err[-1500:])
    log, text, answered, synced, err = run("probe")             # (again: all but the saves, at once)
    assert (log, text) == cold["probe"] and answered == 22, (answered, err[-1500:])
    # recoloured to green and back, not blue: the model the same before check(), the undo history not
    blue = run("blue")[0]
    log, text, answered, synced, err = run("green")
    assert (log, text) == cold["green"], err[-1500:]
    assert synced == 1 and answered == 12 and "gave another answer" not in err, (answered, synced, err[-1500:])
    undone = [[r for n, r in x if n == "list_parts"] for x in (log, blue)]
    assert undone[0] != undone[1]                               # (the undo took each back to its own green, blue)


def test_a_submodel_not_changed_is_not_gone_through_again(m, monkeypatch):
    """plan_steps() and assembly_check() on a model of two submodels, one then changed: the unchanged one's pass
    is not made again, and every answer - and the steps written into the model - are as without it."""
    from brickcad import assembly, mcp_server
    J = lambda x: json.loads(x)

    def build():
        J(m.new_model("pair"))
        for nm, col in (("left.ldr", "4"), ("right.ldr", "1")):
            J(m.new_submodel(nm))
            J(m.wall(col, [[0, 0], [5, 0]], level=0, courses=3, model=nm))
            for i in range(4):
                J(m.add_part("3062b", "15", at=[20 * i + 10, -72, 10], model=nm))
        J(m.add_part("left.ldr", "16", at=[0, 0, 0]))
        J(m.add_part("right.ldr", "16", at=[0, 0, 200]))

    def answers(change):
        build()
        if change:
            s = mcp_server._sess()
            J(m.recolour([s.models["right.ldr"].refs[-1].id], "14", model="right.ldr"))
        out = [m.plan_steps(max_parts=4), m.assembly_check(), m.assembly_check(model="left.ldr"),
               m.make_instructions(dry_run=True)]
        s = mcp_server._sess()

        def plain(x):                                   # (how long each took: not an answer)
            if isinstance(x, dict):
                return {k: plain(v) for k, v in x.items() if k != "seconds"}
            return [plain(v) for v in x] if isinstance(x, list) else x
        return [plain(json.loads(x)) for x in out], s.to_text(), s.rev

    passes = []
    orig = assembly.bring_forward_hidden
    monkeypatch.setattr(assembly, "bring_forward_hidden",
                        lambda s, model=None, **k: passes.append(model) or orig(s, model, **k))
    monkeypatch.setenv("BRICKCAD_MODEL_MEMO", "0")
    cold = answers(change=False), answers(change=True)
    monkeypatch.setenv("BRICKCAD_MODEL_MEMO", "1")
    first = answers(change=False)
    passes.clear()
    second = answers(change=True)
    assert "left.ldr" not in passes and "right.ldr" in passes     # only the one changed gone through again
    assert first == cold[0] and second == cold[1]
