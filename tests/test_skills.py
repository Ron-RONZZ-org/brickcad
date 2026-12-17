"""The skills an agent reads (round 37: one for each of eight LEGO themes, skills/lego-*, besides brickcad's own) say
nothing that would mislead it: every part in their parts tables is in the parts library and made in each colour
named, every tool they name is one of brickcad's, every picture they link is there."""
import importlib.util
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
THEMES = ["lego-city", "lego-modular-buildings", "lego-technic", "lego-speed-champions", "lego-architecture",
          "lego-botanicals", "lego-star-wars", "lego-trains"]


def _checker():
    spec = importlib.util.spec_from_file_location("skill_check", ROOT / "scripts" / "skill_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_eight_theme_skills_are_there():
    have = sorted(d.name for d in (ROOT / "skills").iterdir() if (d / "SKILL.md").is_file())
    assert have == sorted(["brickcad"] + THEMES)


@pytest.mark.parametrize("name", THEMES)
def test_a_theme_skill_misleads_no_one(name):
    r = _checker().check(ROOT / "skills" / name)
    assert r["name"] == name and not r["problems"], r["problems"]
    assert r["parts_checked"] >= 15                 # (a parts table of the theme's working parts)
    assert r["bytes"] < 40000                       # (read whole when it is used)


def test_the_checker_finds_what_would_mislead(tmp_path):
    """A part that is none, a colour the part never came in, a tool that is none, a picture that is not there."""
    d = tmp_path / "lego-demo"
    d.mkdir()
    (d / "SKILL.md").write_text(
        "---\nname: lego-demo\ndescription: A test.\n---\n# Demo\n\nLay it with `paving(` and `m.fly_away(`.\n\n"
        "| Part | Name | Colours | What for |\n|---|---|---|---|\n"
        "| 93606 | Slope Curved 4 x 2 | Dark_Bluish_Grey, Bright_Green | ramps |\n"
        "| 3069b, 2431 | Tiles | Light Bluish Grey | pavement |\n"
        "| 99999 | none | Red | a slip |\n"
        "| 71771 | Slope Curved 5 x 8 | Dark_Bluish_Grey, (White) | a road's edge |\n\n"
        "![a road](pictures/road.png)\n")
    r = _checker().check(d)
    assert r["parts_checked"] == 5
    assert sorted(p.split(":")[0] for p in r["problems"]) == sorted(
        ["part 93606", "part 99999", "`fly_away(`", "picture pictures/road.png"])
    assert any("never made in Bright_Green" in p for p in r["problems"])
