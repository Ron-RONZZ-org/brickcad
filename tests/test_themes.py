"""What a theme's official sets are made of (round 37: a skill for each of eight themes - skills/lego-* - backed by
theme(), and a family of official models for describe_model(like=) for six of them)."""
import gzip
import json

import pytest


def J(s):
    return json.loads(s)


def _gz(path, rows):
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(rows) + "\n")


@pytest.fixture
def toy_tables(tmp_path, monkeypatch):
    """Rebrickable's four tables in small: City (with Fire under it), Technic and Town; a set's second inventory,
    a spare part, a printed tile and a set too small to count."""
    from brickcad import catalog, themes
    d = tmp_path / "data"
    (d / "ldraw").mkdir(parents=True)
    # (ids none of Rebrickable's real ones that ALIASES name: 1 is Technic there)
    _gz(d / "rebrickable_themes.csv.gz", ["id,name,parent_id", "1001,Town,", "1002,City,", "1003,Fire,1002",
                                          "1004,Technic,"])
    _gz(d / "rebrickable_sets.csv.gz", ["set_num,name,year,theme_id,num_parts,img_url",
                                        "100-1,Police Station,2010,1002,50,x", "101-1,Fire Truck,2015,1003,60,x",
                                        "102-1,Garage,2021,1002,30,x", "103-1,Key Chain,2021,1002,5,x",
                                        "200-1,Crane,2010,1004,100,x", "201-1,Shop,1990,1001,40,x"])
    _gz(d / "rebrickable_inventories.csv.gz", ["id,version,set_num", "1,1,100-1", "11,2,100-1", "2,1,101-1",
                                               "3,1,102-1", "4,1,103-1", "5,1,200-1", "6,1,201-1"])
    _gz(d / "rebrickable_inventory_parts.csv.gz", [
        "inventory_id,part_num,color_id,quantity,is_spare,img_url",
        "1,3023,4,10,f,", "1,3069bpr0001,15,2,f,", "1,3001,1,3,t,",
        "11,9999,0,99,f,",                                       # the set's second inventory: not counted
        "2,3023,0,5,f,", "2,50745,4,4,f,",
        "3,3023,4,2,f,", "3,50745,15,2,f,",
        "4,50745,1,1,f,",                                        # a key chain: under MIN_PARTS
        "5,3705,0,20,f,", "5,3023,0,1,f,",
        "6,3001,4,8,f,"])
    _gz(d / "rebrickable_part_relationships.csv.gz", ["rel_type,child_part_num,parent_part_num",
                                                       "P,3069bpr0001,3069b"])
    monkeypatch.setenv("BRICKCAD_LDRAW", str(d / "ldraw"))
    monkeypatch.setenv("BRICKCAD_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(catalog, "rebrickable_colours", lambda: {})
    monkeypatch.setattr(catalog, "rebrickable_names", lambda: {
        "3023": "Plate 1 x 2", "3069b": "Tile 1 x 2 with Groove", "50745": "Wheel Arch, Mudguard 4 x 2 1/2 x 1",
        "3705": "Technic Axle 4", "3001": "Brick 2 x 4"})
    monkeypatch.setattr(themes, "_T", None)
    return themes


def test_a_theme_is_what_its_sets_are_made_of(toy_tables):
    """A theme's sets with its sub-themes', a set by its first inventory, spares and sets under MIN_PARTS left
    out, a printed part as the part it is printed on; in_sets, lift, palette and kinds by pieces."""
    th = toy_tables
    d = th.describe("City", top=10)
    assert d["theme"] == "City" and d["sets"] == 3 and d["years"] == [2010, 2021]
    assert d["sub_themes"] == [{"theme": "City / Fire", "sets": 1}]
    rows = {r["part"]: r for r in d["parts_most_sets_use"]}
    assert set(rows) == {"3023", "50745", "3069b"}                # not 3001 (a spare), 9999 (version 2)
    assert rows["3023"]["in_sets"] == 1.0 and rows["3023"]["pieces"] == 17
    assert rows["50745"]["in_sets"] == 0.667 and rows["50745"]["lift"] == 1.7     # 2 of 3 here, 2 of 5 at large
    assert rows["3069b"]["pieces"] == 2 and d["printed_share"] == 0.08
    assert d["palette"] == [{"colour": "4", "share": 0.64}, {"colour": "0", "share": 0.2},
                            {"colour": "15", "share": 0.16}]
    assert d["kinds"]["plate"] == 0.68 and d["kinds"]["tile"] == 0.08
    # one part: its share, colours, years, the sets with most of it
    p = th.describe("City", part="50745")["part_in_theme"]
    assert p["in_sets"] == 0.667 and p["years"] == [2015, 2021]
    assert p["colours"] == [{"colour": "4", "share": 0.667}, {"colour": "15", "share": 0.333}]
    assert [x["set"] for x in p["sets_using_most"]] == ["101-1", "102-1"]
    # a colour, a kind, a span of years, a sub-theme, two themes together
    c = th.describe("City", colour="4", colour_code=int)["in_colour"]
    assert [(r["part"], r["pieces_in_colour"]) for r in c["parts"]] == [("3023", 12), ("50745", 4)]
    assert [r["part"] for r in th.describe("City", kind="tile")["parts"]] == ["3069b"]
    assert th.describe("City", since=2020)["sets"] == 1
    assert th.describe("Fire")["theme"] == "City / Fire"
    assert th.describe("City + Technic")["sets"] == 4
    # a name that is none: the nearest
    e = th.describe("Technics")
    assert "no theme" in e["error"] and e["candidates"] == ["Technic"]
    assert [(t["theme"], t["sets"]) for t in th.describe()["themes"]] == [("City", 4), ("Technic", 1), ("Town", 1)]


def test_a_themes_official_models_are_found_by_its_sets(toy_tables, tmp_path):
    th = toy_tables
    omr = tmp_path / "omr"
    omr.mkdir()
    for f in ("100-1.mpd", "200-1.mpd", "999-1.mpd"):
        (omr / f).write_text("0 x\n")
    assert th.omr_models([1002], omr) == ["100-1.mpd"]
    assert th.omr_models([1004], omr) == ["200-1.mpd"]


def test_without_the_tables_theme_says_what_to_fetch(tmp_path, monkeypatch):
    from brickcad import themes
    (tmp_path / "ldraw").mkdir()
    monkeypatch.setenv("BRICKCAD_LDRAW", str(tmp_path / "ldraw"))
    monkeypatch.setattr(themes, "_T", None)
    e = themes.describe("City")
    assert "bootstrap.sh" in e["error"] and "rebrickable_themes.csv.gz" in e["error"]


def test_theme_on_rebrickables_tables(tmp_path, monkeypatch):
    """The tool as an agent calls it, on the tables bootstrap.sh fetched: the names fans in China use, the
    skill a theme has, colours by name, years, a name that is none."""
    from brickcad import mcp_server as m, themes
    if themes.available():
        pytest.skip(themes.available())
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    d = J(m.theme("城市组"))
    assert d["theme"] == "City" and d["skill"] == "lego-city" and d["sets"] > 500
    assert d["parts_most_sets_use"][0]["in_sets"] > 0.5 and d["palette"][0]["colour"].isidentifier()
    assert any(r["part"] == "3829c01" for r in d["parts_most_sets_use"])       # a steering stand in most of them
    sc = J(m.theme("Speed Champions", since=2020, kind="vehicle base"))
    assert sc["years"][0] >= 2020 and sc["parts"] and all("ehicle" in r["name"] for r in sc["parts"])
    tr = J(m.theme("火车"))
    assert tr["skill"] == "lego-trains" and "Train" in tr["theme"] and "City / Trains" in tr["theme"]
    assert "Technic" in J(m.theme("Technics"))["candidates"]
    one = J(m.theme("Architecture", part="4162"))["part_in_theme"]
    assert one["in_sets"] > 0.9 and one["colours"][0]["colour"].isidentifier()
    # Rebrickable's number for a part LDraw numbers otherwise: the bogie plate in nearly half the train sets, the
    # Technic differential (round 37)
    assert J(m.theme("火车", part="4025"))["part_in_theme"]["ldraw"] == "4092b"
    assert J(m.theme("Technic", since=2015, part="62821b"))["part_in_theme"]["ldraw"] == "62821"
    # a part the sets do not have, drawn so in an official model file: the like-named one they do have
    alt = J(m.theme("Botanicals", part="26287"))
    assert alt["in_sets"] == 0 and alt["its_sets_use"][0]["part"] == "42195" and "42195" in alt["note"]


def test_a_model_is_set_against_a_themes_official_models(tmp_path, monkeypatch):
    """Six themes are families of describe_model(like=) and review(like=) now: a wall of plain bricks is far from
    what the official trains or City sets do, and says so with what their designers do."""
    from brickcad import mcp_server as m, style
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    for fam, n in (("city", 37), ("technic", 102), ("speed_champions", 6), ("star_wars", 37), ("train", 46),
                   ("botanicals", 3)):
        assert style.OFFICIAL[fam]["n"] == n and style.family_parts()[fam]["n"] == n
        assert len(style.OFFICIAL[fam]) == 15
    rows = ["0 FILE wall.ldr", "0 wall", "0 Name: wall.ldr", "0 Author: brickcad"]
    for level in range(20):
        for i in range(8):
            rows.append(f"1 15 {i * 80 + (40 if level % 2 else 0)} {-24 * level} 0 1 0 0 0 1 0 0 0 1 3001.dat")
    p = tmp_path / "wall.ldr"
    p.write_text("\n".join(rows + ["0 NOFILE", ""]))
    m.open_model(str(p))
    st = J(m.describe_model(like="train"))["style"]
    assert st["against"].startswith("46 official trains") and st["of"] == 14 and st["within"] < 14
    out = {r["measure"]: r for r in st["outside_what_any_of_them_does"]}
    assert out["shapes_per_100"]["where"] == "below all of them"
    assert st["their_parts_little_used_here"]
    r = J(m.review(like="city"))
    assert r["style"]["against"].startswith("37 official City sets")


def test_setup_links_every_skill(tmp_path):
    """brickcad setup puts the server in .mcp.json and links each skill: brickcad's and the themes'."""
    from pathlib import Path
    from brickcad import cli
    root = Path(cli.__file__).resolve().parents[2]
    have = sorted(d.name for d in (root / "skills").iterdir() if (d / "SKILL.md").is_file())
    assert "brickcad" in have
    (tmp_path / ".claude" / "skills").mkdir(parents=True)
    (tmp_path / ".claude" / "skills" / "brickcad").symlink_to(tmp_path)        # one there already: left alone
    cli._setup(str(tmp_path), False)
    assert not (tmp_path / ".mcp.json").exists()
    cli._setup(str(tmp_path), True)
    cfg = json.loads((tmp_path / ".mcp.json").read_text())
    assert cfg["mcpServers"]["brickcad"]["args"] == ["mcp"]
    for name in have:
        link = tmp_path / ".claude" / "skills" / name
        assert link.is_symlink()
        if name != "brickcad":
            assert link.resolve() == (root / "skills" / name).resolve()
    assert (tmp_path / ".claude" / "skills" / "brickcad").resolve() == tmp_path.resolve()
