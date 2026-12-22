"""Static scenes - streets, gardens, buildings - laid many parts at a time: place_many, paving, scatter, terrain,
tree; the facade options of wall(); plan() by each part's shape; floors that lift off; parts that stand on one
stud turned any way; a group of parts dropped until it lands."""
import collections
import json
import re

import numpy as np
import pytest


@pytest.fixture
def m(tmp_path, monkeypatch):
    from brickcad import mcp_server as m
    monkeypatch.setenv("BRICKCAD_OUT", str(tmp_path))
    m.new_model("scene")
    return m


def J(x):
    return json.loads(x)


def test_place_many_is_one_change_and_one_check(m):
    J(m.place_on_grid("3958", "Dark_Bluish_Grey", cell=[0, 0], level=0))           # a 6 x 6 plate, p1
    s = m._sess()
    n = len(s.model(None).refs)
    r = J(m.place_many([["3001", "Red", [0, 0], 1],
                        {"part": "3001", "color": "Blue", "cell": [4, 0], "level": 1, "turn": 90},
                        ["99999", "Red", [1, 1], 1],                                   # no such part
                        {"part": "3005", "colour": "Red", "cell": [5, 5], "level": 1},  # a misspelt argument
                        ["3005", "White", [5, 5], 4]]))                                # floats over the plate
    assert r["placed"] == 2 and len(r["ids"]) == 2 and r["top_levels"] == [4.0, 4.0]
    assert [e["item"] for e in r["errors"]] == [2, 3, 4] and "colour" in r["errors"][1]["error"]
    assert "refused" in r["errors"][2]["error"] and "allow_unjoined=True" in r["errors"][2]["error"]
    assert r["collisions"] == [] and "joined_to_nothing" not in r
    assert len(s.model(None).refs) == n + 2
    m.undo()                                                                           # one undo takes both
    assert len(s.model(None).refs) == n


def test_paving_lays_patterns_on_the_free_studs_only(m):
    J(m.place_on_grid("3811", "Green", cell=[0, 0], level=0))                       # a 32 x 32 baseplate
    lamp = J(m.place_on_grid("3062b", "Black", cell=[4, 2], level=0))                  # something already there
    plan = J(m.paving([[0, 0], [15, 5]], {"Light_Bluish_Grey": 4, "Dark_Bluish_Grey": 1}, "random",
                      border="Dark_Bluish_Grey", leave=[[[8, 2], [9, 3]]], dry_run=True))
    assert plan["dry_run"] and plan["level"] == 0 and plan["top_level"] == 1
    assert plan["cells_paved"] == 16 * 6 - 1 - 4                                    # all but the lamp and the hole
    rows = plan["map"]
    assert rows[0].split()[-1].lower() == "d" * 16                                   # the border, dark all along
    assert rows[2].split()[-1][4] == "." and rows[2].split()[-1][8:10] == "oo"       # the lamp; the hole left open
    r = J(m.paving([[0, 0], [15, 5]], {"Light_Bluish_Grey": 4, "Dark_Bluish_Grey": 1}, "random",
                   border="Dark_Bluish_Grey", leave=[[[8, 2], [9, 3]]]))
    assert r["parts"] == plan["parts"] and r["collisions"] == [] and r["pieces"] == 1
    assert "joined_to_nothing" not in r and lamp["id"] not in r["ids"]
    assert set(k.split()[0] for k in r["by_part"]) <= {"3070b", "3069b", "63864", "2431", "6636", "4162", "3068b",
                                                       "26603", "87079", "69729", "1751"}
    # a checkerboard alternates its two colours cell by cell; nothing is laid twice
    c = J(m.paving([[0, 8], [5, 11]], ["White", "Black"], "checker"))
    assert c["parts"] == 24 and c["by_part"] == {"3070b White": 12, "3070b Black": 12}
    assert c["by_colour"] == {"White": 12, "Black": 12}            # (round 35: the tiles of each colour, said)
    assert sum(r["by_colour"].values()) == r["parts"] and set(r["by_colour"]) == {"Light_Bluish_Grey", "Dark_Bluish_Grey"}
    again = J(m.paving([[0, 8], [5, 11]], ["White", "Black"], "checker"))
    assert "error" in again or again.get("level") != 0
    for style in ("running", "planks", "basket", "slabs", "cobbles", "stones"):
        d = J(m.paving([[16, 0], [27, 7]], ["Tan", "Dark_Tan"], style, dry_run=True))
        assert d["parts"] > 0 and "left_open" not in d, (style, d)
    assert J(m.paving([[16, 0], [27, 7]], "Tan", "zigzag")).get("error")


def test_paving_says_when_tiles_would_be_more_than_in_any_official_modular(m):
    """Tiles past 22% of a model's parts - the most any official modular building has - are said first in
    paving's reply: the sets leave studs on lawns, yards and flat roofs. Under 150 parts nothing is said."""
    J(m.place_on_grid("3811", "Green", cell=[0, 0], level=0))                       # a 32 x 32 baseplate
    small = J(m.paving([[0, 0], [3, 3]], "Tan", dry_run=True))
    assert "warning" not in small and "tile_share" not in small
    big = J(m.paving([[0, 0], [15, 15]], "Tan", "slabs", sizes=[[1, 1]], dry_run=True))
    assert list(big)[0] == "warning" and big["tile_share"] > 0.99 and "unpave" in big["warning"]
    assert "would be" in big["warning"] and big["parts"] == 256
    # laid, it is said once - and after that only when the share has grown by 3 points (a city centre's builders
    # read it on every paving call, their brief's tiled forecourt among them; round 33)
    first = J(m.paving([[0, 0], [15, 15]], "Tan", "slabs", sizes=[[1, 1]]))
    assert list(first)[0] == "warning" and "are now" in first["warning"]
    again = J(m.paving([[16, 0], [17, 0]], "Tan", "slabs", sizes=[[1, 1]]))
    assert "warning" not in again and again["tile_share"] > 0.99
    # a site whose plots wait for blocks: its streets are tiled, and the buildings are most of the scene's parts - a
    # seaside town's pier and promenade were held to the modulars (round 34). Colours in one comma list, too
    J(m.reserve([[0, 16], [15, 31]], name="A"))
    site = J(m.paving([[16, 2], [31, 15]], "Tan,Dark_Tan", "slabs", sizes=[[1, 1]], dry_run=True))
    assert "warning" not in site and "plot kept for blocks" in site["site_only"]
    assert {p_.split()[1] for p_ in site["by_part"]} == {"Tan", "Dark_Tan"}


def test_scene_replies_name_the_loose_pieces(m):
    J(m.place_on_grid("3958", "72", cell=[0, 0], level=0))                          # p1
    J(m.place_on_grid("3031", "15", cell=[10, 0], level=0))                         # beside it, joined to nothing
    r = J(m.paving([[10, 0], [13, 3]], colors="Tan", style="slabs"))
    assert r["pieces"] == 2 and r["loose_pieces"] == [{"n": 1, "ids": ["p1"], "new": 0}]


def test_water_in_trans_light_blue_and_colours_with_no_tile(m):
    """Rebrickable's colour 41 is Trans-Light Blue, LDraw's 43 (LDraw's 41 is Trans_Medium_Blue): read as the
    same number, water had no tiles in Trans_Light_Blue and plenty in Trans_Medium_Blue."""
    J(m.place_on_grid("3958", "72", cell=[0, 0], level=0))
    r = J(m.paving([[0, 0], [5, 5]], colors={"Trans_Light_Blue": 3, "Trans_Dark_Blue": 1}, dry_run=True))
    assert r["cells_paved"] == 36 and any(k.endswith("Trans_Light_Blue") for k in r["by_part"])
    sets = {c["name"]: c["sets"] for c in J(m.colours(part="3070b"))["colours"]}
    assert sets["Trans_Light_Blue"] > 100 and sets.get("Trans_Medium_Blue", 0) < sets["Trans_Light_Blue"]
    assert sets["Trans_Orange"] > 100                                    # Rebrickable's 182, LDraw's 57
    e = J(m.paving([[0, 0], [5, 5]], colors="Trans_Very_Light_Blue", dry_run=True))
    assert "nothing to lay" in e["error"] and "Trans_Light_Blue" in e["nearest_colours_with_tiles"]["Trans_Very_Light_Blue"]
    r = J(m.paving([[0, 0], [5, 5]], colors={"Tan": 1, "Trans_Very_Light_Blue": 1}, dry_run=True))
    assert r["cells_paved"] == 36 and "Trans_Very_Light_Blue" in r["no_tile_in"]["colours"]


def test_scatter_puts_plants_on_free_studs_turned_any_way(m):
    J(m.place_on_grid("3958", "Green", cell=[0, 0], level=0))
    J(m.place_on_grid("3958", "Green", cell=[6, 0], level=0))
    r = J(m.scatter(["24866:Yellow:2", "33291:Magenta", "32607:Bright_Green", "6255:Green:0.5"], [[0, 0], [11, 5]],
                    count=20, seed=3))
    assert r["placed"] == 20 and r["level"] == 1 and r["collisions"] == [] and "joined_to_nothing" not in r
    s = m._sess()
    import numpy as np
    turned = 0
    for rid in r["ids"]:
        R = s.find(rid).m[:3, :3]
        a = np.degrees(np.arctan2(R[0, 2], R[0, 0])) % 90
        turned += min(a, 90 - a) > 1
    assert turned >= 5                                       # plants on one stud turn off the quarter turns
    # spacing keeps them apart; where there is no room, fewer than asked, and said
    r2 = J(m.scatter(["3024:Red"], [[0, 0], [11, 5]], count=200, spacing=1, seed=1))
    assert r2["placed"] < 200 and r2["fewer_than_asked"]
    assert J(m.scatter([], [[0, 0], [3, 3]])).get("error")


def test_terrain_raises_a_hill_in_one_piece(m):
    J(m.place_on_grid("3811", "Green", cell=[0, 0], level=0))
    H = [[0, 3, 3, 3, 0],
         [3, 6, 6, 6, 3],
         [3, 6, 9, 6, 3],
         [3, 6, 6, 6, 3],
         [0, 3, 3, 2, 0]]
    d = J(m.terrain(H, cell=[4, 4], color="Dark_Tan", top_color="Green", dry_run=True))
    r = J(m.terrain(H, cell=[4, 4], color="Dark_Tan", top_color="Green"))
    assert r["parts"] == d["parts"] and r["level"] == 0 and r["highest"] == 9
    assert r["collisions"] == [] and r["pieces"] == 1 and "joined_to_nothing" not in r
    assert r["slopes"] > 0 and any(k.startswith("3040b ") or k.startswith("54200 ") for k in r["by_part"])
    assert any(k.endswith(" Green") for k in r["by_part"]) and any(k.endswith(" Dark_Tan") for k in r["by_part"])
    # the top of the ground is level + its height: a plant goes there and is held
    top = J(m.place_on_grid("3024", "Red", cell=[6, 6], level=9))
    assert top["verdict"]["joined"] and not top["verdict"]["collisions"]
    assert J(m.terrain([[0, 0]])).get("error")
    # the map's outer edge: no slope (a bank against the base's border), unless edges="slope"
    bank = [[4, 4, 4, 4], [4, 4, 4, 4]]
    assert J(m.terrain(bank, cell=[20, 20], dry_run=True))["slopes"] == 0
    assert J(m.terrain(bank, cell=[20, 20], dry_run=True, edges="slope"))["slopes"] > 0


def test_trees_stand_on_one_stud_and_keep_out_of_what_is_there(m):
    J(m.place_on_grid("3811", "Green", cell=[0, 0], level=0))
    r = J(m.tree([10, 10], "round", seed=1))
    assert r["parts"] == 10 and r["collisions"] == [] and r["pieces"] == 1 and "joined_to_nothing" not in r
    assert r["top_level"] == 3 * 3 + 1 + 3 + 1 + 3 + 1 + 1 + 1           # trunk, leaves, brick, leaves, brick ...
    b = J(m.tree([20, 20], "bamboo", height=5, leaf_color="Bright_Green"))
    assert b["parts"] == 5 and b["collisions"] == [] and b["top_level"] == 15
    # a wall round a stud: the crown has no room, whatever way its leaves turn
    J(m.wall("White", [[2, 20], [8, 26]], level=0, courses=4))
    blocked = J(m.tree([5, 23], "round"))
    assert "error" in blocked and blocked["in_the_way"]
    assert J(m.tree([5, 5], "palm")).get("error")
    # at the base's edge the crown spreads past it: the reply says which leaves and how far, and so does review
    e = J(m.tree([31, 5], "round", seed=1))
    assert e["reaches_past_the_base"]["n"] > 0 and "+x" in e["reaches_past_the_base"]["parts"][0]["past_studs"]
    assert any("reach past the base (32 x 32 studs)" in x["what"] for x in J(m.review())["look_at"])
    # a modular building's are in the next building's way: must_fix (a city centre's builder, its brief
    # forbidding them, found them under look_at; round 33)
    rm = J(m.review(like="modular"))
    assert any("reach past the base" in x["what"] and "next building" in x["why"] for x in rm["must_fix"])
    assert not any("reach past the base" in x.get("what", "") for x in rm["look_at"]) and not rm["ok"]


def test_the_ground_works_out_the_cells_asked_about_alone(m):
    """A tree in a campus of 29,568 parts took 25-29 s, 20 of them working out the filled cells of every level of
    the whole scene to look at the few round the tree (round 35). free(level, cells) and filled_in(level, cells)
    work over those cells alone - the same cells as over the whole level."""
    import random
    from brickcad.scene import Ground
    J(m.place_on_grid("3811", "Green", cell=[0, 0], level=0))
    J(m.wall("White", [[2, 2], [12, 2]], level=1, courses=3))
    J(m.place_on_grid("3001", "Red", cell=[4, 6], level=1, turn=90))
    J(m.place_on_grid("3062b", "Tan", cell=[8, 8], level=1))
    J(m.tree([10, 9], "round", seed=1))
    J(m.minifig(cell=[16, 6], level=1))
    J(m.slab([[18, 12], [24, 18]], "Tan", level=1))
    s = m._sess()
    whole, near = Ground(s), Ground(s)
    rng = random.Random(5)
    for L in range(0, 14):
        full = whole.filled(L)
        for _ in range(6):
            i0, k0 = rng.randrange(0, 26), rng.randrange(0, 20)
            cs = {(i0 + a, k0 + b) for a in range(rng.randrange(1, 5)) for b in range(rng.randrange(1, 5))}
            assert near.filled_in(L, cs) == full & cs, (L, sorted(cs))
            assert near.free(L, cs) == whole.free(L) & cs, (L, sorted(cs))
    for cs in ({(20, 14), (21, 14)}, {(10, 9)}, {(3, 3), (30, 3)}):
        assert Ground(s).best_level(cs) == whole.best_level(cs)


def test_a_tree_with_no_room_stands_on_the_nearest_stud_that_has(m):
    """The garden's designer (round 28): tree() refused 15 of 21 bamboo, all five bushes and three blossom trees
    in a crowded garden - "expected: it would move to the nearest free spot"."""
    J(m.place_on_grid("3811", "Green", cell=[0, 0], level=0))
    J(m.tree([10, 10], "round", seed=1))
    assert J(m.tree([12, 12], "round", seed=2, near=0)).get("in_the_way")
    import contextlib
    import io
    err_ = io.StringIO()
    with contextlib.redirect_stderr(err_):
        rr = m.tree([12, 12], "round", seed=2)
    r = J(rr)
    assert r["moved_from"] == [12, 12] and max(abs(r["cell"][0] - 12), abs(r["cell"][1] - 12)) <= 2
    # said first, and on stderr with why (it said "None": a tree's reply has no `moved` - round 35)
    assert rr.startswith('{"moved_from":[12,12],"why_moved":"its crown had no room')
    assert "tree: not on the cell asked, [12, 12] - its crown had no room" in err_.getvalue()
    assert r["collisions"] == [] and r["pieces"] == 1 and "in the way: p" in r["why_moved"]
    # its stud tiled over: the nearest free stud at the level round it
    J(m.place_on_grid("3070b", "Tan", cell=[25, 25], level=0))
    assert "no free stud" in J(m.tree([25, 25], "bush", near=0))["error"]
    b = J(m.tree([25, 25], "bush"))
    assert b["moved_from"] == [25, 25] and b["level"] == 0 and b["why_moved"].startswith("no free stud at the cell asked for (on it: p")
    assert b["collisions"] == []


def test_a_layered_tree_and_a_tall_crown(m):
    """The garden's designer (round 29): a round tree of height 5 was "a palm-like pole with a small ball on top",
    and what they missed was "flat, layered branch pads for pines". A tall round or layered tree grows its crown
    down the trunk; "layered" is tiers of flat pads; a stud taken says by what."""
    J(m.place_on_grid("3811", "Green", cell=[0, 0], level=0))
    r3 = J(m.tree([6, 6], "round", seed=1, dry_run=True))
    r5 = J(m.tree([6, 6], "round", height=5, seed=1, dry_run=True))
    assert r5["by_part"]["2417 Green"] == r3["by_part"]["2417 Green"] + 1                 # a tier more
    assert r5["by_part"]["3062b Reddish_Brown"] == r3["by_part"]["3062b Reddish_Brown"] + 1
    lay = J(m.tree([20, 20], "layered", seed=2))
    assert lay["collisions"] == [] and lay["by_part"]["2417 Green"] == 2 and lay["by_part"]["2423 Green"] == 2
    tile = J(m.place_on_grid("3070b", "Tan", cell=[10, 26], level=0))["id"]
    e = J(m.tree([10, 26], "round", near=0))
    assert "no free stud" in e["error"] and e["taken_by"][0] == tile


def test_stairs_up_to_the_next_floor_and_its_opening(m):
    """The modular's designer (round 28) missed "a stair builder that runs between two given floor heights, ends
    level with the upper floor and cuts the opening" - its floors were submodels that lift off."""
    J(m.place_on_grid("3033", "Light_Bluish_Grey", cell=[0, 0], level=0))
    J(m.place_on_grid("3033", "Light_Bluish_Grey", cell=[0, 6], level=0))
    J(m.wall("Tan", [[0, 0], [9, 11]], level=1, courses=6))                   # walls up to level 19
    J(m.make_submodel([x["id"] for x in J(m.list_parts())["parts"]], "floor1.ldr"))
    c = J(m.place_on_grid("3033", "Dark_Tan", cell=[0, 0], level=19))         # the floor above: top at 20
    d = J(m.place_on_grid("3033", "Dark_Tan", cell=[0, 6], level=19))
    e = J(m.place_on_grid("3004", "Red", cell=[4, 3], level=20))              # a brick on it, over the stairs
    sub = J(m.make_submodel([c["id"], d["id"], e["id"]], "floor2.ldr"))
    plate, brick = sub["inside"][c["id"]], sub["inside"][e["id"]]
    n2 = len(J(m.list_parts(part="floor2.ldr"))["parts"])
    dry = J(m.stairs([2, 3], "+x", to_level=20, model="floor1.ldr", dry_run=True))
    assert dry["steps"] == 6 and sum(dry["rises"]) == 19 and dry["run_studs"] == 7 and dry["tread_levels"][-1] == 20
    assert dry["would_cut"] == [plate] and dry["in_the_way"][0]["id"] == brick
    assert len(J(m.list_parts(part="floor2.ldr"))["parts"]) == n2
    # not cut: the top step runs into the floor above, said though it is another submodel
    shut = J(m.stairs([2, 3], "+x", to_level=20, model="floor1.ldr", opening=False))
    assert shut["floor_over_the_stairs"][0]["id"] == plate and any(plate in (x["a"], x["b"]) for x in shut["collisions"])
    J(m.undo())
    r = J(m.stairs([2, 3], "+x", to_level=20, model="floor1.ldr"))
    assert r["cut"] == [plate] and r["collisions"] == [] and r["pieces"] == 1
    assert r["opening"][0]["model"] == "floor2.ldr" and len(r["opening"][0]["hole"]) == 12
    assert "laid_again_holding_nothing" not in r["opening"][0]
    # (and the opening as one span of cells, where a railing goes round it - read off a picture before, round 34)
    hole = r["opening"][0]["hole"]
    assert r["opening_cells"]["cells"] == [[min(c[0] for c in hole), min(c[1] for c in hole)],
                                           [max(c[0] for c in hole), max(c[1] for c in hole)]]
    assert r["opening_cells"]["n"] == 12
    # the floor laid again holds on the walls: only the brick that stood over the hole is left loose, and named
    assert r["pieces_in_the_whole_model"] == 2 and r["loose_in_the_whole_model"][0]["ids"] == [brick]
    J(m.undo())                                                                 # one undo takes it all back
    assert len(J(m.list_parts(part="floor2.ldr"))["parts"]) == n2 and J(m.check())["pieces"] == 1
    assert "+x" in J(m.stairs([2, 3], "up", to_level=20))["error"]
    assert "a step, not stairs" in J(m.stairs([2, 3], "+x", to_level=2, model="floor1.ldr"))["error"]


def test_stairs_cut_a_plate_kept_under_its_old_number(m):
    """The modular's designer (round 30): stairs() left a plate of the floor in the stair hole - "3023", which LDraw
    has since moved to 3023b ("~Moved to 3023b"), was not taken for a plate."""
    J(m.place_on_grid("3033", "Light_Bluish_Grey", cell=[0, 0], level=0))
    J(m.place_on_grid("3033", "Light_Bluish_Grey", cell=[0, 6], level=0))
    J(m.wall("Tan", [[0, 0], [9, 11]], level=1, courses=6))
    J(m.make_submodel([x["id"] for x in J(m.list_parts())["parts"]], "floor1.ldr"))
    c = J(m.place_on_grid("3033", "Dark_Tan", cell=[0, 0], level=19))
    d = J(m.place_on_grid("3033", "Dark_Tan", cell=[0, 6], level=19))
    e = J(m.place_on_grid("3023", "Red", cell=[4, 3], level=20))
    sub = J(m.make_submodel([c["id"], d["id"], e["id"]], "floor2.ldr"))
    old = sub["inside"][e["id"]]
    for r in m._sess().models["floor2.ldr"].refs:
        if r.id == old.split(".")[-1]:
            assert r.name == "3023b.dat"
            r.name = "3023.dat"                       # as a file from before the renumbering has it
    m._sess()._doc_cache = None
    dry = J(m.stairs([2, 3], "+x", to_level=20, model="floor1.ldr", dry_run=True))
    assert old in dry["would_cut"] and not any(x["id"] == old for x in dry.get("in_the_way", []))


def test_stairs_cut_what_lies_on_the_floor_they_cut(m):
    """A fire station's designer (round 34): stairs() cut its floor's plates over the stairwell's first row and
    left the tile on them lying over the hole - the tile is a plate higher than the headroom over that row - and
    check() found it isolated on every rebuild. What lies on a cut floor part over its hole goes too."""
    J(m.place_on_grid("3033", "Light_Bluish_Grey", cell=[0, 0], level=0))
    J(m.place_on_grid("3033", "Light_Bluish_Grey", cell=[0, 6], level=0))
    J(m.wall("Tan", [[0, 0], [9, 11]], level=1, courses=6))                   # walls up to level 19
    J(m.make_submodel([x["id"] for x in J(m.list_parts())["parts"]], "floor1.ldr"))
    ids = [J(m.place_on_grid("3033", "Dark_Tan", cell=[0, k], level=lev))["id"] for lev in (19, 20) for k in (0, 6)]
    tiles = [J(m.place_on_grid("3069b", "Tan", cell=[i, 3], to=[i, 4], level=21))["id"] for i in range(1, 9)]
    sub = J(m.make_submodel(ids + tiles, "floor2.ldr"))
    over_first = sub["inside"][tiles[2]]                                         # the tile at x 3: on the plates
    r = J(m.stairs([2, 3], "+x", to_level=22, model="floor1.ldr"))               # (headroom there up to level 21)
    assert r["tread_levels"] == [4, 7, 10, 13, 16, 19, 22]
    hole = {o["id"]: o["hole"] for o in r["opening"]}
    assert hole[over_first] == [[3, 3], [3, 4]] and [3, 3] in hole[sub["inside"][ids[2]]]
    assert r["pieces_in_the_whole_model"] == 1 and "loose_in_the_whole_model" not in r
    assert J(m.check())["isolated"] == []


def test_a_slab_of_plates_holds_together(m):
    """The treehouse's designer (round 28) missed "a tool that fills a region with interlocking plates" - written
    by hand, it took most of the run's tool calls."""
    J(m.place_on_grid("3811", "Green", cell=[0, 0], level=0))
    for c in ([2, 2], [2, 11], [13, 2], [13, 11], [7, 7]):
        for L in (0, 3, 6, 9):
            J(m.place_on_grid("3005", "Reddish_Brown", cell=c, level=L))
    J(m.place_on_grid("3005", "Reddish_Brown", cell=[7, 7], level=12))       # a post up through the deck
    r = J(m.slab([[2, 2], [13, 11]], "Reddish_Brown", level=12, leave=[[10, 4], [11, 5]]))
    assert r["cells"] == 120 - 4 - 1 and r["gone_round"]["cells"] == [[7, 7]] and r["top_level"] == 14
    assert r["holds_together"] and r["collisions"] == [] and r["pieces"] == 1 and r["rests_on_studs"] == 4
    assert "joined_to_nothing" not in r
    assert J(m.slab([[0, 0], [3, 3]], layers=4))["error"].startswith("layers")


def test_a_wide_slab_is_laid_in_long_plates_that_lap(m):
    """The pagoda's designer (round 30): slab([[4, 4], [27, 27]], layers=2) gave 165 plates, 56 of them 1 x 1, and
    an 18 x 18 tier that did not hold together; the garden's had loose 1 x 1 stacks at the eaves. Laid in strips,
    the long plates of one layer across the next's and no seam over a strip's edge, it is a few large plates in
    one piece - and its plates go in under the numbers LDraw gives them now (3023 is 3023b)."""
    J(m.place_on_grid("3811", "Green", cell=[0, 0], level=0))
    r = J(m.slab([[4, 4], [27, 27]], "Light_Bluish_Grey", level=6, dry_run=True))
    assert r["holds_together"] and r["parts"] <= 12
    assert not any(k.split()[0] in ("3024", "3023", "3023b") for k in r["by_part"])
    r = J(m.slab([[5, 5], [31, 29]], "White", level=6, dry_run=True))
    assert r["holds_together"] and r["parts"] <= 30
    ring = [[[0, 0], [20, 3]], [[0, 17], [20, 20]], [[0, 4], [3, 16]], [[17, 4], [20, 16]]]
    assert J(m.slab(ring, "White", level=6, dry_run=True))["holds_together"]
    assert J(m.slab([[0, 0], [11, 7]], "Tan", level=6, layers=3, dry_run=True))["holds_together"]
    other = J(m.slab([[4, 4], [27, 27]], "Light_Bluish_Grey", level=6, seed=1, dry_run=True))
    assert other["holds_together"]
    r = J(m.slab([[40, 40], [40, 41]], "Tan", level=1, layers=1))
    assert list(r["by_part"]) == ["3023b Tan"]
    assert {x.name for x in m._sess().model().refs if x.id in r["ids"]} == {"3023b.dat"}


def test_leaves_face_the_way_they_reach(m):
    """face= on bamboo leaves (30176) pointed them the other way: the side face= went by was the part's tall
    side, the brick's top. A part that reaches out to one side of where it is held faces that way now."""
    J(m.place_on_grid("3958", "Green", cell=[0, 0], level=0))
    s = m._sess()
    for f in ("+x", "-z"):
        r = J(m.place_on_grid("30176", "Green", cell=[3, 3], level=1, face=f))
        insts, owners, lo, hi = s._boxes(s.main)
        k = owners.index(r["id"])
        reach = {"+x": hi[k, 0] - 70, "-x": 70 - lo[k, 0], "+z": hi[k, 2] - 70, "-z": 70 - lo[k, 2]}
        assert max(reach, key=reach.get) == f and r["faces"]["reaches_out"] == f
        m.undo()


def test_parts_on_one_stud_turn_about_it(m):
    J(m.place_on_grid("3958", "Green", cell=[0, 0], level=0))
    for part, turn in (("32607", 30), ("24866", 0), ("24866", 45), ("6255", 105), ("33291", 45)):
        r = J(m.place_on_grid(part, "Green", cell=[2, 3], level=1, turn=turn, dry_run=True))
        assert r["at"][0] == 50.0 and r["at"][2] == 70.0 and r["occupies"] == [[2, 3], [2, 3]], (part, turn, r)
    p = J(m.place_on_grid("32607", "Green", cell=[2, 3], level=1, turn=30))
    assert p["verdict"]["joined"] and not p["verdict"]["collisions"]
    # a round 1 x 1 plate's open stud is a stud: its top is one plate up, and what goes on it is held
    rp = J(m.place_on_grid("6141", "Red", cell=[4, 4], level=1))
    assert rp["top_level"] == 2.0
    on = J(m.place_on_grid("3062b", "Red", cell=[4, 4], level=2))
    assert on["verdict"]["joined"] == {rp["id"]: {"pin": 1}}
    assert J(m.place_on_grid("3001", "Red", cell=[0, 0], level=1, turn=30)).get("error")
    # a dish dome up (4740) is held by the one hole in its middle: on a round plate's open stud, centred on it
    # (it went by its 2 x 2 box, its hole between four studs, joined to nothing)
    r2 = J(m.place_on_grid("6141", "Light_Bluish_Grey", cell=[1, 1], level=1))
    d = J(m.place_on_grid("4740", "Light_Bluish_Grey", cell=[1, 1], level=2))
    assert d["verdict"]["joined"] == {r2["id"]: {"pin": 1}} and not d["verdict"]["collisions"]
    assert d["at"][0] == 30.0 and d["at"][2] == 30.0


def test_a_windscreen_faces_where_its_glass_looks_not_its_hinge(m):
    """face= went by what a part offers sideways first: a helicopter's windscreen (2483) asked to face -z had its
    hinge turned -z and its glass looking back (skyscraper, round 31); a windscreen with a handle the same."""
    J(m.place_on_grid("3958", "15", cell=[0, 0], level=0))
    for part, back in (("2483", "hinge_toward"), ("92474", "bar_toward")):
        for face, other in (("-z", "+z"), ("+x", "-x")):
            r = J(m.place_on_grid(part, "Trans_Clear", cell=[1, 1], level=1, face=face, dry_run=True))
            assert r["faces"]["glass_looks_toward"] == face and r["faces"][back] == other, (part, face, r["faces"])
            assert "glass's front" in r["faced"]
    plain = J(m.place_on_grid("3823", "Trans_Clear", cell=[1, 1], level=1, face="-z", dry_run=True))
    assert plain["turn"] == 0 and plain["faces"]["slope_looks_toward"] == "-z"     # one without: as it was
    assert "glass_looks_toward" not in J(m.place_on_grid("3040", "1", cell=[1, 1], level=1, face="-z",
                                                         dry_run=True))["faces"]


def test_corner_slopes_face_two_ways(m):
    seen = {}
    for t in (0, 90, 180, 270):
        r = J(m.place_on_grid("3045", "Red", cell=[0, 0], level=0, turn=t, dry_run=True))
        seen[t] = r["faces"]["slope_looks_toward"]
    assert len(set(seen.values())) == 4 and all(len(v) == 4 and v[1] == "x" and v[3] == "z" for v in seen.values())
    for t, f in seen.items():
        r = J(m.place_on_grid("3045", "Red", cell=[0, 0], level=0, face=f[2:] + f[:2], dry_run=True))
        assert r["faces"]["slope_looks_toward"] == f


def test_wall_facade_masonry_quoins_bands_arch_and_snot(m):
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    door = J(m.place_on_grid("60596", "15", cell=[6, 2], level=0, face="-z"))
    win = J(m.place_on_grid("60593", "15", cell=[2, 2], level=4, face="-z"))          # off the courses
    w = J(m.wall("Reddish_Brown", [[1, 2], [16, 9]], level=0, courses=8, bricks="masonry",
                 mix=[{"color": "Reddish_Brown", "share": 3}, {"color": "Dark_Orange", "share": 1}],
                 quoins="Light_Bluish_Grey",
                 bands=[{"plates": 1, "after": 5, "color": "Tan"}, {"courses": [7, 7], "color": "Tan", "bricks": "plain"}],
                 openings=[{"cells": [[9, 9], [10, 9]], "levels": [3, 12], "arch": "auto"}],
                 snot=[{"courses": [6, 6], "cells": [[3, 2], [14, 2]], "face": "-z"}]))
    assert w["collisions"] == [] and w["pieces"] == 1
    assert w["by_part"].get("98283", 0) > 10                          # masonry bricks
    assert set(w["colours"]) >= {"Reddish_Brown", "Dark_Orange", "Light_Bluish_Grey", "Tan"}
    assert w["arches"] and w["snot_ids"] and w["plates_round_what_stands_off_the_courses"] > 0
    assert {x["because"] for x in w["left_open"]} >= {f"{door['id']} stands there", f"{win['id']} stands there"}
    k2 = [c for c in w["courses"] if c["line"].startswith("k=2,")]
    assert k2[0]["bricks"].startswith("q2") and "s4" in " ".join(c["bricks"] for c in k2)
    assert J(m.check())["ok"]


def test_wall_side_studs_in_one_cell_and_the_masonry_face_by_colour(m):
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    # a band of one cell in a wall along z: its face says which line it is in
    w = J(m.wall("White", [[24, 10], [24, 20]], level=0, courses=4, bricks="masonry",
                 snot=[{"courses": [2, 2], "cells": [[24, 17], [24, 17]], "face": "-x"}]))
    assert w["collisions"] == [] and w["pieces"] == 1
    assert len(w["snot_ids"]) == 1 and isinstance(w["snot_ids"][0], str)       # one flat list
    # White has the masonry face as 1 x 2 only: the courses are laid in those, not in long plain bricks
    assert w["by_part"]["98283"] >= 2 * w["by_part"].get("3622", 0) and "masonry_face" not in w
    e = J(m.wall("White", [[2, 10], [2, 20]], level=0, courses=4, dry_run=True,
                 snot=[{"courses": [2, 2], "cells": [[5, 17], [5, 17]], "face": "-x"}]))
    assert "along z: i=2 to 2, k=10 to 20" in e["error"]
    # the fewest parts asked for: long plain bricks, and the reply says the face is on few of them
    f = J(m.wall("White", [[4, 2], [16, 2]], level=0, courses=3, bricks="masonry", fewest=True, dry_run=True))
    assert f["masonry_face"]["of"] > 0 and f["masonry_face"]["made_in_these_colours_as"]["White"] == ["1 x 2 (98283)"]


def test_a_corner_stone_keeps_its_end_off_a_jumpers_stud(m):
    """A post office's designer (round 34): wall(bricks="masonry", quoins=...) round arched 30044 windows by the
    corners put a jumper on each window's one stud, and a corner stone's end came down on the jumper's - the two
    bricks' ends ran into it (collisions in the wall's own reply). A shorter stone there, or none."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    for k in (2, 7):
        J(m.place_on_grid("30044", "White", cell=[2, k], to=[3, k], level=0))
    r = J(m.wall("Dark_Green", [[0, 2], [11, 7]], level=0, courses=5, bricks="masonry", quoins="Light_Bluish_Grey"))
    assert r["by_part"].get("15573") == 2 and r["collisions"] == [] and r["pieces"] == 1


def test_a_masonry_wall_in_a_colour_with_no_masonry_brick_warns(m):
    """An ice-cream shop's designer (round 34): wall("Bright_Light_Yellow", bricks="masonry") laid plain bricks,
    `laid_plain` was None (it is for walls two thick), and the wall was taken for masonry. Not one brick with the
    face: a warning, with the colours that have both lengths."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    r = J(m.wall("Bright_Light_Yellow", [[0, 0], [9, 7]], level=0, courses=3, bricks="masonry", dry_run=True))
    assert "not one of its 16 bricks has the masonry face" in r["warning"] and "Tan" in r["warning"]
    assert "warning" not in J(m.wall("Tan", [[0, 0], [9, 7]], level=0, courses=3, bricks="masonry", dry_run=True))


def test_a_wall_laid_in_shorter_bricks(m):
    """A lifeguard station's designer (round 34) was short of its part count in red, a colour with no masonry
    face: "an option on wall() to lay a given colour in shorter bricks". longest=N: no brick longer than N."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    plain = J(m.wall("Red", [[0, 0], [9, 7]], level=0, courses=3, dry_run=True))
    two = J(m.wall("Red", [[0, 0], [9, 7]], level=0, courses=3, longest=2, dry_run=True))
    assert set(two["by_part"]) == {"3004"} and two["bricks"] > 2 * plain["bricks"]
    r = J(m.wall("Red", [[0, 0], [9, 7]], level=0, courses=3, longest=3))
    assert set(r["by_part"]) <= {"3005", "3004", "3622"} and r["collisions"] == [] and r["pieces"] == 1


def test_a_wall_keeps_the_round_of_a_moon_gate_open(m):
    """Two inverted arches and an arch over them: the wall built round them bricked up the round (an inverted
    arch's shape fills only its ends above the curve). An arch keeps its whole box now."""
    J(m.place_on_grid("3811", "72", cell=[0, 0], level=0))
    for part, cell, lv, t in (("18653", [2, 2], 0, 0), ("18653", [5, 2], 0, 180), ("3455", [2, 2], 6, 0)):
        assert J(m.place_on_grid(part, "White", cell=cell, level=lv, turn=t))["verdict"]["joined"]
    w = J(m.wall("White", [[0, 2], [10, 2]], level=0, courses=5))
    assert w["collisions"] == [] and w["pieces"] == 1
    assert [c["bricks"] for c in w["courses"]][:3] == ["2 _6 3"] * 3


def test_wall_arches_measured_from_their_legs(m):
    """A 1 x 6 arch is open 4 wide between its legs (it was measured 2, a 4-wide hole got a 1 x 8 arch and 3307
    was refused); a stepped arch (6108) gets the courses on over each of its steps, not a plate above them."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    J(m.place_on_grid("3811", "2", cell=[32, 0], level=0))
    ops, x = [], 1
    for w in (1, 2, 4, 6, 10):
        ops.append({"cells": [[x, 4], [x + w - 1, 4]], "levels": [0, 12], "arch": "auto", "arch_color": "Tan"})
        x += w + 3
    w = J(m.wall("White", [[0, 4], [x, 4]], level=0, courses=7, openings=ops))
    assert [a["part"] for a in w["arches"]] == ["4490", "6182", "15254", "3308a", "6108"]
    assert w["collisions"] == [] and w["pieces"] == 1
    c = J(m.check())
    assert c["loose"] == [] and c["pieces"] == 1
    named = J(m.wall("White", [[2, 10], [16, 10]], level=0, courses=6, dry_run=True,
                     openings=[{"cells": [[6, 10], [9, 10]], "levels": [0, 9], "arch": "3307"}]))
    assert "error" not in named and named["arches"][0]["part"] == "3307"
    e = J(m.wall("White", [[2, 14], [20, 14]], level=0, courses=6, dry_run=True,
                 openings=[{"cells": [[6, 14], [13, 14]], "levels": [0, 9], "arch": "auto"}]))
    assert "8 wide" in e["error"] and "1, 2, 4, 6 and 10" in e["error"]


def test_wall_corner_stones_give_way_to_a_brick_across_an_opening(m):
    """A shed with corner stones and a door 6 wide in its front: the stones (two long) took the cells either side
    of the door, and the brick across it, exactly as long as the door, stood on nothing (the harbour, round 27)."""
    J(m.place_on_grid("3811", "2", cell=[16, 8], level=0))
    w = J(m.wall("Dark_Red", [[30, 24], [39, 28]], level=0, courses=5, quoins="White",
                 openings=[{"cells": [[32, 24], [37, 24]], "levels": [3, 12]},
                           {"cells": [[39, 25], [39, 26]], "levels": [0, 12]}]))
    assert w["collisions"] == [] and w["pieces"] == 1 and "unsupported" not in w
    assert "k=24, i 30..39 q1 8 q1" in [f"{c['line']} {c['bricks']}" for c in w["courses"]]
    assert J(m.check())["loose"] == []


def test_wall_two_studs_thick_with_an_arched_gate(m):
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    w = J(m.wall("White", [[2, 4], [21, 4]], level=0, courses=7, thick=2,
                 openings=[{"cells": [[10, 4], [13, 4]], "levels": [0, 12], "arch": "auto"}],
                 bands=[{"courses": [6, 6], "color": "Dark_Bluish_Grey"}]))
    assert w["thick"] == 2 and w["collisions"] == [] and w["pieces"] == 1 and len(w["arches"]) == 2
    assert w["colours"].get("Dark_Bluish_Grey") and w["top_level"] == 21
    d = J(m.wall("Light_Bluish_Grey", [[2, 10], [11, 17]], level=0, courses=3, thick=2, dry_run=True))
    assert d["dry_run"] and d["thick"] == 2 and d["bricks"] == 12
    # a band of side studs in a wall two thick: the brick with side studs on the face, a plain one behind
    s2 = J(m.wall("White", [[1, 27], [30, 28]], level=0, courses=6, thick=2,
                  snot=[{"courses": [4, 4], "cells": [[9, 27], [12, 27]], "face": "-z"}]))
    assert s2["collisions"] == [] and s2["pieces"] == 1 and s2["by_part"].get("30414") == 1
    t = J(m.place_on_grid("3069b", "Black", cell=[0, 0], on=s2["snot_ids"][0]))
    assert t["verdict"]["joined"] and not t["verdict"]["collisions"]


def test_a_band_over_no_course_is_said_and_a_course_recoloured_into_a_colour_never_made(m):
    """A bus's planner asked for courses [2, 2] of a wall two high (counting from 1) and got it all white with
    nothing said; recolouring the course instead raised "'str' object has no attribute 'get'" once the colour had
    gone in, as recolour's never_made_in was a list of names (round 34)."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    bus = J(m.new_submodel("tour_bus"))["model"]
    J(m.place_on_grid("3033", "White", cell=[0, 0], to=[9, 5], level=1, model=bus))
    e = J(m.wall("White", [[0, 0], [9, 5]], level=2, courses=2, bands=[{"courses": [2, 2], "color": "Medium_Azure"}],
                 model=bus))
    assert "counted from 0" in e["error"] and "0..1" in e["error"]
    w = J(m.wall("White", [[0, 0], [9, 5]], level=2, courses=2, bands=[{"courses": [0, 0], "color": "Medium_Azure"}],
                 model=bus))
    assert w["colours"].get("Medium_Azure") and w["colours"].get("White")
    r = J(m.recolour(w["ids_by_course"][1]["ids"], "Chrome_Gold", model=bus))
    assert r["recoloured"] and r["never_made_in"]["parts"] and "error" not in r
    row = r["never_made_in"]["parts"][0]
    assert row["colour"] == "Chrome_Gold" and "White" in row["comes_in"]


def test_physics_and_the_parts_list_of_a_parked_car(m):
    """A street's parked car, marked loose_on_purpose, was "floating" with "pieces": 2 in physics(), and
    bom(model=) raised TypeError (street block, round 31)."""
    J(m.place_on_grid("3958", "72", cell=[0, 0], level=0))
    J(m.place_on_grid("3001", "15", cell=[4, 4], level=1))
    m.new_submodel("car.ldr")
    J(m.place_on_grid("3795", "4", cell=[0, 0], level=0, model="car.ldr"))
    J(m.place_on_grid("3024", "1", cell=[0, 0], level=1, model="car.ldr"))
    car = J(m.add_part("car.ldr", "15", at=[20, -40, 20]))["id"]
    st = J(m.physics())["stability"]
    assert st["pieces"] == 2 and st["floating"]
    J(m.loose_on_purpose([car], why="parked"))
    st = J(m.physics())["stability"]
    assert st["pieces"] == 1 and st["floating"] == [] and st["loose_on_purpose"][0]["why"] == "parked"
    assert st["loose_on_purpose"][0]["n"] == 2 and all(x.startswith(car + ".") for x in st["loose_on_purpose"][0]["parts"])
    whole, one = J(m.bom()), J(m.bom(model="car.ldr"))
    assert whole["total"] == 4 and one["total"] == 2 and one["model"] == "car.ldr"
    assert sorted(r["part"] for r in one["parts"]) == ["3024", "3795"]
    assert "error" in J(m.bom(model="nothing.ldr"))
    # how far a part reaches past its cells, before it is placed (the street's designer learnt it from collisions)
    assert J(m.part_info("4079"))["reaches_past_its_cells"]["ldu"] == {"+z": 5.0}
    assert "reaches_past_its_cells" not in J(m.part_info("3001"))


def test_a_part_put_beside_a_stud_where_cells_meet_goes_onto_it(m):
    """A round brick put at a cell of an 18674 lay on its smooth top, half a cell off its middle stud, "joins
    nothing" and no more (skyscraper, round 31): the stud stands where four cells meet. Told of it in round 31,
    it goes onto it now - and a gem, a crown, a round plate put on a jumper, a lamp on a lamp post's top, by
    place_on_grid or place_many (round 32: a street block's lamp, a museum's gem and crown)."""
    J(m.place_on_grid("3958", "72", cell=[0, 0], level=0))
    t = J(m.place_on_grid("18674", "15", cell=[2, 2], level=1))
    r = J(m.place_on_grid("3062b", "15", cell=[2, 2], level=2))
    assert r["onto_the_stud_between_cells"]["of"] == t["id"] and r["verdict"]["joined"] == {t["id"]: {"stud": 1}}
    assert r["at"][0] == 60.0 and r["at"][2] == 60.0 and "warning" not in r
    assert "onto_the_stud_between_cells" not in J(m.place_on_grid("3062b", "15", cell=[7, 7], level=1))
    j = J(m.place_on_grid("15573", "White", cell=[0, 5], to=[1, 5], level=1))["id"]
    for part in ("30153", "39262", "4073"):
        r = J(m.place_on_grid(part, "Red", cell=[0, 5], level=2))
        assert r["verdict"]["joined"] == {j: {"stud": 1}} and r["verdict"]["collisions"] == [], part
        J(m.undo())
    post = J(m.place_on_grid("2039", "Black", cell=[3, 4], to=[4, 5], level=1))["id"]
    r = J(m.place_many([{"part": "4073", "color": "Yellow", "cell": [3, 4], "level": 22},
                        {"part": "30153", "color": "Red", "cell": [1, 5], "level": 2}]))
    assert [x["of"] for x in r["onto_studs_between_cells"]["parts"]] == [post, j]
    assert "joined_to_nothing" not in r and r["collisions"] == []


def test_what_the_designers_of_the_big_scenes_ran_into(m):
    """Round 31's frictions: a lattice fence taken for one with studs on top; list_parts of an old number whose
    rows say the new one; a cap and a crown loose on their heads; a figure's turn not kept by where_it_fits; a
    parts list cut at 200 lots without a word."""
    side = J(m.part_info("3185"))["connectors_by_side"]
    assert "top (-y)" not in side and "studs" in side["bottom (+y)"] and "stud holes" in side["-z"]
    assert J(m.part_info("3001"))["connectors_by_side"]["top (-y)"] == "8 studs"
    J(m.place_on_grid("3958", "72", cell=[0, 0], level=0))
    J(m.place_on_grid("4073", "4", cell=[5, 5], level=1))
    got = J(m.list_parts(part=["4073"]))
    assert got["renumbered"]["parts"] == {"4073": "6141"} and [r["part"] for r in got["parts"]] == ["6141"]
    for hat, cell in (("4485b", [1, 1]), ("39262", [3, 1])):
        f = J(m.minifig(cell=cell, level=1, face=0, headgear=hat))
        assert "headgear_warning" not in f and f["ids"]["head"] in m._sess().verdict(f["ids"]["headgear"])["joined"]
    assert J(m.check())["pieces"] == 1
    fits = J(m.where_it_fits("minifig", cells=[[0, 2], [5, 5]], turns=[90]))["fits"]
    assert fits and {f["face"] for f in fits} == {90}
    m.new_model("lots")
    J(m.place_on_grid("3811", "72", cell=[0, 0], level=0))
    cols = [c["name"] for c in J(m.colours(part="3024"))["colours"]][:70]
    items = [{"part": pn, "color": c, "cell": [k % 32, 3 * (k // 32) + j], "level": 1}
             for j, pn in enumerate(("3024", "3023", "3070b")) for k, c in enumerate(cols)]
    J(m.place_many(items))
    b = J(m.bom())
    assert b["lots"] > 200 and len(b["parts"]) == 200 and b["parts_cut"]["lots"] == b["lots"]
    assert "offset=200" in b["parts_cut"]["what"]
    rest = J(m.bom(offset=200))
    assert len(rest["parts"]) == b["lots"] - 200 and "next" not in rest["parts_cut"]["what"]
    # said before the rows, and what they add up to (round 33: a designer summed 200 rows for the total)
    assert list(b)[0] == "parts_cut" and b["parts_cut"]["parts_in_these_rows"] == sum(r["count"] for r in b["parts"])
    assert b["parts_cut"]["parts_in_these_rows"] + rest["parts_cut"]["parts_in_these_rows"] == b["total"]


def test_a_rider_stands_in_the_saddle_of_a_horse(m):
    """As the castle sets have it: the saddle one plate up on the horse's two studs, the rider standing on the
    saddle's two (legs straight under its flaps), looking the way the horse looks. A bare horse gets a saddle;
    one undo takes rider and saddle; a saddle put on by attach() is LDraw's own overlap, not a collision."""
    h = J(m.add_part("4493c01", "15", at=[60, -57, 60], rot=[0, 0, 1, 0, 1, 0, -1, 0, 0]))["id"]
    f = J(m.minifig(seat=h))
    saddle = f["seat"]["saddle_added"]["id"]
    assert f["joined"] == {saddle: {"stud": 2}} and f["collisions"] == [] and f["looks_toward"] == "-x"
    c = J(m.check())
    assert c["pieces"] == 1 and c["collisions"] == []
    m.undo()
    assert [r["part"] for r in J(m.list_parts())["parts"]] == ["4493c01"]
    a = J(m.attach("4491b", "Red", onto=[h]))
    assert a["verdict"]["joined"] == {h: {"stud": 2}} and a["verdict"]["collisions"] == []
    f = J(m.minifig(seat=h))
    assert "saddle_added" not in f["seat"] and f["joined"] == {a["id"]: {"stud": 2}} and f["collisions"] == []


def test_a_rider_leans_with_a_horse_that_rears_or_stands_on_a_slope(m):
    """Round 31 refused a rider on a horse that is not upright: rearing (its head up 25 degrees) or on a slope
    across (15 degrees), the rider now stands in the saddle as on a level horse, leaning with it; one tipped
    over (70 degrees) is still refused."""
    Ry = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float)
    for i, (ax, deg) in enumerate(((0, -25), (2, 15))):
        t = np.radians(deg)
        c_, s_ = np.cos(t), np.sin(t)
        Rl = np.array([[1, 0, 0], [0, c_, -s_], [0, s_, c_]]) if ax == 0 else np.array([[c_, -s_, 0], [s_, c_, 0], [0, 0, 1]])
        h = J(m.add_part("4493c01", "15", at=[60 + 200 * i, -57, 60], rot=(Ry @ Rl).round(9).reshape(-1).tolist()))["id"]
        f = J(m.minifig(seat=h))
        saddle = f["seat"]["saddle_added"]["id"]
        assert f["joined"] == {saddle: {"stud": 2}} and f["collisions"] == [] and f["looks_toward"] == "-x"
        assert "leans" in f["seat"]
    c = J(m.check())
    assert c["pieces"] == 2 and c["collisions"] == []
    t = np.radians(-70)
    Rl = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
    h = J(m.add_part("4493c01", "15", at=[600, -57, 60], rot=(Ry @ Rl).round(9).reshape(-1).tolist()))["id"]
    assert "tipped over" in J(m.minifig(seat=h))["error"]


def test_a_figure_at_a_table_too_low_is_told_how_far_to_raise_it(m):
    """Round 34's seaside café stood its tables - a 14769 on a 3062b - on the floor: the top's underside 3 plates
    over the chair's foot, half a plate into the seated diners' legs, and minifig() said only "into p412, 2.0 LDU".
    The café tables of the modular buildings (10243, 10246, 10261, 10270) stand the underside of their top half a
    plate over a seated figure's legs, 4 plates over a 4079's foot : the
    reply says how much higher, and how far the top reaches back past the figure - with clear=True too."""
    for raised in (0, 1):
        m.new_model(f"cafe{raised}")
        J(m.place_on_grid("3958", "Dark_Bluish_Gray", cell=[0, 0], level=0))
        chair = J(m.place_on_grid("4079", "Reddish_Brown", cell=[2, 1], level=1))["id"]
        for i in range(raised):
            J(m.place_on_grid("3024", "White", cell=[2, 0], level=1 + i))
        leg = J(m.place_on_grid("3062b", "White", cell=[2, 0], level=1 + raised))["id"]
        J(m.attach("14769", "White", onto=[leg]))
        refused = J(m.minifig(seat=chair, clear=True))
        assert "error" in refused and "table" in refused["runs_into"]
        t = J(m.minifig(seat=chair))["runs_into"]["table"]
        if raised:
            assert "raise" not in t                                     # (the legs clear: half a plate under it)
        else:
            assert "is at level 4, 2 plates over what the figure sits on" in t["raise"]
            assert "legs reach level 4.5: raise the table 1 plate" in t["raise"] and "10243" in t["raise"]
        assert "set the table (or the chair) 1 stud further off" in t["too_near"]


def test_small_things_the_designers_of_a_fair_ran_into(m):
    """move_part takes a list as remove_part does; set_step sets the ids still there and says the others;
    colours("3062b") is a part's number."""
    J(m.place_on_grid("3958", "72", cell=[0, 0], level=0))
    a = J(m.place_on_grid("3005", "4", cell=[1, 1], level=1))["id"]
    b = J(m.place_on_grid("3005", "4", cell=[3, 3], level=1))["id"]
    r = J(m.move_part([a, b], by=[0, -8, 0]))
    assert "error" not in r
    assert [p["at"][1] for p in J(m.list_parts(part="3005"))["parts"]] == [-40.0, -40.0]     # (-32 before)
    r = J(m.set_step([a, "p99", b], 3))
    assert r["not_found"]["ids"] == ["p99"] and r["ids"] == [a, b]
    assert "error" in J(m.set_step(["p99"], 3))
    c = J(m.colours("3062b"))
    assert c["n"] > 10 and all("sets" in x for x in c["colours"])


def test_roller_coaster_track_is_told_and_laid(m):
    """part_info says where a coaster piece's ends are, a curve's centre and radius, and where a car rides; the
    straights take studs under their ends as the curve does (overlay/coaster.dat)."""
    t = J(m.part_info("25061"))["track"]
    assert t["curve"]["centre"] == [0.0, 0.0, 0.0] and t["curve"]["radius_studs"] == 12.0
    assert sorted(e["at"] for e in t["ends"]) == [[0.0, 0.0, 240.0], [240.0, 0.0, 0.0]]
    assert J(m.part_info("25059"))["track"]["straight"]["run_studs"] == 16.0
    assert J(m.part_info("26559"))["track"]["straight"]["drop"]["bricks"] == 6.0
    assert "track" not in J(m.part_info("3001"))
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    for p_, near in (("25059", [200, 0, 200]), ("26022", [300, 0, 500])):
        a = J(m.attach(p_, "4", onto=["p1"], near=near))
        assert a["verdict"]["joined"] == {"p1": {"stud": 4}} and a["verdict"]["collisions"] == []
    m.new_model("ride")
    J(m.add_part("25059", "4", at=[0, 0, 0]))
    car = J(m.add_part("26021c01", "15", at=[0, -46, 0]))["id"]
    assert m._sess().verdict(car)["collisions"] == []


def test_prefer_slides_a_part_along_a_free_seat(m):
    """attach(prefer=) slides a part on a seat that slides as near the point as it goes, as near= does: a pin
    half out of a Technic brick toward the next building, a wheel along its axle (the street block's and the
    station's designers; frozen_BS left both where the seat was listed)."""
    b = J(m.add_part("3700", "4", at=[0, 0, 0]))["id"]
    s = m._sess()
    for z in (30, -30):
        a = J(m.attach("2780", "0", onto=[b], prefer=[0, 14, z]))
        assert abs(s.extent(a["id"])["centre"][2] - (22.0 if z > 0 else -22.0)) < 0.5
        m.undo()
    ax = J(m.add_part("3708", "71", at=[0, 100, 0], rot=[1, 0, 0, 0, 0, -1, 0, 1, 0]))["id"]
    w = J(m.attach("3482", "15", onto=[ax], prefer=[50, 100, 0]))
    assert s.extent(w["id"])["centre"] == [50.0, 100.0, 0.0]


def test_two_strings_over_one_axle_each_meet_it_where_they_come(m):
    """A long guide (an axle) is met where the string comes to it, not at its middle: a castle's two drawbridge
    chains over one shared axle both ran to its middle and crossed (round 31)."""
    import numpy as np
    from brickcad import strings, motion
    J(m.place_on_grid("3958", "72", cell=[0, 0], level=0))
    s = m._sess()
    ax = J(m.add_part("3708", "0", at=[60, -100, 60], rot=[0, 0, 1, 0, 1, 0, -1, 0, 0]))["id"]      # along z
    f1 = J(m.place_on_grid("3005", "4", cell=[0, 0], level=1))["id"]
    f2 = J(m.place_on_grid("3005", "4", cell=[0, 5], level=1))["id"]
    l1 = J(m.add_part("3005", "1", at=[110, -40, 10]))["id"]
    l2 = J(m.add_part("3005", "1", at=[110, -40, 110]))["id"]
    for nm_, d_, l_ in (("a", f1, l1), ("b", f2, l2)):
        assert "error" not in J(m.add_string(nm_, d_, l_, over=[ax]))
    mech, insts, owners, rep, mname = motion.build(s, None)
    z = {name: round(float(G["guides"][0]["p"][2]), 1) for name, G, err in strings.geometries(s, mech, insts, owners, None)}
    assert z == {"a": 10.0, "b": 110.0}


def test_plan_maps_each_part_by_its_shape(m):
    J(m.place_on_grid("3031", "2", cell=[0, 0], level=0))
    J(m.place_on_grid("3031", "2", cell=[4, 0], level=0))
    arch = J(m.place_on_grid("3455", "15", cell=[0, 0], to=[5, 0], level=1))           # an arch 1 x 6
    shape, box = J(m.plan(1)), J(m.plan(1, by="box"))
    row = lambda p: next(r for r in p["map"] if r.startswith("k=  0"))
    # by its box the arch fills its six cells; by its shape only its legs, and the plate's studs show under it
    assert row(box).split()[-1][:6] == "######" and row(shape).split()[-1][:6] == "##oo##"
    top = J(m.plan(0, part=arch["id"]))
    assert top["levels"][-1]["map"][0].split()[-1][:6] == "######"                       # the crown is whole
    assert J(m.plan(1, by="cube")).get("error")


def test_a_figure_sits_on_a_chair_and_keeps_its_arms_out_of_its_head(m):
    J(m.place_on_grid("3958", "72", cell=[0, 0], level=0))
    for t, cell, look in ((0, [1, 1], "-z"), (90, [4, 1], "-x"), (180, [1, 4], "+z")):
        c = J(m.place_on_grid("4079", "Reddish_Brown", cell=cell, level=1, turn=t))
        f = J(m.minifig(seat=c["id"], headgear=""))
        assert f["joined"] == {c["id"]: {"stud": 2}} and f["collisions"] == [] and f["looks_toward"] == look
        assert f["seat"]["level"] == 2.0                    # the chair's seat: a plate above what it stands on
    assert J(m.check())["ok"]
    assert "error" in J(m.minifig(seat="p99"))
    # right at a counter as high as its shoulders: hanging, the hands are in the counter; raised, they were
    # put into its own head (150 degrees) - now only a pose clear of both is taken
    m.new_model("counter")
    J(m.place_on_grid("3958", "72", cell=[0, 0], level=0))
    for h in range(3):
        J(m.place_on_grid("3010", "70", cell=[0, 1], level=1 + 3 * h))
    J(m.place_on_grid("2431", "15", cell=[0, 1], level=10))
    f = J(m.minifig(cell=[1, 2], level=1, face=0, near=0))
    assert "arms_run_into_the_figure" not in f and f["arms"]["right"] != 150 and "further" in f["arms"]["note"]
    # (its head is in the counter's top by 0.9 LDU there: by default it stands a stud back, clear - round 34)
    m.undo()
    b = J(m.minifig(cell=[1, 2], level=1, face=0, dry_run=True))
    assert b["moved_from"] == [1, 2] and b["feet_on"] == [[1, 3], [2, 3]] and b["verdict"]["collisions"] == []


def test_a_figures_own_hair_is_no_collision(m):
    """92081 is drawn 0.9 LDU into the standard head under it - in an official cinema (10232) as on every figure
    of a town square and a city centre - and 59363 lies on the torso's shoulders: check() called both collisions,
    which minifig() had not said. Within 1 LDU they are the figure's own fit (`tight`); a hair in another
    figure's torso is still a collision (round 33)."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    for i, h in enumerate(("92081", "59363")):
        f = J(m.minifig(cell=[2 + 4 * i, 3], level=0, face=180, headgear=h, head_part="3626cp01", arms=[60, 0]))
        assert f["collisions"] == []
    c = J(m.check())
    assert c["collisions"] == [] and {tuple(sorted(x["parts"])) for x in c["tight"]} >= \
        {("3626cp01.dat", "92081.dat"), ("59363.dat", "973.dat")}
    a = J(m.minifig(cell=[12, 3], level=0, face=0, headgear="59363"))
    s = m._sess()
    hair = s.find(a["ids"]["headgear"])
    m.move_part(a["ids"]["headgear"], at=[float(x) for x in np.asarray(hair.m, float)[:3, 3] + [0.0, 16.0, 0.0]])
    assert any("59363.dat" in x["parts"] for x in J(m.check())["collisions"])


def test_a_refused_seat_names_what_is_in_the_way(m):
    """A suitcase asked into the hand of a figure between two walls was refused with "most often with p12. Filled
    already: p8:c0 by p6" - the hand's wrist, which its arm fills and nothing else would go in - and p12 had to
    be looked up. What is in the way is named with its part and place, and only filled connectors this part
    could have taken are listed (round 33: a city centre's builder)."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    f = J(m.minifig(cell=[4, 4], level=0, face=0))
    J(m.wall("Tan", [[2, 3], [7, 3]], level=1, courses=6))
    J(m.wall("Tan", [[2, 5], [7, 5]], level=1, courses=6))
    r = J(m.attach("4449", "Reddish_Brown", onto=[f["ids"]["hand_right"]]))
    assert re.search(r"most often with p\d+ \(\d+ at \[-?\d+, -?\d+, -?\d+\]\)", r["error"]), r
    assert "Filled already" not in r["error"]


def test_a_figure_placed_into_something_says_so_right_after_its_ids(m):
    """A figure is placed into what is in its way, as add_part places - and a city centre's builder, printing a
    seated figure's arms and hair, took it for clear and found its torso in a chair with check() (round 33).
    What it stands in comes right after the ids, by part and place."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    ch = J(m.place_on_grid("4079", "4", cell=[4, 4], level=1))
    J(m.place_on_grid("3005", "1", cell=[4, 4], level=6))
    f = J(m.minifig(seat=ch["id"]))
    assert list(f)[:2] == ["ids", "runs_into"]
    assert f["runs_into"]["parts"][0].startswith(f"its torso {f['ids']['torso']} into p3 (3005 at [")
    assert "runs_into" not in J(m.minifig(cell=[10, 10], level=0))


def test_a_figure_whose_leg_comes_a_step_late_is_named_as_put_in_apart(m):
    """A seated figure's hips and legs go in as one piece. A city centre's roof had one leg a step after its hips
    and other leg: assembly_check said `in_that_order` false with `out_of_order` null, and its builder could not
    see what was out of order (round 33). The piece is named, with the steps it is spread over."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0, step=1))
    ch = J(m.place_on_grid("4079", "4", cell=[4, 4], level=1, step=2))
    ids = J(m.minifig(seat=ch["id"], step=3))["ids"]
    assert J(m.assembly_check())["in_that_order"] and "pieces_put_in_apart" not in J(m.assembly_check())
    J(m.set_step([ids["leg_left"]], 4))
    a = J(m.assembly_check())
    assert a["in_that_order"] is False and "(pieces_put_in_apart)" in a["says"]
    assert a["pieces_put_in_apart"]["pieces"] == [dict(parts=[ids["hips"], ids["leg_right"], ids["leg_left"]],
                                                       steps=[3, 4])]
    J(m.plan_steps())
    assert J(m.assembly_check())["in_that_order"]
    # (seconds of its own: a town square's 2,887 units ran out of the 60 with none looked at - round 33)
    assert J(m.assembly_check(budget=20))["in_that_order"]


def test_a_picture_framed_on_a_box(m):
    """A town square's designer wrote a helper for close-ups: a box, turned into ids with list_parts(box=), as
    frame= (round 33). frame= takes the box: the parts wholly in it - or, none being, those that come into it
    but for what spans right across it, the baseplate under it."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    ids = [J(m.place_on_grid("3001", "4", cell=[2 + 4 * i, 2], level=1))["id"] for i in range(6)]
    r = J(m.render_model(frame=[[0, -40, 0], [260, 0, 100]], width=200, height=150))
    assert r["picture"].endswith(".png") and r["framed"] == 2                   # the two bricks wholly in it
    r = J(m.render_model(frame=[[0, -40, 0], [100, 0, 100]], width=200, height=150))
    assert r["framed"] == 1 and r["in_front"][0]["id"] == ids[1]                 # the brick it reaches into
    assert "no part comes into that box" in J(m.render_model(frame=[[2000, -40, 2000], [2100, 0, 2100]]))["error"]


def test_a_figure_sits_on_a_bench_placed_from_a_submodel(m):
    """A town square's eight benches, one submodel placed eight times: minifig(seat="p100.p97") was told to give
    'p97' with model='bench.ldr' - a figure on every copy of the bench. It sits on that copy, in the model it
    is asked in (round 33)."""
    J(m.place_on_grid("3958", "72", cell=[0, 0], level=0))
    m.new_submodel("bench.ldr")
    J(m.place_on_grid("3005", "Black", cell=[0, 0], level=0, model="bench.ldr"))
    top = J(m.place_on_grid("3710", "Reddish_Brown", cell=[0, 0], to=[3, 0], level=3, model="bench.ldr"))["id"]
    a = J(m.add_part("bench.ldr", "16", at=[20, -8, 40]))["id"]
    b = J(m.add_part("bench.ldr", "16", at=[20, -8, 80]))["id"]
    f = J(m.minifig(seat=f"{b}.{top}", headgear=""))
    assert "error" not in f and f["seat"]["on"] == f"{b}.{top}" and f["collisions"] == []
    assert f["joined"] == {f"{b}.{top}": {"stud": 2}} or list(f["joined"]) == [b]
    hips = J(m.inspect_part(f["ids"]["hips"]))["box"]
    assert 90 <= (hips["low"][2] + hips["high"][2]) / 2 <= 120         # on the second bench (z 80-100), not the first
    assert a != b and J(m.check())["ok"]


def test_two_on_a_bench_four_studs_long_sit_shoulder_to_shoulder_and_six_studs_seat_them_clear(m):
    """A seaside town's planner sat two figures on a bench 4 studs long: the second went two studs from the first,
    nine collisions at the arms were said and nothing of why - read as "both on the same spot" (round 34)."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    for L, plate, k0 in ((4, "3020", 4), (6, "3795", 10)):
        seat = J(m.place_many([
            {"part": "3622", "color": "Dark_Bluish_Grey", "cell": [6, k0], "to": [6, k0 + 2], "level": 0},
            {"part": "3622", "color": "Dark_Bluish_Grey", "cell": [5 + L, k0], "to": [5 + L, k0 + 2], "level": 0},
            {"part": plate, "color": "Reddish_Brown", "cell": [6, k0], "to": [5 + L, k0 + 1], "level": 3}]))["ids"][2]
        a = J(m.minifig(seat=seat, headgear=""))
        b = J(m.minifig(seat=seat, headgear=""))
        assert a["collisions"] == [] and "shoulder_to_shoulder" not in a["seat"]
        assert abs(a["seat"]["at"][0] - b["seat"]["at"][0]) == (40 if L == 4 else 60)
        if L == 4:
            assert "shoulder_to_shoulder" in b["seat"] and "6 studs long" in b["runs_into"]["why"]
        else:
            assert b["collisions"] == [] and "shoulder_to_shoulder" not in b["seat"]


def test_a_piece_meant_to_lie_loose_is_no_fault(m, tmp_path):
    J(m.place_on_grid("3958", "72", cell=[0, 0], level=0))
    J(m.place_on_grid("3001", "15", cell=[4, 4], level=1))
    m.new_submodel("car.ldr")
    J(m.place_on_grid("3795", "4", cell=[0, 0], level=0, model="car.ldr"))
    car = J(m.add_part("car.ldr", "15", at=[20, -40, 20]))["id"]              # over the plate, on none of its studs
    assert J(m.check())["pieces"] == 2
    r = J(m.loose_on_purpose([car], why="parked: it lifts off"))
    assert r["pieces"] == 1 and r["loose_on_purpose"][0]["why"] == "parked: it lifts off"
    rv = J(m.review())
    assert not any(x["what"].startswith("the model is in") for x in rv["must_fix"]) and rv["facts"]["loose_on_purpose"]
    path = str(tmp_path / "street.mpd")
    J(m.save_model(path))
    J(m.open_model(path))
    assert J(m.check())["ok"]                                                   # the mark is kept in the file
    assert J(m.loose_on_purpose(clear=True))["pieces"] == 2
    assert "error" in J(m.loose_on_purpose(["p77"]))


def test_plan_steps_cuts_a_placed_submodel_of_one_step_too(m):
    """A boat of 54 parts built in one step stayed one page of the booklet: plan_steps planned the scene and
    said nothing of the boat (harbour and night market, round 27)."""
    J(m.place_on_grid("3958", "72", cell=[0, 0], level=0))
    m.new_submodel("cart.ldr")
    J(m.place_on_grid("3795", "4", cell=[0, 0], level=0, model="cart.ldr"))
    for n, cell in enumerate([[0, 0], [2, 0], [4, 0], [0, 1], [2, 1], [4, 1], [1, 0], [3, 0]]):
        J(m.place_on_grid("3004", "15", cell=cell, level=1 + 3 * (n // 6), model="cart.ldr"))
    J(m.add_part("cart.ldr", "15", at=[0, -8, 0]))
    J(m.place_on_grid("3001", "1", cell=[4, 4], level=1))
    J(m.place_on_grid("3001", "1", cell=[4, 4], level=4))
    r = J(m.plan_steps(max_parts=4))
    cut = r["submodels_cut_into_steps"]
    assert [c["model"] for c in cut] == ["cart.ldr"] and cut[0]["parts"] == 9 and cut[0]["steps"] >= 3
    J(m.undo())                                                         # one undo: the cart's steps too
    again = J(m.plan_steps(max_parts=4, dry_run=True))
    assert again["submodels_it_would_cut_into_steps"][0]["model"] == "cart.ldr"


def test_plan_steps_names_the_submodels_that_keep_big_steps(m):
    """A skyscraper's designer cut the main model's steps anew (keep_steps=False) and still had each floor's
    facade in steps of a hundred parts: a submodel keeps its own steps, and nothing said so (round 31)."""
    J(m.place_on_grid("3958", "72", cell=[0, 0], level=0))
    m.new_submodel("floor.ldr")
    J(m.place_on_grid("3958", "15", cell=[0, 0], level=0, model="floor.ldr", step=1))
    for n in range(14):
        J(m.place_on_grid("3005", "15", cell=[n % 6, n // 6], level=1, model="floor.ldr", step=2))
    J(m.add_part("floor.ldr", "15", at=[0, -8, 0]))
    r = J(m.plan_steps(max_parts=6, keep_steps=False))
    assert [x["model"] for x in r["submodels_with_big_steps"]] == ["floor.ldr"]
    assert r["submodels_with_big_steps"][0]["parts"] == 14 and "model=<its name>" in r["submodels_how"]
    assert list(r)[:3] == ["n_steps", "submodels_with_big_steps", "submodels_how"]   # read before the long lists
    # the max_parts asked for, not another (a bus depot asked 10 and read 8, round 35)
    assert "max_parts or not" in r["submodels_how"] and "keep_steps=False, max_parts=6)" in r["submodels_how"]
    J(m.plan_steps(model="floor.ldr", max_parts=6, keep_steps=False))
    assert "submodels_with_big_steps" not in J(m.plan_steps(max_parts=6, dry_run=True))


def test_the_size_of_a_model_with_a_part_turned_at_an_angle(m):
    """A round brick turned 45 degrees is still 2 studs across: the size took its box turned with it (2.8 studs),
    and plants scattered at angles made a model on a 32 x 32 plate 33 x 33 (garden, harbour, night market)."""
    import math
    c, s_ = math.cos(math.pi / 4), math.sin(math.pi / 4)
    J(m.add_part("3941", "15", at=[0, 0, 0], rot=[c, 0, s_, 0, 1, 0, -s_, 0, c]))
    d = J(m.describe_model())
    assert d["size_studs"] == [2.0, 2.0]


def test_minifig_and_place_many_say_a_colour_never_made(m):
    """place_on_grid said so; a figure's torso and arms, and flowers laid by place_many, in colours no set had
    them in were made without a word - review() said it at the end (tram stop, garden)."""
    J(m.place_on_grid("3958", "72", cell=[0, 0], level=0))
    f = J(m.minifig(cell=[1, 1], level=1, torso="Medium_Azure"))
    assert {"973", "3818", "3819"} <= {x["part"] for x in f["never_made_in"]["parts"]}
    # (the colours the torso and both arms all came in - the lists of 973, 3818 and 3819 are not the same: a site
    # planner turned torsos white one by one until it had them crossed by hand, round 33)
    whole = f["never_made_in"]["whole_figure"]
    assert set(whole) == {"torso", "nearest", "what"} and "White" in whole["torso"] and "Medium_Azure" not in whole["torso"]
    # placed all the same, and said so - with the colour nearest the one asked: each part's own, and the one of the
    # colours all three came in (a bus depot read its torso in Medium_Azure as refused; round 35)
    assert "placed all the same" in f["never_made_in"]["what"]
    torso_row = next(x for x in f["never_made_in"]["parts"] if x["part"] == "973")
    assert torso_row["nearest"] not in ("Medium_Azure", None)
    from brickcad.catalog import Catalog
    s_ = m._sess()
    cat = Catalog(s_.lib)
    for c_ in whole["torso"] + [whole["nearest"]["torso"]]:          # (the nearest: of all they came in, not the 12)
        code = s_._color(c_)
        assert all(code in (cat.colours_of(p_) or {}) for p_ in ("973", "3818", "3819")), c_
    p = J(m.place_many([{"part": "4150", "color": "Bright_Green", "cell": [4, 4], "level": 1}]))
    assert [x["part"] for x in p["never_made_in"]["parts"]] == ["4150"]
    assert "never_made_in" not in J(m.place_many([{"part": "3003", "color": "Red", "cell": [4, 0], "level": 1}]))
    # a torso is sold with its arms on and the inventories list the torso: a dark purple (Medium_Lilac) torso
    # is in sets, its arms on their own in none - the arms were said never made in it (round 33's market street)
    g = J(m.minifig(cell=[6, 6], level=1, torso="Dark_Purple"))
    assert not {"973", "3818", "3819"} & {x["part"] for x in (g.get("never_made_in") or {}).get("parts", [])}
    assert "Medium_Lilac" in {c["name"] for c in J(m.colours(part="3818"))["colours"]}


def test_a_figure_with_its_feet_in_floor_tiles_is_told_so_and_where_it_stands_clear(m):
    """A figure put on studs that floor tiles cover: `feet_into` names the tiles, how deep, and the level on top
    of them (in the verdict only, as a number, before)."""
    J(m.place_on_grid("3958", "72", cell=[0, 0], level=0))
    t = J(m.place_on_grid("3068b", "15", cell=[0, 0], level=1))["id"]
    f = J(m.minifig(cell=[0, 0], level=1, torso="Red"))
    assert f["feet_into"]["parts"] == [t] and f["feet_into"]["ldu"] == 4.0 and "level 2" in f["feet_into"]["what"]
    assert "feet_into" not in J(m.minifig(cell=[4, 4], level=1, torso="Red"))


def test_a_step_that_builds_a_part_before_what_holds_it_is_said_at_once(m):
    """set_step that leaves a part before everything it is joined to - built in the air - says so in its reply
    (a cinema's balcony: found by assembly_check, much later); the ground and a sound order say nothing."""
    J(m.place_on_grid("3958", "72", cell=[0, 0], level=0))
    a = J(m.place_on_grid("3001", "4", cell=[0, 0], level=1, step=2))["id"]
    b = J(m.place_on_grid("3001", "1", cell=[0, 0], level=4, step=3))["id"]
    assert "built_before_what_holds_them" not in J(m.set_step([b], 4))
    r = J(m.set_step([a], 5))                      # the brick under b now comes after it
    rows = r["built_before_what_holds_them"]["parts"]
    assert [x["id"] for x in rows] == [b] and rows[0]["joined_to"] == {a: 5}
    assert "built_before_what_holds_them" not in J(m.set_step([a], 2))


def test_set_step_checks_what_holds_what_again_only_when_a_part_has_moved(m, monkeypatch):
    """The campus's merge: set_step 2.5-8 s a call in 29,788 parts - each that changed a step worked out the scene's
    whole check again, to name the parts built before what holds them, though a step moves nothing. Steps changed
    one after another check it once; a part placed or moved is seen."""
    J(m.place_on_grid("3958", "72", cell=[0, 0], level=0))
    a = J(m.place_on_grid("3001", "4", cell=[0, 0], level=1, step=2))["id"]
    b = J(m.place_on_grid("3001", "1", cell=[0, 0], level=4, step=3))["id"]
    s = m._sess()
    n = [0]
    real = s.an.check

    def counted(*a_, **k_):
        n[0] += 1
        return real(*a_, **k_)
    monkeypatch.setattr(s.an, "check", counted)

    def stepped(ids, step):
        k0 = n[0]
        r_ = J(m.set_step(ids, step))
        return r_, n[0] - k0
    r, k = stepped([b], 4)
    assert "built_before_what_holds_them" not in r and k <= 1
    r, k = stepped([a], 5)                         # the brick under b now comes after it
    assert [x["id"] for x in r["built_before_what_holds_them"]["parts"]] == [b] and k == 0
    r, k = stepped([a], 2)
    assert "built_before_what_holds_them" not in r and k == 0
    r, k = stepped([b], 1)
    assert [x["id"] for x in r["built_before_what_holds_them"]["parts"]] == [b] and k == 0
    stepped([b], 4)
    c = J(m.place_on_grid("3024", "14", cell=[5, 5], level=1, step=2))["id"]    # something placed
    r, k = stepped([c], 1)
    assert "built_before_what_holds_them" not in r and k == 1
    J(m.move_part(b, by=[0, 24, 80]))              # b off the brick under it, down onto the plate beside it
    r, k = stepped([b], 1)
    assert "built_before_what_holds_them" not in r and k == 1
    J(m.undo())
    J(m.undo())                                    # the step, then the move: b on the brick again, at step 4
    r, k = stepped([b], 1)
    assert [x["id"] for x in r["built_before_what_holds_them"]["parts"]] == [b]


def test_a_step_given_to_a_part_inside_a_submodel_is_said_to_be_its_own(m):
    J(m.place_on_grid("3958", "72", cell=[0, 0], level=0))
    m.new_submodel("car.ldr")
    J(m.place_on_grid("3795", "4", cell=[0, 0], level=0, model="car.ldr"))
    b = J(m.place_on_grid("3001", "4", cell=[0, 0], level=1, model="car.ldr"))["id"]
    car = J(m.add_part("car.ldr", "15", at=[20, -8, 20]))["id"]
    r = J(m.set_step([f"{car}.{b}"], 116))
    assert "car.ldr's own building" in r["inside_a_submodel"][0] and f"set_step(['{car}'], n)" in r["inside_a_submodel"][0]
    assert "inside_a_submodel" not in J(m.set_step([car], 5))
    # a part of the submodel named by its own id where the model places the submodel: the error says how
    e = J(m.drive(b, by=10))
    assert f"{car}.{b}" in e["error"]


def test_a_floor_that_slides_out_from_under_a_canopy_names_the_canopy(m):
    """A museum's ground floor came off "up, then +x" - lifted a little and slid out sideways - and nothing said
    what stood over it (round 32): a canopy of the base, over the floor's edge."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    J(m.new_submodel("floor1.ldr"))
    J(m.place_on_grid("3958", "Tan", cell=[0, 0], level=0, model="floor1.ldr"))
    for lv in (1, 4, 7):
        J(m.place_on_grid("3009", "Red", cell=[0, 0], to=[5, 0], level=lv, model="floor1.ldr"))
        J(m.place_on_grid("3009", "Red", cell=[0, 5], to=[5, 5], level=lv, model="floor1.ldr"))
    fl = J(m.add_part("floor1.ldr", at=[0, 0, 0]))["id"]
    for lv in range(0, 12, 3):
        J(m.place_on_grid("3003", "White", cell=[3, 7], to=[4, 8], level=lv))
    beam = J(m.place_on_grid("3460", "White", cell=[3, 1], to=[3, 8], level=12))["id"]
    beam2 = J(m.place_on_grid("3460", "White", cell=[4, 1], to=[4, 8], level=12))["id"]
    row = J(m.lift_off(["floor1.ldr"]))["sections"][0]
    assert row["comes_off_up"] is False and row["comes_out_only"][0] == "up"
    assert row["going_up_runs_into"]["runs_into"] == beam and row["going_up_runs_into"]["runs_into_what"] == "3460"
    assert row["says"].startswith(f"lifted straight up it runs into {beam} (3460)")
    # (and which of its parts meets which: the wall's top course under the beams - round 35's campus block asked
    # "your part X hits part Y after N LDU")
    st = row["going_up_runs_into"]
    top_course = {x["id"] for x in J(m.list_parts(model="floor1.ldr", part="3009"))["parts"] if x["levels"][0] == 7}
    assert st["meets"] in (beam, beam2) and st["its_part"].startswith(fl + ".")
    assert st["its_part"].split(".")[1] in top_course and f"- its {st['its_part']} meets {st['meets']}" in row["says"]


def test_a_floor_that_does_not_lift_names_what_stops_it_not_what_it_stands_on(m):
    """A market's shop floor did not lift off: in_the_way named the baseplate under it beside the lamp head under
    its cornice that stopped it (round 33) - the baseplate holds it down and to the sides, never up."""
    base = J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))["id"]
    J(m.new_submodel("floor1.ldr"))
    J(m.place_on_grid("3958", "Tan", cell=[0, 0], level=0, model="floor1.ldr"))
    for lv in (1, 4, 7):
        J(m.place_on_grid("3009", "Red", cell=[0, 0], to=[5, 0], level=lv, model="floor1.ldr"))
        J(m.place_on_grid("3009", "Red", cell=[0, 5], to=[5, 5], level=lv, model="floor1.ldr"))
    J(m.add_part("floor1.ldr", at=[0, 0, 0]))
    for lv in (0, 3, 6):                                   # a pillar beside it, and a plate over both
        J(m.place_on_grid("3003", "White", cell=[7, 0], to=[8, 1], level=lv))
    over = J(m.place_on_grid("3020", "White", cell=[5, 0], to=[8, 1], level=10))["id"]
    row = J(m.lift_off(["floor1.ldr"]))["sections"][0]
    assert row["comes_off_up"] is False and "comes_out_only" not in row
    assert row["in_the_way"] == [over] and base not in row["in_the_way"]
    assert any(t_.get("runs_into") == base or t_.get("held") for t_ in row["tried"])  # (the ways it was tried)


def test_a_tree_on_a_stud_a_tile_covers_moves_off_it_or_says_so(m):
    """tree(cell, level=1) on a stud a tile covered was planted 2 LDU into the tile (round 32's street block): with
    a level given the stud is looked at too - the tree goes to the nearest free stud, or near=0 says it is taken."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    J(m.place_on_grid("3958", "Green", cell=[2, 2], level=0))
    tile = J(m.place_on_grid("3068b", "Tan", cell=[4, 4], to=[5, 5], level=1))["id"]
    r = J(m.tree([4, 4], "round", level=1))
    assert r["collisions"] == [] and r["moved_from"] == [4, 4] and r["cell"] != [4, 4]
    assert r["why_moved"].startswith("no free stud at the cell asked for") and tile in r["why_moved"]
    J(m.undo())
    r = J(m.tree([4, 4], "round", level=1, near=0))
    assert r["error"].startswith("no free stud at cell [4, 4] at level 1") and r["taken_by"][0] == tile


def test_floors_lift_off_top_first(m):
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    for name, lv in (("floor1.ldr", 0), ("floor2.ldr", 10), ("roof.ldr", 20)):
        m.new_submodel(name)
        J(m.place_on_grid("3958", "72", cell=[2, 2], level=lv, model=name))
        J(m.wall("Tan", [[2, 2], [7, 7]], level=lv + 1, courses=3, model=name))
    for name in ("floor1.ldr", "floor2.ldr", "roof.ldr"):
        J(m.add_part(name, "16", at=[0, 0, 0]))
    r = J(m.lift_off(["roof.ldr", "floor2.ldr", "floor1.ldr"]))
    assert r["all_lift_off"] and [x["name"] for x in r["sections"]] == ["roof.ldr", "floor2.ldr", "floor1.ldr"]
    assert all(x["comes_off_up"] and x["pieces_by_itself"] == 1 for x in r["sections"])
    assert r["sections"][2]["with_off_first"] == [r["sections"][0]["section"], r["sections"][1]["section"]]
    assert r["sections"][0]["held_below_by"] == {"stud": 20}
    assert not any("held_below_not_by_studs" in x for x in r["sections"])
    # held by more than studs: the parts under it that do it, by id and part (a builder read {"stud": 114, "pin":
    # 2} and could not find the pins; round 33)
    s = m._sess()
    wall_ = next(x.id for x in s.model(None).refs if x.name.lower() == "floor1.ldr")
    got = s._held_not_by_studs({wall_: {"stud": 4, "pin": 2}, "p1": {"stud": 9}}, set(), (), None)
    assert got == {"held_below_not_by_studs": [dict(part=wall_, **{"is": "floor1.ldr"}, by={"pin": 2})]}
    # the ground floor's rooms drawn with the storeys above left out, by name or by id
    pic = J(m.render_model(hide=["floor2", "roof.ldr"], width=200, height=150))
    assert pic["picture"].endswith(".png") and "hide_not_placed" not in pic
    assert "attic" in J(m.render_model(hide=["attic"], width=200, height=150))["error"]
    # a submodel of the file not placed yet hides nothing - a builder's script drew every stage with the roof
    # hidden, and was refused until the roof stood (round 33); a name that is nothing of the file still is refused
    m.new_submodel("attic.ldr")
    J(m.place_on_grid("3958", "72", cell=[2, 2], level=30, model="attic.ldr"))
    pic = J(m.render_model(hide=["floor2", "attic"], width=200, height=150))
    assert pic["picture"].endswith(".png") and pic["hide_not_placed"]["names"] == ["attic"]
    pic = J(m.render_model(hide=["attic.ldr"], views=[[30, 45], [30, 225]], width=200, height=150))
    assert pic["picture"].endswith(".png") and pic["hide_not_placed"]["names"] == ["attic.ldr"]
    assert "cellar" in J(m.render_model(hide=["cellar"], width=200, height=150))["error"]


def test_a_building_in_a_street_its_floors_lifted_and_its_place_listed(m):
    """A harbour's warehouse, its floors and roof submodels of the building's model, the building placed once in
    the scene (round 33): lift_off of the floors by name in the scene was refused ("give the id of a placed
    part"), list_parts(part=<the lamp's id>) gave the first part in the lamp for the lamp's place (eight lamps
    went 168 LDU up), and list_parts() said nothing of the parts two submodels down."""
    m.new_submodel("building.ldr")
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0, model="building.ldr"))
    for name, lv in (("floor1.ldr", 1), ("floor2.ldr", 10), ("roof.ldr", 19)):
        m.new_submodel(name)
        J(m.place_on_grid("3958", "72", cell=[2, 2], level=lv, model=name))
        J(m.wall("Tan", [[2, 2], [7, 7]], level=lv + 1, courses=3, model=name))
        J(m.add_part(name, "16", at=[0, 0, 0], model="building.ldr"))
    J(m.place_on_grid("3811", "72", cell=[40, 0], level=0))
    b = J(m.add_part("building.ldr", "16", at=[0, 0, 0]))["id"]
    r = J(m.lift_off(["roof.ldr", "floor2.ldr", "floor1.ldr"]))
    assert r["lifted_in"]["model"] == "building.ldr" and r["lifted_in"]["placed_as"] == b
    assert r["all_lift_off"] and [x["name"] for x in r["sections"]] == ["roof.ldr", "floor2.ldr", "floor1.ldr"]
    assert "error" in J(m.lift_off(["attic.ldr"]))                      # (a name of nothing is still refused)
    rows = J(m.list_parts())
    assert rows["in_placed_submodels"]["parts"] > 30 and "single=True" in rows["in_placed_submodels"]["what"]
    got = J(m.list_parts(part=b))
    pl, = got["placed_submodel"]["rows"]
    row_b = next(x for x in rows["parts"] if x["id"] == b)
    assert pl["id"] == b and pl["part"] == "building.ldr" and pl["at"] == [0.0, 0.0, 0.0]
    assert pl["levels"] == row_b["levels"] and pl["low"] == row_b["low"]           # (as the plain row has it)
    assert got["parts"] and all(x["id"].startswith(b + ".") for x in got["parts"])
    f2 = next(x.id for x in m._sess().models["building.ldr"].refs if x.name == "floor2.ldr")
    pl2, = J(m.list_parts(part=f"{b}.{f2}"))["placed_submodel"]["rows"]
    assert pl2["part"] == "floor2.ldr" and pl2["levels"][0] == 10.0


def test_a_car_drives_out_from_under_a_roof_and_off_its_plate(m):
    """A fire engine drove out "19 studs with no collision" - its designer moved it a stud at a time and read
    each verdict - with its front wheels 5 studs past the baseplate once it was out of the bay (round 29)."""
    J(m.place_on_grid("3958", "72", cell=[0, 0], level=0))
    J(m.paving([[0, 0], [5, 5]], colors={"Light_Bluish_Grey": 1}, level=1))
    J(m.place_on_grid("3958", "15", cell=[0, 0], level=10))                         # a roof over all of it
    m.new_submodel("car.ldr")
    for z in (0, 2):
        pl = J(m.place_on_grid("4600", "0", cell=[0, z], level=0, model="car.ldr"))["id"]
        for _ in range(2):
            seat = J(m.seats("4624", "71", onto=[pl], model="car.ldr"))["seats"][0]["seat"]
            rim = J(m.attach("4624", "71", onto=[pl], seat=seat, model="car.ldr"))["id"]
            J(m.attach("3641", "0", onto=[rim], model="car.ldr"))
    J(m.place_on_grid("3020", "4", cell=[0, 0], level=1, turn=90, model="car.ldr"))
    car = J(m.add_part("car.ldr", "15", at=[30, -31, 0]))["id"]                     # its tyres on the tiles
    r = J(m.drive_out(car, toward="+z"))
    assert r["runs_into"] == [] and r["out_after_studs"] == 6.0 and r["wheels_stand_for_studs"] == 4.0
    front = [w for w in r["wheels"] if w["wheel"].startswith("front")]
    assert len(front) == 2 and {w["nothing_under_it_after_studs"] for w in front} == {4.0}
    assert all(w["on_what"].startswith("Tile 2 x 2") for w in r["wheels"])
    assert "2 studs before it is out" in r["says"]
    # left to choose, it goes along its length toward the nearer edge
    assert J(m.drive_out(car))["toward"] == "-z"
    # driven out for the picture, and back
    a = J(m.drive_out(car, toward="+z", studs=2, apply=True))
    assert a["moved_by_ldu"] == [0.0, 0.0, 40.0] and J(m.list_parts(part=car))["parts"][0]["low"][2] == 40.0
    J(m.undo())
    assert J(m.list_parts(part=car))["parts"][0]["low"][2] == 0.0
    # a brick in the way: where it stops, and what of the car meets it
    J(m.add_part("3005", "1", at=[50, -40, 110]))
    r = J(m.drive_out(car, toward="+z"))
    assert r["clear_for_studs"] == 1.0 and r["runs_into"][0]["what"] == "Brick 1 x 1"
    assert r["runs_into"][0]["with_its"].startswith(car + ".") and "then runs into" in r["says"]
    assert car in J(m.drive_out(f"{car}.p2"))["error"]                               # a part of it: give the car


def test_a_car_parked_in_a_block_brought_in_drives_out_in_the_scene(m, tmp_path):
    """A seaside town's merge asked drive_out() of the lifeguard station's fire engine by its id in the scene,
    "p5970.p5932", and was told to give "p5970" - the whole block; it measured the way to the beach by hand and
    missed most a drive_out of a vehicle in a block (round 34). A vehicle placed in a placed submodel drives out by
    its dotted id, the block staying where it is; apply=True moves it in the block's own model."""
    J(m.place_on_grid("3958", "72", cell=[0, 0], level=0))
    J(m.paving([[0, 0], [5, 5]], colors={"Light_Bluish_Grey": 1}, level=1))
    J(m.place_on_grid("3958", "15", cell=[0, 0], level=10))
    m.new_submodel("car.ldr")
    for z in (0, 2):
        pl = J(m.place_on_grid("4600", "0", cell=[0, z], level=0, model="car.ldr"))["id"]
        for _ in range(2):
            seat = J(m.seats("4624", "71", onto=[pl], model="car.ldr"))["seats"][0]["seat"]
            rim = J(m.attach("4624", "71", onto=[pl], seat=seat, model="car.ldr"))["id"]
            J(m.attach("3641", "0", onto=[rim], model="car.ldr"))
    J(m.place_on_grid("3020", "4", cell=[0, 0], level=1, turn=90, model="car.ldr"))
    car = J(m.add_part("car.ldr", "15", at=[30, -31, 0]))["id"]
    J(m.loose_on_purpose([car], why="parked"))
    J(m.save_model(str(tmp_path / "bay.mpd")))
    m.new_model("site")
    J(m.place_on_grid("3811", "Dark_Bluish_Grey", cell=[0, 0], level=0))
    b = J(m.bring_in(str(tmp_path / "bay.mpd"), cell=[0, 0], level=0))
    here = f"{b['id']}.p{int(car[1:]) + b['ids_anew']['add']}"
    r = J(m.drive_out(here, toward="+z"))
    assert "error" not in r and r["runs_into"] == [] and r["out_after_studs"] == 6.0
    rows = J(m.list_parts(inside=b["id"]))["parts"]
    tyre = next(x for x in rows if x["id"].startswith(here + "."))
    assert f"give {here!r}" in J(m.drive_out(tyre["id"]))["error"]                 # (a part of it: the car)
    a = J(m.drive_out(here, toward="+z", studs=2, apply=True))
    assert a["moved_by_ldu"] == [0.0, 0.0, 40.0]
    assert J(m.list_parts(part=b["id"]))["placed_submodel"]["rows"][0]["at"] == [0.0, 0.0, 0.0]   # (the block stays)
    moved = next(x for x in J(m.list_parts(inside=b["id"]))["parts"] if x["id"] == tyre["id"])
    assert moved["low"][2] == tyre["low"][2] + 40.0
    J(m.undo())
    assert next(x for x in J(m.list_parts(inside=b["id"]))["parts"] if x["id"] == tyre["id"])["low"][2] == tyre["low"][2]


def _street(m):
    """A shop whose door has a fence across in front of it, a shop with a post in front of its door and a door
    upstairs at the back onto nothing, a garage with a car in it and a railing's gap 3 studs wide in front."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    J(m.paving([[0, 0], [31, 5]], colors={"Light_Bluish_Grey": 1}, level=0))
    fr = J(m.place_on_grid("60596", "15", cell=[4, 6], level=0))["id"]
    J(m.attach("60623", "4", onto=[fr]))
    J(m.wall("Tan", [[2, 6], [11, 13]], level=0, courses=7))
    fences = [J(m.place_on_grid("3633", "0", cell=[i, 4], level=1))["id"] for i in (3, 7)]
    fr2 = J(m.place_on_grid("60596", "15", cell=[16, 6], level=0))["id"]
    J(m.wall("Sand_Blue", [[14, 6], [21, 13]], level=0, courses=7))
    post = [J(m.place_on_grid("3005", "0", cell=[17, 3], level=lv))["id"] for lv in range(1, 16, 3)]
    fr3 = J(m.place_on_grid("60596", "15", cell=[16, 13], level=21, turn=180))["id"]
    m.new_submodel("car.ldr")
    for z in (0, 2):
        pl = J(m.place_on_grid("4600", "0", cell=[0, z], level=0, model="car.ldr"))["id"]
        for _ in range(2):
            seat = J(m.seats("4624", "71", onto=[pl], model="car.ldr"))["seats"][0]["seat"]
            rim = J(m.attach("4624", "71", onto=[pl], seat=seat, model="car.ldr"))["id"]
            J(m.attach("3641", "0", onto=[rim], model="car.ldr"))
    J(m.place_on_grid("3020", "4", cell=[0, 0], level=1, turn=90, model="car.ldr"))
    J(m.wall("Dark_Bluish_Grey", [[23, 6], [30, 13]], level=0, courses=6,
             openings=[{"cells": [[24, 6], [29, 6]], "levels": [0, 15]}]))
    J(m.paving([[24, 6], [29, 12]], colors={"Light_Bluish_Grey": 1}, level=0))
    car = J(m.add_part("car.ldr", "15", at=[525, -23, 160]))["id"]
    J(m.loose_on_purpose([car], why="parked"))
    J(m.place_on_grid("41539", "71", cell=[23, 6], level=18))
    rail = [J(m.place_on_grid("3633", "0", cell=[i, 2], level=1))["id"] for i in (22, 29)]
    return dict(fr=fr, fences=fences, fr2=fr2, post=post, fr3=fr3, car=car, rail=rail)


def test_doorways_lists_each_door_with_what_stands_in_front_and_each_vehicle_with_its_way(m):
    """A seaside town's merge widened a railing's opening by hand - the rescue truck's 4.8-stud wheels against a
    4-stud gap, found by measuring with list_parts(box=) - and missed most a merge-level look at where each
    block meets the street (round 34). doorways() goes through every door frame: its opening, which side is the
    street, what stands in front and whether a figure steps out; and drives every vehicle out, saying how wide
    the way is where it stops against how wide it is."""
    st = _street(m)
    r = J(m.doorways())
    rows = {d["id"]: d for d in r["doorways"]}
    shop = rows[st["fr"]]
    assert shop["opening"]["wide_studs"] == 3.4 and shop["faces"] == "-z" and shop["shut"]
    w, = shop["ways"]
    assert not w["a_figure_steps_out"] and {f["part"] for f in w["in_front"]} == set(st["fences"])
    assert w["in_front"][0]["studs_out"] == 1.0 and w["narrowest"]["wide_studs"] < 3
    post = rows[st["fr2"]]["ways"][0]
    assert post["a_figure_steps_out"] and len(post["in_front"]) == 1          # the post is one thing in front
    assert post["in_front"][0]["part"] == st["post"][0] and "3 more over the same ground" in post["in_front"][0]["what"]
    up = rows[st["fr3"]]
    assert up["upstairs_bricks"] == 7.2 and any(w_.get("nothing_under_it_after_studs") == 0.0 for w_ in up["ways"])
    assert f"{st['fr']} (" in r["says"] and st["fr3"] in r["says"]           # blocked; onto nothing
    v, = r["vehicles"]
    assert v["vehicle"] == st["car"] and v["toward"] == "-z" and v["runs_into"]["runs_into"] in st["rail"]
    gap = v["way_there"]
    assert gap["in_line"]["wide_studs"] == 2.9 and gap["its_width_studs"] == 3.8 and not gap["wide_enough"]
    assert set(gap["in_line"]["between"]) == set(st["rail"]) and "nearest_wide_enough" in gap
    assert "it is 3.8 studs wide" in v["says"]
    # a block alone, and a door frame glazed as a window is not a way through
    g = J(m.attach("57895", "47", onto=[st["fr2"]]))
    assert "error" not in g, g
    r2 = J(m.doorways(vehicles=False))
    assert st["fr2"] in r2["glazed_as_windows"] and st["fr2"] not in {d["id"] for d in r2["doorways"]}
    assert "vehicles" not in r2 and "glazed as windows" in r2["says"]
    assert "error" in J(m.doorways(block="nothing_here"))


def test_a_vehicle_stopped_at_a_gap_is_said_as_wide_as_its_numbers(m):
    """The seaside town's truck (6157 holders, 51719 tyres) stands 96.0016 LDU across its tyres: doorways() said
    "it is 4.80008 studs wide" beside its_width_studs 4.8 (round 35). The words say each width as its number."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    J(m.paving([[0, 0], [31, 31]], colors="Dark_Bluish_Grey", style="fewest"))
    q = J(m.chassis([[10, 10], [13, 19]], level=2, kit="modern", color="Blue"))
    assert q["stands_on_level"] == 1 and q["collisions"] == []
    ids = [i for v in q["ids_by_role"].values() for i in v]
    J(m.place_on_grid("3633", "0", cell=[6, 7], level=2))
    J(m.place_on_grid("3633", "0", cell=[14, 7], level=2))
    d = J(m.drive_out(ids, toward="-z"))
    gap = d["way_there"]
    assert gap["its_width_studs"] == 4.8 and not gap["wide_enough"], gap
    assert "it is 4.8 studs wide" in d["says"] and not re.findall(r"\d\.\d{3,}", d["says"]), d["says"]


def test_a_vehicle_behind_another_gets_out_once_that_one_has_gone(m):
    """Round 34's seaside town parked a four-wheeled trailer 1.4 studs behind its truck with no hitch, and
    doorways() said only that it ran into the truck - not the railing's gap, narrower than it, the truck drives
    past (round 35). A vehicle whose way is barred by another is driven again as if that one had gone first:
    clear, it gets out after it; else what it runs into then is what bars its way."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    J(m.paving([[0, 0], [31, 21]], colors="Dark_Bluish_Grey", style="fewest"))
    J(m.new_submodel("van.ldr"))
    r = J(m.chassis([[0, 0], [3, 7]], kit="classic", model="van.ldr"))
    y = -8 - r["tyres_bottom_y"]                                      # (the road's top: level 1, tiles on the base)
    front = J(m.add_part("van.ldr", at=[240, y, 100]))["id"]
    back = J(m.add_part("van.ldr", at=[280, y, 280]))["id"]        # a stud behind, 2 to one side; a wall at its back
    J(m.loose_on_purpose([front, back], why="parked one behind the other"))
    for lv in (1, 4):
        for i in (10, 16):
            J(m.place_on_grid("3009", "4", cell=[i, 22], level=lv))
    d = J(m.doorways())
    rows = {v["vehicle"]: v for v in d["vehicles"]}
    assert "runs_into" not in rows[front] and "gets_out_after" not in rows[front], rows[front]
    v = rows[back]
    assert v["gets_out_after"] == [front] and v["toward"] == "-z" and "way_there" not in v, v
    assert v["runs_into"]["runs_into"].startswith(front + ".") and v["once_gone"]["clear_for_studs"] > 20
    assert f"of the vehicle {front}; once {front} has gone, it drives" in v["says"], v["says"]
    assert f"2 vehicles, 1 getting out once another has gone: {back} after {front}." in d["says"], d["says"]
    assert "not getting out" not in d["says"]
    # a post the first one passes by stands in the way of the one behind it
    post = [J(m.place_on_grid("3005", "1", cell=[17, 2], level=lv))["id"] for lv in (2, 5)]
    d = J(m.doorways())
    v = {v_["vehicle"]: v_ for v_ in d["vehicles"]}[back]
    assert v["behind"] == [front] and v["runs_into"]["runs_into"] in post and "gets_out_after" not in v, v
    assert f"once {front} has gone, it drives" in v["says"] and f"runs into {v['runs_into']['runs_into']}" in v["says"]
    assert f"2 vehicles, 1 not getting out: {back}: " in d["says"] and "once another" not in d["says"], d["says"]


def test_a_front_door_under_a_canopy_faces_the_street(m):
    """The campus's labs and dormitory had front doors under a canopy between porch walls, a building across the
    quad: doorways() said them "between rooms (inside on both sides)" and left them out of the street doors (round
    35). Where both sides look inside, the side where the sky opens a few studs out before a wall comes is outside,
    and `under_cover` says how far out the cover goes."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    fr = J(m.place_on_grid("60596", "15", cell=[12, 12], level=0))["id"]
    J(m.wall("Tan", [[10, 12], [21, 23]], level=0, courses=7))           # the house, its front along k = 12
    J(m.slab([[10, 12], [21, 23]], level=21))                             # its ceiling
    for i in (10, 17):
        J(m.wall("Tan", [[i, 8], [i, 11]], level=0, courses=7))           # the porch's sides
    J(m.slab([[10, 8], [17, 11]], level=21))                              # its roof, 4 studs out
    J(m.wall("Tan", [[6, 0], [25, 0]], level=0, courses=7))               # across the street
    r = J(m.doorways(vehicles=False))
    d, = [d for d in r["doorways"] if d["id"] == fr]
    assert d["faces"] == "-z" and "for its first 4 studs" in d["under_cover"] and len(d["ways"]) == 1, d
    assert "1 onto the street or a yard, 0 upstairs, 0 between rooms" in r["says"], r["says"]


def test_doorways_says_how_far_it_drove_a_vehicle_clear(m):
    """The campus's merge read doorways()' "1 vehicle, each driving out clear" against drive_out(bus, "+x"), which
    met a figure's arm 102.5 studs out, and took doorways() to leave figures out (round 35): it drives each one its
    length and 30 studs more, and says so."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    J(m.paving([[0, 0], [31, 21]], colors="Dark_Bluish_Grey", style="fewest"))
    J(m.new_submodel("van.ldr"))
    r = J(m.chassis([[0, 0], [3, 7]], kit="classic", model="van.ldr"))
    van = J(m.add_part("van.ldr", at=[240, -8 - r["tyres_bottom_y"], 100]))["id"]
    J(m.loose_on_purpose([van], why="parked"))
    d = J(m.doorways())
    assert "1 vehicle, driving out clear for its length and 30 studs more" in d["says"], d["says"]


def test_drive_out_along_a_path_turns_at_each_corner(m):
    """The fire station's designer missed a check that moves a vehicle along a path (round 34): path= drives it
    leg by leg, turned in place at each corner, and says on which leg or turn it met something; apply=True
    leaves it there, turned. At a corner the end that led goes on leading - a bus turned the least way drove its
    second leg backwards, and nothing said which way it faced at the end (a bus depot, round 35)."""
    st = _street(m)
    car = st["car"]
    r = J(m.drive_out(car, path=[["-z", 4], ["+x", 3]]))
    assert r["toward"] == ["-z", "+x"] and r["turns"] == [{"before_leg": 2, "degrees": -90, "clear": True}]
    assert r["path"][0] == {"toward": "-z", "studs": 4.0, "drove": 4.0} and r["path"][1]["drove"] == 0.5
    assert r["runs_into"][0]["on_leg"] == 2 and "then turned -90 degrees, +x 0.5 of 3" in r["says"]
    ok = J(m.drive_out(car, path=[["-z", 4], ["-x", 1]]))
    assert ok["runs_into"] == [] and ok["clear_for_studs"] == 5.0 and ok["turns"][0]["degrees"] == 90
    assert ok["ends_facing"] == "-x" and ok["says"].endswith("leading on - it ends facing -x.")
    # straight out of the garage at once it turns into its walls
    side = J(m.drive_out(car, path=[["+x", 1]]))
    assert side["turns"][0]["before_leg"] == 1 and side["runs_into"][0]["on_leg"] == 1
    assert "error" in J(m.drive_out(car, path=[["-z", 4]], toward="-z"))
    assert "error" in J(m.drive_out(car, path=[["-z", 0]]))
    a = J(m.drive_out(car, path=[["-z", 4], ["-x", 1]], apply=True))
    assert a["turned_degrees"] == 90 and a["moved_by_ldu"] == [-20.0, 0.0, -80.0]
    row = J(m.list_parts(part=car))["placed_submodel"]["rows"][0]
    assert row["turn"] == 90.0 and J(m.check())["collisions"] == []
    J(m.undo())
    assert J(m.list_parts(part=car))["placed_submodel"]["rows"][0]["at"] == [525.0, -23.0, 160.0]


def test_blocks_asked_for_by_their_ids_are_listed_by_their_places(m):
    """A seaside town's merge asked list_parts(part=<its six blocks' ids>) for where the blocks stood and was sent
    their 17,500 parts, 668 KB (round 34). Placed submodels asked for by their ids, and many parts in them: their
    places, and how many parts are inside - list_parts(inside=) lists those."""
    m.new_submodel("blk.ldr")
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0, model="blk.ldr"))
    J(m.paving([[0, 0], [20, 19]], colors=["White", "Black"], style="checker", level=0, model="blk.ldr"))
    b = J(m.add_part("blk.ldr", "16", at=[0, 0, 0]))["id"]
    r = J(m.list_parts(part=b))
    assert "parts" not in r and r["parts_inside"]["n"] > 400 and "inside=" in r["parts_inside"]["how"]
    assert [x["id"] for x in r["placed_submodel"]["rows"]] == [b]
    assert len(J(m.list_parts(inside=b))["parts"]) == r["parts_inside"]["n"]
    assert len(J(m.list_parts(part=b, limit=5))["parts"]) == 5                       # (a page of them, asked)


def test_a_group_drops_until_it_lands_and_seats_on_the_studs(m):
    J(m.place_on_grid("3031", "2", cell=[0, 0], level=0))                                # a 4 x 4 plate, p1
    a = J(m.place_on_grid("3001", "4", cell=[0, 0], level=12))["id"]                     # floating, stacked
    b = J(m.place_on_grid("3001", "1", cell=[0, 0], level=15))["id"]
    r = J(m.move_part(a, by=[0, 200, 0], until_contact=True, with_ids=[b]))
    assert r["moved"] == [a, b] and r["went"] == 88.0 and r["at"] == [40.0, -32.0, 20.0]
    assert "p1" in r["verdict"]["joined"] and not r["verdict"]["collisions"]
    assert J(m.check())["pieces"] == 1
    assert J(m.move_part(a, by=[40, 0, 0], with_ids=[b, "p99"])).get("error")


def _canopy(m):
    """A plate, a ring of low walls, a canopy on four columns over it - and last, a tile inside: from no side the
    booklet tries can it be seen (the walls for the low cameras, the canopy for the high ones), yet it goes in."""
    J(m.place_on_grid("41539", "Dark_Bluish_Grey", cell=[0, 0], level=0, step=1))          # 8 x 8 plate, p1
    J(m.wall("Tan", cells=[[1, 1], [6, 6]], level=1, courses=2, step=2))
    for lv in (1, 16):
        for c in ([0, 0], [7, 0], [0, 7], [7, 7]):
            J(m.place_on_grid("2453b", "White", cell=c, level=lv, step=3))                   # 1 x 1 x 5 columns
    J(m.place_on_grid("41539", "Red", cell=[0, 0], level=31, step=4))
    return J(m.place_on_grid("3070b", "Yellow", cell=[3, 3], level=1, step=5))["id"]


def test_the_booklet_is_checked_without_drawing_it(m, tmp_path):
    tile = _canopy(m)
    out = tmp_path / "book"
    c = J(m.make_instructions(out_dir=str(out), dry_run=True))
    assert c["checked_only"] and c["steps"] == 5 and not out.exists()                     # nothing drawn or written
    assert c["new_parts_hidden"]["pages"] == {"5": [tile]} and c["new_parts_hidden"]["steps"] == {"5": "scene:5"}
    b = J(m.make_instructions(out_dir=str(out)))
    assert b["new_parts_hidden"]["pages"] == c["new_parts_hidden"]["pages"]                # what the booklet says
    assert b.get("camera_moved_to_show_the_new_parts") == c.get("camera_moved_to_show_the_new_parts")
    # the page is drawn as an x-ray: the yellow tile shows through the walls and the canopy (round 32's museum:
    # three pages nobody could build from)
    assert b["new_parts_hidden"]["drawn_see_through"] == [5]
    # the dry run says it too: a city centre's merger gave cameras for such pages, and only the booklet itself said
    # they would be drawn see-through anyway (round 33)
    assert c["new_parts_hidden"]["would_be_drawn_see_through"] == b["new_parts_hidden"]["drawn_see_through"]
    assert "would_be_drawn_see_through" in c["new_parts_hidden"]["what"]
    import numpy as np
    from PIL import Image
    px = np.asarray(Image.open(out / "005.png").convert("RGB")).astype(int)
    yellow = (px[..., 0] > 200) & (px[..., 1] > 160) & (px[..., 2] < 90)
    assert yellow.sum() > 200


def test_a_block_set_down_whole_is_seen_on_its_page_when_any_of_it_shows(m):
    """A seaside town's merge read its pages that set three of the six buildings down under new_parts_hidden, for
    some of their 2,600 to 3,400 parts (round 34). A submodel placed whole goes in as one - its insides are on its
    own pages: its page is said only when none of it shows."""
    _canopy(m)
    J(m.remove_part(J(m.list_parts(part="3070b"))["parts"][0]["id"]))                    # (the tile alone: none)
    m.new_submodel("kiosk.ldr")
    J(m.place_on_grid("3070b", "Yellow", cell=[0, 0], level=0, model="kiosk.ldr"))       # inside the walls
    J(m.place_on_grid("3070b", "Yellow", cell=[4, 0], level=0, model="kiosk.ldr"))       # outside them, in sight
    k = J(m.add_part("kiosk.ldr", "16", at=[60, -8, 60], step=5))["id"]
    assert "new_parts_hidden" not in J(m.make_instructions(dry_run=True))
    m.new_submodel("hut.ldr")
    J(m.place_on_grid("3070b", "Yellow", cell=[0, 0], level=0, model="hut.ldr"))         # inside: none of it shows
    h = J(m.add_part("hut.ldr", "16", at=[60, -8, 80], step=6))["id"]
    nh = J(m.make_instructions(dry_run=True))["new_parts_hidden"]                     # (after the huts' own pages)
    assert list(nh["pages"].values()) == [[h]] and list(nh["steps"].values()) == ["scene:6"] and k != h


def test_a_camera_given_by_a_model_name_in_any_case_is_used_and_a_key_naming_no_page_is_said(m):
    """views={"stallE.ldr:28": ...} was passed over without a word: only "stalle.ldr:28" took (round 32's rail
    depot). Any case takes now, and a key that names no page is said."""
    _canopy(m)
    c = J(m.make_instructions(dry_run=True, views={"SCENE.ldr:3": [10, 0], "scene:9": [30, 0], "12": [30, 0]}))
    assert c["views_not_matched"]["keys"] == ["scene:9", "12"]
    plain = J(m.make_instructions(dry_run=True))
    given = J(m.make_instructions(dry_run=True, views={"Scene:3": [-80, 0]}))
    assert "views_not_matched" not in given and given != plain                           # the camera was taken


def test_plan_steps_brings_a_hidden_part_forward(m):
    tile = _canopy(m)
    s = m._sess()
    r = J(m.plan_steps(keep_steps=True, bring_forward_hidden=False))
    assert "brought_forward" not in r and r["changed"] == 0                               # it can be built as it is
    r = J(m.plan_steps(keep_steps=True))
    assert r["brought_forward"] == [dict(part=tile, what="3070b", step=2, was=5)] and "still_hidden" not in r
    assert "brought forward" in r["note"] and r["n_steps"] == 5
    assert {x.id: x.step for x in s.model(None).refs}[tile] == 2                          # right after the plate
    assert "new_parts_hidden" not in J(m.make_instructions(dry_run=True))
    assert J(m.assembly_check()).get("ok", True)
    m.undo()                                                                              # one undo takes it back
    assert {x.id: x.step for x in s.model(None).refs}[tile] == 5


def test_a_hidden_part_of_a_submodel_is_named_by_its_id_here_too(m):
    """A city centre's merger asked list_parts() for the bare ids plan_steps() gave for hidden parts of its
    buildings' storeys - in the main model they are p6344.p3645.p4057 - and got nothing (round 33). A row of a
    submodel's has `here`, its id in the model planned."""
    m.new_submodel("canopy.ldr")
    J(m.place_on_grid("41539", "Dark_Bluish_Grey", cell=[0, 0], level=0, step=1, model="canopy.ldr"))
    J(m.wall("Tan", cells=[[1, 1], [6, 6]], level=1, courses=2, step=2, model="canopy.ldr"))
    for lv in (1, 16):
        for c in ([0, 0], [7, 0], [0, 7], [7, 7]):
            J(m.place_on_grid("2453b", "White", cell=c, level=lv, step=3, model="canopy.ldr"))
    J(m.place_on_grid("41539", "Red", cell=[0, 0], level=31, step=4, model="canopy.ldr"))
    tile = J(m.place_on_grid("3070b", "Yellow", cell=[3, 3], level=1, step=5, model="canopy.ldr"))["id"]
    c = J(m.add_part("canopy.ldr", "16", at=[0, 0, 0]))["id"]
    r = J(m.plan_steps())
    row = next(x for x in r.get("brought_forward", []) + r.get("still_hidden", []) if x["part"] == tile)
    assert row["model"] == "canopy.ldr" and row["here"] == f"{c}.{tile}"
    assert J(m.list_parts(part=row["here"]))["n"] == 1


def test_place_many_can_look_first_or_leave_out_what_collides(m):
    J(m.place_on_grid("3958", "Dark_Bluish_Grey", cell=[0, 0], level=0))                 # a 6 x 6 plate, p1
    s = m._sess()
    n = len(s.model(None).refs)
    items = [["3001", "Red", [0, 0], 1], ["3001", "Blue", [1, 0], 1], ["3005", "White", [5, 5], 1],
             {"part": "4079", "color": "Reddish_Brown", "cell": [3, 3], "level": 1, "face": "-x"}]
    d = J(m.place_many(items, dry_run=True))
    assert d["dry_run"] and d["placed"] == 4 and len(s.model(None).refs) == n           # nothing placed
    assert {(c["a"], c["b"]) for c in d["collisions"]} == {(d["ids"][0], d["ids"][1])}   # the two bricks overlap
    assert d["reach"] == [dict(item=3, id=d["ids"][3], ldu={"-x": 5.0})]                 # the chair's back
    # the cells each would take (a merge's kerb tiles turned 90 reached two rows further than meant: round 34)
    assert d["occupies_by_item"][:3] == [dict(item=0, cells=[[0, 0], [3, 1]]), dict(item=1, cells=[[1, 0], [4, 1]]),
                                         dict(item=2, cells=[[5, 5], [5, 5]])]
    s.redo()
    assert len(s.model(None).refs) == n                                                   # (redo does not put them in)
    r = J(m.place_many(items, leave_out_colliding=True))
    assert r["placed"] == 3 and r["collisions"] == [] and r["pieces"] == 1
    assert r["left_out"] == [dict(item=1, part="3001", collides_with=r["ids"][0], depth=8.0)]
    assert r["left_out_items"] == [1]                                  # (every one, by its index - not 40 of them)
    assert len(s.model(None).refs) == n + 3
    m.undo()
    assert len(s.model(None).refs) == n


def test_where_a_chair_or_a_figure_fits(m):
    J(m.place_on_grid("3958", "Dark_Bluish_Grey", cell=[0, 0], level=0))                 # a 6 x 6 plate
    J(m.wall("Red", cells=[[0, 0], [5, 0]], level=1, courses=6))                           # a wall along k = 0
    s = m._sess()
    n = len(s.model(None).refs)
    c = J(m.place_on_grid("4079", "Reddish_Brown", cell=[1, 1], level=1, face="-x", dry_run=True))
    assert c["reaches_past_its_base"] == {"-x": 5.0} and c["covers"] == [[0, 1], [2, 2]]
    r = J(m.where_it_fits("4079", cells=[[0, 0], [5, 5]], color="Reddish_Brown", limit=3))
    assert r["level"] == 1 and len(r["fits"]) == 3 and len(s.model(None).refs) == n
    for f_ in r["fits"]:                                                                  # each one really fits
        p = J(m.place_on_grid("4079", "Reddish_Brown", cell=f_["cell"], level=1, turn=f_["turn"], dry_run=True))
        assert p["would"]["join"] and not p["would"].get("collide_with")
    g = J(m.where_it_fits("minifig", cells=[[0, 0], [5, 5]], limit=2))
    assert len(g["fits"]) == 2 and len(s.model(None).refs) == n
    f0 = g["fits"][0]
    d = J(m.minifig(cell=f0["cell"], level=1, face=f0["face"], dry_run=True))
    assert d["dry_run"] and d["verdict"]["ok"] and len(s.model(None).refs) == n
    against_the_wall = J(m.minifig(cell=[2, 1], level=1, face=0, dry_run=True, near=0))
    assert not against_the_wall["verdict"]["ok"] and len(s.model(None).refs) == n
    # (by default it stands where it is clear, a stud from the wall, and says so - round 34)
    off_the_wall = J(m.minifig(cell=[2, 1], level=1, face=0, dry_run=True))
    assert off_the_wall["verdict"]["ok"] and off_the_wall["moved_from"] == [2, 1] and \
        off_the_wall["feet_on"] == [[2, 2], [3, 2]] and len(s.model(None).refs) == n
    assert J(m.where_it_fits("4079", cells=[[0, 0], [5, 0]], level=1))["fits"] == []      # all wall there


def test_log_walls_and_long_planks(m):
    J(m.place_on_grid("3811", "Green", cell=[0, 0], level=0))
    r = J(m.wall("Reddish_Brown", cells=[[2, 2], [11, 9]], level=0, courses=6, bricks="logs",
                 openings=[{"cells": [[5, 2], [6, 2]], "levels": [0, 15]}]))
    assert r["by_part"]["30137"] + r["by_part"]["30136"] > 0.8 * r["bricks"] and r["pieces"] == 1
    t = J(m.wall("Light_Bluish_Grey", cells=[[14, 2], [20, 8]], level=0, courses=3, thick=2, bricks="masonry"))
    assert "error" not in t and "laid_plain" in t and set(t["by_part"]) <= {"3001", "3002", "3003", "3004", "3005",
                                                                              "3006", "3007", "3008", "3009", "3010"}
    a = J(m.paving([[0, 12], [15, 17]], ["Reddish_Brown"], "planks", dry_run=True))
    b = J(m.paving([[0, 12], [15, 17]], ["Reddish_Brown"], "planks", sizes=[[1, 8], [1, 6], [1, 4], [1, 2]],
                   dry_run=True))
    assert b["parts"] < a["parts"] and b["by_part"].get("4162 Reddish_Brown", 0) >= 6     # 1 x 8 tiles, fewer


def test_a_wedge_plate_short_of_whole_studs_lands_on_the_grid_at_every_turn(m):
    """54383's point stops 1 LDU short of three whole studs: placed by its box, at half its turns its studs stood
    1 LDU off the grid - "stud~1.0" and a 0.9 LDU collision with the plate under it."""
    for c in ([0, 0], [6, 0], [0, 6], [6, 6]):
        J(m.place_on_grid("3958", "Black", cell=c, level=0))
    for t in (0, 90, 180, 270):
        w = J(m.place_on_grid("54383", "White", cell=[1, 1], level=1, turn=t, dry_run=True))["would"]
        assert not w["collide_with"] and all("~" not in k for v in w["join"].values() for k in v), (t, w)
        assert sum(n for v in w["join"].values() for n in v.values()) >= 8


def test_flowers_with_tabs_fill_a_bed_turned_as_the_sets_turn_them(m):
    """A 1 x 1 round plate with tabs (33291) goes beside another only turned near 45 degrees: three random turns
    a cell, and ten of 36 found room."""
    J(m.place_on_grid("3958", "Green", cell=[0, 0], level=0))
    r = J(m.scatter(["33291:Magenta"], [[0, 0], [5, 5]], count=36, seed=2))
    assert r["placed"] == 36 and not r.get("collisions")


def test_scatter_leaves_out_what_no_stud_holds(m):
    """Flower stems with no hole (3741), flower heads whose one hole takes a bar (3742) and a 2 x 2 flower whose
    data has no hole at all (98262) were scattered on studs and lay loose; the reply's `placed` said nothing, and
    three designers found them in check. They are left out before anything is laid, and said; what is laid and
    then joined to nothing is taken off again, in the same change."""
    J(m.place_on_grid("3958", "Green", cell=[0, 0], level=0))
    s = m._sess()
    n0 = len(s.model(None).refs)
    r = J(m.scatter(["3742:Red", "33291:Yellow", "98262:White", "3741:Green"], [[0, 0], [5, 5]], count=8, seed=1))
    assert [x["part"] for x in r["left_out"]] == ["3742", "98262", "3741"]
    assert "bar hole" in r["left_out"][0]["why"] and "no hole" in r["left_out"][1]["why"]
    assert r["placed"] == 8 and set(r["by_part"]) == {"33291 Yellow"} and "joined_to_nothing" not in r
    assert list(r)[0] == "left_out"                           # first in the reply, where a printed reply shows it
    only = J(m.scatter(["3741:Green"], [[0, 0], [5, 5]], count=4))
    assert only["error"] and only["left_out"][0]["part"] == "3741"
    assert len(s.model(None).refs) == n0 + 8
    # laid, then joined to nothing (a plate put off the studs): taken off again within the one change
    from brickcad import scene
    import numpy as np
    m_ = np.eye(4)
    m_[:3, 3] = [15.0, -16.0, 15.0]                           # half a stud off the grid: no stud holds it
    with s.one_step():
        ids = scene._lay(s, [("3024", 4, m_)], None, 0)
        out = scene._report(s, dict(placed=1), ids, None, drop_loose=True)
    assert out["taken_off"]["n"] == 1 and out["placed"] == 0 and ids[0] not in {x.id for x in s.model(None).refs}
    m.undo()                                                  # one undo: the lay and the taking off with it
    assert len(s.model(None).refs) == n0 + 8


def test_unpave_frees_the_studs_of_an_area_and_tiles_its_edges_again(m):
    """Paving covers every stud: four designers took tiles off by hand (list_parts boxes, remove, pave again) for
    each figure, bin, post and tree put after it - one of them six times over."""
    J(m.place_on_grid("3958", "Green", cell=[0, 0], level=0))
    J(m.place_on_grid("3958", "Green", cell=[6, 0], level=0))
    J(m.paving([[0, 0], [11, 5]], colors="Light_Bluish_Grey", style="slabs", sizes=[[2, 4]], seed=1))
    s = m._sess()
    n0 = len(s.model(None).refs)
    assert J(m.scatter(["3062b:Black"], [[3, 1], [4, 2]], count=4)).get("error")       # paved: no free stud
    dry = J(m.unpave([[3, 1], [4, 2]], dry_run=True))
    assert dry["taken_off"] == 2 and dry["cells_cleared"] == 4 and len(s.model(None).refs) == n0
    r = J(m.unpave([[3, 1], [4, 2]]))
    assert r["level"] == 1 and r["taken_off"] == 2 and r["free_studs_now"] == 4 and r["collisions"] == []
    # the two 2 x 4 tiles reached out of the area: their 12 cells outside it are tiled again, in their colour
    assert sum(r["tiled_again"]["by_part"].values()) == r["tiled_again"]["n"] == len(r["ids"])
    assert all(k.endswith("Light_Bluish_Grey") for k in r["tiled_again"]["by_part"])
    sc = J(m.scatter(["3062b:Black"], [[0, 0], [11, 5]], count=10))
    assert sc["placed"] == 4 and all(s.find(i).m[0, 3] // 20 in (3, 4) for i in sc["ids"])   # only the area is free
    m.undo()
    m.undo()                                                  # one undo takes the unpaving back
    assert len(s.model(None).refs) == n0
    assert J(m.unpave([[30, 30], [31, 31]])).get("error")


def test_an_area_of_single_cells_is_read_as_cells(m):
    """The town square's #1 (round 32): unpave([[i, k], [i+1, k], [i, k+1], [i+1, k+1]]) - four cells - was read
    as two rectangles' corners and cleared part of the square, unsaid; its planters then met the tiles left. A
    list of single cells is those cells, as the rectangle over them is."""
    from brickcad.scene import _area
    four = [[3, 1], [4, 1], [3, 2], [4, 2]]
    assert _area(four) == _area([[3, 1], [4, 2]]) == {(3, 1), (4, 1), (3, 2), (4, 2)}
    assert _area([3, 1]) == {(3, 1)} and _area([[[0, 0], [1, 0]], [5, 5]]) == {(0, 0), (1, 0), (5, 5)}
    J(m.place_on_grid("3958", "Green", cell=[0, 0], level=0))
    J(m.paving([[0, 0], [5, 5]], colors="Light_Bluish_Grey", style="slabs", sizes=[[1, 1]], seed=1))
    r = J(m.unpave(four))
    assert r["cells_cleared"] == 4 and r["free_studs_now"] == 4 and r["collisions"] == []


def test_scattered_leaves_stay_over_the_model(m):
    """Leaves past the baseplate's edge made a farm wider than asked: nine flowers taken off again by hand."""
    J(m.place_on_grid("3958", "Green", cell=[0, 0], level=0))
    r = J(m.scatter(["32607:Bright_Green", "33291:Red", "24866:Yellow"], [[0, 0], [5, 5]], level=1, share=0.6, seed=3))
    assert r["placed"] > 10 and "kept_off_the_edge" in r
    rows = J(m.list_parts())["parts"]
    assert min(x["low"][0] for x in rows) >= -0.05 and max(x["high"][0] for x in rows) <= 120.05
    assert min(x["low"][2] for x in rows) >= -0.05 and max(x["high"][2] for x in rows) <= 120.05


def test_planks_take_their_lengths_in_the_colour_of_each_plank(m):
    """The colour was picked after the length: 1 x 8 in Medium_Nougat is not made, and the floor came out of
    176 1 x 1 tiles among 315. A length no colour asked comes in is said (`not_made`)."""
    J(m.place_on_grid("3811", "Green", cell=[0, 0], level=0))
    r = J(m.paving([[0, 0], [31, 30]], colors={"Medium_Nougat": 4, "Dark_Orange": 1}, style="planks", along="x",
                   level=0, sizes=[[1, 4], [1, 6], [1, 8]], seed=3, dry_run=True))
    ones = sum(n for k, n in r["by_part"].items() if k.split()[0] in ("3070b", "3070"))
    assert ones < 0.1 * r["parts"] and "1 x 8 in Medium_Nougat" in r["not_made"]["sizes"]


def test_place_many_says_which_item_each_id_is(m, capsys):
    """`ids` skips what was not placed: a designer took the n-th id for the n-th item and went one off. And what
    was not placed is said first, and on stderr at once: an inn's builder asked for a 2 x 4 tile over 2 x 2 cells
    among a bedroom's parts, and the bed went without its blanket - the error in `errors`, unread (round 34)."""
    J(m.place_on_grid("3958", "Green", cell=[0, 0], level=0))
    capsys.readouterr()
    r = J(m.place_many([dict(part="3005", color="Red", cell=[0, 0], level=1),
                        dict(part="nosuchpart", color="Red", cell=[1, 0], level=1),
                        dict(part="3005", color="Blue", cell=[2, 0], level=1)]))
    by = r["ids_by_item"]
    assert len(by) == 3 and by[1] is None and by[0] and by[2] and by[0] != by[2]
    assert list(r)[:2] == ["not_placed", "errors"] and r["not_placed"] == 1 and r["errors"][0]["item"] == 1
    assert "warning (brickcad): place_many: 1 item not placed - the others were: item 1:" in capsys.readouterr().err
    t = J(m.place_many([dict(part="87079", color="Tan", cell=[4, 4], to=[5, 5], level=1)], dry_run=True))
    assert t["not_placed"] == 1 and "(brickcad)" not in capsys.readouterr().err      # (a dry run: the reply says it)


def test_leaf_plates_side_by_side_hear_which_turn_clears_them(m):
    """An inn's builder set leaf plates (32607, their leaves 17.6 LDU past the stud) on neighbouring studs: 0.9 LDU
    into each other, and a fix-and-check cycle to find a way round (round 34). place_many says, of the items that
    reach past their cells and run into something, the turns at which each goes in clear where it stands."""
    J(m.place_on_grid("3958", "Green", cell=[0, 0], level=0))
    r = J(m.place_many([{"part": "32607", "color": "Green", "cell": [2, 2], "level": 1},
                        {"part": "32607", "color": "Green", "cell": [3, 2], "level": 1},
                        {"part": "3005", "color": "Red", "cell": [6, 6], "level": 1}]))
    assert r["collisions"] and r["reach"][0]["ldu"] == {"+x": 17.6, "-z": 15.8}
    rows = {x["item"]: x["clear"] for x in r["other_turns_here"]["items"]}
    assert rows == {0: [90, 180], 1: []}
    J(m.undo())
    ok = J(m.place_many([{"part": "32607", "color": "Green", "cell": [2, 2], "level": 1, "turn": 90},
                         {"part": "32607", "color": "Green", "cell": [3, 2], "level": 1}]))
    assert not ok.get("collisions") and "other_turns_here" not in ok


def test_where_it_fits_says_why_nothing_fits(m):
    """An empty list with no reason - a cow turned round on a farm, a leaf part in a garden."""
    J(m.place_on_grid("3958", "Green", cell=[0, 0], level=0))
    J(m.place_on_grid("3005", "Red", cell=[2, 2], level=1))
    r = J(m.where_it_fits("2417", [[0, 0], [5, 5]], level=1))
    assert r["fits"] == [] and r["why_not"] == {"its_base_not_all_on_free_studs": r["cells_and_turns_tried"]}
    assert "5 x 6" in r["none"] and r["why"] == r["none"]


def test_where_nothing_fits_at_the_level_taken_the_other_levels_are_named(m):
    """A terrace's designer asked where a handle plate fits on a chimney's top, no level given: the level with
    most free studs there was another, nothing fitted, and the empty list named no other level (round 35)."""
    J(m.place_on_grid("3958", "Green", cell=[0, 0], level=0))
    J(m.place_on_grid("3021", "White", cell=[0, 0], to=[2, 1], level=2))       # a shelf low over three rows
    r = J(m.where_it_fits("3003", [[0, 0], [3, 1]]))
    assert r["level"] == 1 and r["fits"] == [] and r["free_studs"] == 8
    assert r["other_levels_with_free_studs"] == [{"level": 3, "free_studs": 6}]
    assert "where_it_fits(..., level=3) looks there" in r["why"]
    assert J(m.where_it_fits("3003", [[0, 0], [3, 1]], level=3))["fits"]
    # a level given is the level asked for: nothing else named
    assert "other_levels_with_free_studs" not in J(m.where_it_fits("3003", [[0, 0], [3, 1]], level=1))


def test_a_part_fits_on_the_studs_a_submodel_stands_on(m):
    """A park or a storey standing on the street's baseplate, with no floor of its own: each place was tried in
    the submodel alone and "joined nothing" - nothing fitted anywhere on the baseplate's studs (round 35). And
    the studs under a roof's own parts - the floor below a chimney - are not the level meant."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    J(m.new_submodel("park.ldr"))
    J(m.place_on_grid("3005", "Brown", cell=[0, 0], level=0, model="park.ldr"))
    J(m.add_part("park.ldr", at=[0, 0, 0]))
    r = J(m.where_it_fits("3003", [[2, 2], [5, 5]], model="park.ldr"))
    assert r["level"] == 0 and len(r["fits"]) == 8 and "held_in_the_scene" in r["fits"][0]
    f = r["fits"][0]
    p = J(m.place_on_grid("3003", "Red", cell=f["cell"], level=0, turn=f["turn"], model="park.ldr"))
    assert p["verdict"]["in_the_scene"]["joined_outside"]
    # a canopy of the roof's own on two posts: the ground under it is not where its top's parts go
    J(m.new_submodel("roof.ldr"))
    for k in (10, 13):
        for lv in (0, 3):
            J(m.place_on_grid("3005", "Brown", cell=[10, k], level=lv, model="roof.ldr"))
    J(m.place_on_grid("3020", "Red", cell=[10, 10], to=[11, 13], level=6, model="roof.ldr"))
    J(m.add_part("roof.ldr", at=[0, 0, 0]))
    r = J(m.where_it_fits("3003", [[10, 10], [12, 13]], model="roof.ldr"))
    assert r["level"] == 7 and r["fits"] and "held_in_the_scene" not in r["fits"][0]


def test_a_part_on_a_turning_seat_says_where_it_points_and_how_it_turns(m):
    """A ladder clipped to a chimney's handle with no angle lay flat at the seat's own angle; the top of the reply
    said nothing of it ("angle": null), and its designer had wanted it hanging down (round 35)."""
    J(m.place_on_grid("3958", "Green", cell=[0, 0], level=0))
    for lv in (1, 4, 7, 10):
        J(m.place_on_grid("3003", "Red", cell=[2, 2], level=lv))
    h = J(m.place_on_grid("2540", "Black", cell=[2, 2], level=13))["id"]
    a = J(m.attach("6020", "Black", onto=[h]))
    assert a["seat"]["joints"] == 2
    assert a["turns"].startswith("it turns on this seat and stands at the seat's own angle 0, its far end toward -z")
    down = float(re.search(r"open=(-[\d.]+) swings its far end down", a["turns"]).group(1))
    J(m.undo())
    b = J(m.attach("6020", "Black", onto=[h], open=down))
    assert "turns" not in b and b["seat"]["angle"] == pytest.approx(360 + down, abs=0.5)
    # and a part that turns freely all round (a round plate on its stud) is not said to
    J(m.place_on_grid("3005", "Red", cell=[5, 5], level=1))
    assert "turns" not in J(m.attach("4073", "Red", onto=[J(m.place_on_grid("3005", "Red", cell=[0, 5], level=1))["id"]]))


def test_a_figure_at_two_studs_points_stands_on_their_top(m):
    """minifig(at=<the middle of two studs' `at` from connectors()>) stood the figure 2 LDU up - a stud's `at` is
    the middle of its shaft - joined to nothing; its designer lowered it by hand (a terrace, round 35)."""
    J(m.place_on_grid("3958", "Green", cell=[0, 0], level=0))
    p = J(m.place_on_grid("3022", "Red", cell=[2, 2], level=1))["id"]
    st = sorted(x["at"] for x in J(m.connectors(p, detail=True))["connectors"] if x["what"] == "stud")
    a, b = st[0], st[2]                                               # side by side along x
    assert a[1] == b[1] == -18.0 and a[2] == b[2]
    f = J(m.minifig(at=[(a[i] + b[i]) / 2 for i in range(3)], face=0))
    assert f["joined"] == {p: {"stud": 2}} and "warning" not in f
    assert "the middle of a stud's shaft" in f["at_was_a_studs_point"] and "(y=-16)" in f["at_was_a_studs_point"]
    J(m.undo())
    f = J(m.minifig(at=[60.0, -16.0, 50.0], face=0))                 # the surface itself: as it was
    assert f["joined"] == {p: {"stud": 2}} and "at_was_a_studs_point" not in f


def test_a_dish_on_a_round_plate_rests_on_its_stud_not_upside_down_in_it(m):
    """The sets centre a dish on a round 2 x 2 brick by a 1 x 1 round plate in the middle of its studs (5571).
    attach(dish, onto=[that plate]) took a seat turned over, its stud 6.7 LDU up into the plate's underside - two
    joints, one a stop in a hole - before the dish resting on the plate's stud (a terrace, round 35)."""
    J(m.place_on_grid("3958", "Green", cell=[0, 0], level=0))
    b = J(m.place_on_grid("3941", "White", cell=[2, 2], level=1))
    x, y, z = b["at"]
    r = J(m.add_part("6141", "White", at=[x, y - 8, z]))
    assert r["verdict"]["joined"] == {b["id"]: {"stud": 4}}
    d = J(m.attach("4740", "Light_Bluish_Grey", onto=[r["id"]]))
    assert d["at"] == [x, y - 16, z] and d["verdict"]["ok"] and "warnings" not in d["verdict"]


def test_where_nothing_fits_onto_a_part_both_parts_connectors_are_named(m):
    """seats(road sign 30258, onto=[a lamp post 2039]): "no connector of the part fits" and no more - the post is
    no bar, and the sets clip the sign onto bars (a bus depot, round 35)."""
    J(m.place_on_grid("3958", "Green", cell=[0, 0], level=0))
    lp = J(m.place_on_grid("2039", "Black", cell=[2, 2], level=1))["id"]
    r = J(m.seats("30258", "White", onto=[lp]))
    assert r["seats"] == [] and f"the part has 1 clip; {lp} has " in r["why"]
    assert r["why"].endswith("a clip goes on a bar - a handle, a bar 30374 or 87994, a plate or a tile with a bar")
    bar = J(m.place_on_grid("2540", "Black", cell=[0, 0], level=1))["id"]          # a handle: it fits there
    assert J(m.seats("30258", "White", onto=[bar]))["seats"]


def test_a_backpack_goes_between_torso_and_head(m):
    """a campus's planner put backpacks on 30 students: attach("2524", onto=[torso]) heard the neck was filled by
    the head, and with the head taken off and put back, hair after hair ran into the backpack (round 35). The sets
    stand the head 2 LDU up on a backpack, 3 on airtanks - and LDraw draws hair 0.9 LDU into a backpack's top."""
    J(m.place_on_grid("3811", "Green", cell=[0, 0], level=0))
    f = J(m.minifig(cell=[2, 2], level=0, face=0, neck="2524", headgear="3901"))
    ids = f["ids"]
    assert "neck" in ids and not f.get("collisions")
    s = m._sess()
    y = lambda i: float(s.find(i, None).m[1, 3])
    assert abs((y(ids["torso"]) - y(ids["head"])) - 26.0) < 0.01
    g = J(m.minifig(cell=[8, 2], level=0, face=0, headgear="3901"))["ids"]
    a = J(m.attach("3838", "Light_Bluish_Grey", onto=[g["torso"]]))
    assert a["worn"]["head_raised"]["by_ldu"] == 3.0 and set(a["worn"]["head_raised"]["parts"]) == {g["head"], g["headgear"]}
    assert abs((y(g["torso"]) - y(g["head"])) - 27.0) < 0.01
    c = J(m.check())
    assert c["ok"] and not c["collisions"]
    assert "not worn round a figure's neck" in J(m.minifig(cell=[14, 2], level=0, neck="3001"))["error"]


def test_baseplates_side_by_side_stand_on_the_table(m):
    """a campus's planner laid 38 baseplates edge to edge, heard "the model is in 18 pieces" and laid 15 plates over
    the seams by hand (round 35): a town's baseplates, or modular buildings, stand side by side so."""
    J(m.place_on_grid("3811", "Green", cell=[0, 0], level=0))
    J(m.place_on_grid("3811", "Light_Bluish_Grey", cell=[32, 0], level=0))
    J(m.place_on_grid("3005", "Red", cell=[2, 2], level=0))
    on_ = J(m.place_on_grid("3005", "Red", cell=[34, 2], level=0))["id"]
    c = J(m.check())
    assert c["ok"] and c["pieces"] == 1 and c["on_the_table"]["pieces"] == 1
    assert on_ in c["on_the_table"]["each"][0]
    r = J(m.review())
    assert not any(x["what"].startswith("the model is in") for x in r["must_fix"])
    assert r["facts"]["on_the_table"]["pieces"] == 1
    # a brick off the baseplates, on no base of its own, is loose as ever
    J(m.place_on_grid("3005", "Blue", cell=[70, 2], level=0))
    c2 = J(m.check())
    assert not c2["ok"] and c2["on_the_table"]["pieces"] == 1 and (c2["pieces"] == 2 or c2["isolated"])


def test_a_second_door_on_a_cupboard_hears_it_has_one(m):
    """a bus depot's lockers: a second 4533 on a 4532 heard "Filled already p409:c6", and its designer took it for a
    fault (round 35) - the sets give each 4532 one 4533."""
    J(m.place_on_grid("3958", "Green", cell=[0, 0], level=0))
    cb = J(m.place_on_grid("4532", "White", cell=[2, 2], level=1))["id"]
    d1 = J(m.attach("4533", "White", onto=[cb]))
    assert d1["verdict"]["ok"]
    d2 = J(m.attach("4533", "White", onto=[cb]))
    assert "error" in d2 and f"{cb} holds a 4533 there already ({d1['id']}): one is all it takes" in d2["why"]


def test_a_turntable_in_one_part_turns_on_its_own_base(m):
    """a bus depot's wash brushes stood on a 3680c01 - the turntable as one LDraw file, its top and base in it -
    and travel() said "p802 is part of the frame": nothing turned (round 35). Placed apart, 3680 and 3679 did."""
    J(m.place_on_grid("3958", "Green", cell=[0, 0], level=0))
    tt = J(m.place_on_grid("3680c01", "Black", cell=[2, 2], level=1))["id"]
    br = J(m.attach("3003", "Red", onto=[tt]))
    assert br["verdict"]["ok"]
    tr = J(m.travel(br["id"]))
    assert tr["driver"]["mode"] == "turn" and tr["driver"]["against"] == tt, tr
    assert tr["driver"]["note"] == f"{tt} is one part in pieces: its 3679 turns on its 3680"
    assert tr["range_means"] == "it turns freely all the way round, both ways"
    # the same turntable with its two halves placed one by one: turned as before
    J(m.new_model("apart"))
    J(m.place_on_grid("3958", "Green", cell=[0, 0], level=0))
    base = J(m.place_on_grid("3680", "Black", cell=[2, 2], level=1))["id"]
    top = J(m.attach("3679", "Light_Bluish_Grey", onto=[base]))["id"]
    tr2 = J(m.travel(J(m.attach("3003", "Red", onto=[top]))["id"]))
    assert tr2["driver"]["against"] == base and "note" not in tr2["driver"]


def test_a_box_that_cuts_a_figure_names_the_rest_of_it(m):
    """list_parts(box=, whole=True) round a seated driver left out the arm and hand that reached out of the box,
    and moving "the driver" left them behind in the bus (a bus depot, round 35)."""
    J(m.place_on_grid("3958", "Green", cell=[0, 0], level=0))
    f = J(m.minifig(cell=[2, 2], level=1, face=0, arms=[90, 0]))["ids"]       # its right arm held out in front
    g = J(m.minifig(cell=[5, 2], level=1, face=0))["ids"]                     # a neighbour beside it
    lo = J(m.list_parts(part=f["torso"]))["parts"][0]["low"]
    lp = J(m.list_parts(box=[[30, -120, lo[2] - 2], [90, 0, 70]], whole=True))
    listed = {r["id"] for r in lp["parts"]}
    cut = set(lp["figures_cut_by_the_box"]["left_out"])
    assert f["torso"] in listed and f["hand_right"] in cut and not cut & listed
    assert listed | cut >= set(f.values()) and not (listed | cut) & set(g.values())


def test_a_dish_on_one_stud_says_it_wants_a_stud_that_stands_alone(m):
    """A tea house's bowls and a cinema's kettle lid (4740, dome up) were put on studs among others: 0.9 LDU into
    the studs round, 'floating', and nothing said a dish sits on a stud that stands alone."""
    J(m.place_on_grid("3958", "Green", cell=[0, 0], level=0))
    d = J(m.place_on_grid("4740", "White", cell=[2, 2], level=1, dry_run=True))
    assert d["would"]["collide_with"] and "stands alone" in d["stands_on_one_stud"]
    J(m.place_on_grid("4073", "White", cell=[0, 0], level=1))
    ok = J(m.place_on_grid("4740", "White", cell=[0, 0], level=2, dry_run=True))
    assert ok["would"]["collide_with"] == [] and "stands_on_one_stud" not in ok      # on a round plate: fine
    pm = J(m.place_many([["4740", "Red", [4, 0], 1], ["3062b", "Red", [0, 4], 1]]))
    assert pm["on_one_stud"]["items"] == [0] and "4073" in pm["on_one_stud"]["why"]


def test_flags_on_a_row_of_handles_each_on_its_own_and_each_swings(m):
    """A market's stage had a row of handles 2540 end to end and a flag 2335 attached onto each: each was slid along
    the bars' line until its third clip caught the next handle's bar - every clip on 2 LDU of a bar's end - and
    turn_joint(flag, about=handle) said "rigid with each other (more than one joint line holds them)" (round 33).
    A clip on under 3 LDU of a bar counts after the clips that hold; of seats as good, the one on the handle
    asked alone comes first; and a clip only partly on a bar still turns on it."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    J(m.wall("Dark_Red", cells=[[3, 2], [3, 13]], level=0, courses=8))
    hs = [J(m.place_on_grid("2540", "Black", cell=[3, k], to=[3, k + 1], level=24))["id"] for k in range(2, 13, 2)]
    three = [x for x in J(m.seats("2335", onto=[hs[0]]))["seats"] if x["joints"] == 3]
    assert three and set(three[0]["to"]) == {hs[0], hs[1]}                     # (that seat is still there)
    f = J(m.attach("2335", "Red", onto=[hs[0]], seat=three[0]["seat"]))
    r = J(m.turn_joint(f["id"], about=hs[0], angle=-90, until_contact=True, dry_run=True))
    assert "error" not in r and r["turned"] == -90.0                           # (across two handles, it swings)
    J(m.undo())
    for n, h in enumerate(hs):
        f = J(m.attach("2335", ["Red", "Yellow", "Blue"][n % 3], onto=[h]))
        assert f["seat"]["to"] == [h] and f["seat"]["kinds"] == {"clip": 2}
        r = J(m.turn_joint(f["id"], about=h, angle=-90, until_contact=True))
        assert "error" not in r and r["turned"] == -90.0


def test_a_sign_on_side_studs_that_holds_by_few_says_which_way_the_grid_runs(m):
    """A market's sign 69729 on side studs - cell=[0, 0], to=[5, 1] on a wall facing +z - ran along -x from the
    wall's first stud and held by one stud; its designer found the way by dry runs from both ends (round 33). On an
    upright face i runs to the right as you face the studs, from the part's first stud: the reply says so when the
    part is on fewer than half the studs its base takes, and which cells the other way hold it better."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    row = [J(m.place_on_grid("87087", "White", cell=[i, 5], level=1, face="+z"))["id"] for i in range(2, 8)]
    r = J(m.place_on_grid("6636", "Red", on=row[0], cell=[0, 0], to=[5, 0]))
    few = r["on_few_studs"]
    assert few["studs"] == 1 and few["of"] == 6 and "to the right as you face the studs" in few["what"]
    assert few["the_other_way"] == {"cell": [0, 0], "to": [-5, 0], "on_studs": 6} and "undo()" in few["what"]
    J(m.undo())
    r = J(m.place_on_grid("6636", "Red", on=row[0], cell=[0, 0], to=[-5, 0]))
    assert "on_few_studs" not in r and set(r["verdict"]["joined"]) == set(row)
    # two courses of side-stud bricks: their studs a brick apart, a 2 x 6 tile's rows of holes 20 LDU
    m.new_model("courses")
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    w = [J(m.place_on_grid("30414", "White", cell=[i0, 5], to=[i0 + 3, 5], level=lv, face="+z"))["id"]
         for lv in (1, 4) for i0 in (2, 6, 10)]
    d = J(m.place_on_grid("69729", "Red", on=w[0], cell=[0, 0], to=[5, 1], dry_run=True))["on_few_studs"]
    assert d["studs"] == 4 and d["studs_between_its_holes"] >= 1 and "a brick (24 LDU) apart" in d["what"]
    assert d["the_other_way"]["on_studs"] == 6
    # on studs that point up nothing is said: the world's grid there runs as it always does
    m.new_model("flat")
    p = J(m.place_on_grid("3020", "Red", cell=[0, 0], level=0))["id"]
    assert "on_few_studs" not in J(m.place_on_grid("6636", "White", on=p, cell=[3, 0], to=[8, 0], dry_run=True))


def test_a_round_one_by_one_sunk_among_four_studs_is_held_by_its_tube(m):
    """A bank's builder could not put a dish 4740 on a round brick 3941 (round 33's D #6). The sets sink a 1 x 1
    round plate 6141 among the brick's four studs and put the dish on it (5571, 6355, 7347, 7410; 45 1 x 1 round
    parts among a 2 x 2's studs in the official models): the tube under it grips the four studs as a 2 x 2
    brick's does. That plate was joined to nothing and the brick under it 'isolated'. Held now - by three or four
    studs, or two across from each other; not by two side by side - and the dish's note says it."""
    s = m._sess()
    b = s.add("3941", "White")
    p = s.add("6141", "White", at=[0, -8, 0])
    s.add("4740", "White", at=[0, -16, 0])
    v = s.verdict(p)
    assert v["joined"][b] == {"stud": 4} and v["collisions"] == []
    c = J(m.check())
    assert c["ok"] and c["pieces"] == 1 and c["isolated"] == []
    for base, part in (("3022", "3062b"), ("3003", "59900")):         # a round brick, a cone: a brick up
        m.new_model(f"on_{base}")
        s = m._sess()
        q = s.add(base, "Red")
        assert s.verdict(s.add(part, "White", at=[0, -24, 0]))["joined"] == {q: {"stud": 4}}
    m.new_model("edges")
    s = m._sess()
    s.add("3020", "Red")                     # a 2 x 4 plate: past its end two studs only, side by side
    assert s.verdict(s.add("6141", "White", at=[-40, -8, 0]))["joined"] == {}
    q = s.add("3020", "Red", at=[0, 0, 60])
    on = s.add("6141", "White", at=[-10, -8, 70])                    # on a stud: on that stud alone
    assert s.verdict(on)["joined"] == {q: {"stud": 1}}
    m.new_model("across")
    s = m._sess()
    a1, a2 = s.add("3024", "Red", at=[-10, 0, -10]), s.add("3024", "Red", at=[10, 0, 10])
    assert s.verdict(s.add("6141", "White", at=[0, -8, 0]))["joined"] == {a1: {"stud": 1}, a2: {"stud": 1}}
    m.new_model("under")                                     # the brick put in under the plate, after it
    s = m._sess()
    p = s.add("6141", "White", at=[0, -8, 0])
    b = s.add("3941", "White")
    assert s.verdict(b)["joined"] == {p: {"stud": 4}}
    m.new_model("note")
    J(m.place_on_grid("3958", "Green", cell=[0, 0], level=0))
    d = J(m.place_on_grid("4740", "White", cell=[2, 2], level=1, dry_run=True))
    assert "6141" in d["stands_on_one_stud"] and "among its four studs" in d["stands_on_one_stud"]


def test_where_a_figure_fits_says_how_much_room_there_is(m):
    """A kiosk's vendor and a pavilion's figure found no place, and the designers read `why` (or nothing): the
    roof was too low. The reply says so as `why`, with the room there is over the free studs."""
    J(m.place_on_grid("3958", "Green", cell=[0, 0], level=0))
    for k in range(6):
        J(m.place_on_grid("3005", "White", cell=[0, k], level=1))
        J(m.place_on_grid("3005", "White", cell=[0, k], level=4))
    J(m.place_on_grid("3958", "Red", cell=[0, 0], level=7))                      # a roof 6 plates over the floor
    r = J(m.where_it_fits("minifig", cells=[[1, 1], [4, 4]], level=1))
    assert r["fits"] == [] and "6 plates of room" in r["why"] and "stands 12" in r["why"]
    taken = J(m.where_it_fits("minifig", cells=[[0, 0], [0, 5]], level=1))          # the wall's own cells
    assert taken["fits"] == [] and taken["why"].startswith("no free studs at level 1")


def test_roofs_of_other_pitches_and_one_that_steepens_toward_the_ridge(m):
    """A low roof (33 degrees: two cells in a course), a lower one that has to steepen where it is narrow, a
    steep one (75: three bricks a course), the hollow sweep of an East Asian roof ([18, 33, 45]) and a mansard
    ([75, 33]): each in one piece over its walls, no collisions, the ridge closed."""
    J(m.place_on_grid("3811", "Green", cell=[0, 0], level=0))
    J(m.wall("Tan", cells=[[2, 2], [11, 9]], level=0, courses=3))                # 10 x 8 walls
    low = J(m.roof("Red", cells=[[2, 2], [11, 9]], level=9, eaves=1, pitch=33, dry_run=True))
    assert low["pitches"] == [33, 33] and [c["rows_across"] for c in low["courses"][:2]] == [[1, 3, 8, 10], [3, 5, 6, 8]]
    assert low["ridge"].startswith("pointed") and low["by_part"].get("3297") and low["top_level"] == 16.75
    assert low["would_collide"] == []
    lower = J(m.roof("Red", cells=[[2, 2], [11, 9]], level=9, eaves=1, pitch=18, dry_run=True))
    assert lower["pitches"] == [18, 45] and lower["steeper_near_the_ridge"].startswith("courses 2")
    sweep = J(m.roof("Dark_Bluish_Grey", cells=[[2, 2], [11, 9]], level=9, eaves=1, pitch=[18, 33, 45]))
    assert sweep["pitches"][0] == 18 and sweep["collisions"] == [] and sweep["pieces"] == 1
    m.undo()
    steep = J(m.roof("Dark_Bluish_Grey", cells=[[2, 2], [11, 9]], level=9, eaves=0, pitch=75, dry_run=True))
    assert steep["pitches"] == [75, 75, 75] and steep["courses"][1]["level"] == 18 and steep["would_collide"] == []
    mansard = J(m.roof("Dark_Bluish_Grey", cells=[[2, 2], [11, 9]], level=9, eaves=0, pitch=[75, 33], dry_run=True))
    assert mansard["pitches"] == [75, 33] and mansard["courses"][1]["level"] == 18
    assert J(m.roof("Red", cells=[[2, 2], [11, 9]], level=9, pitch=30)).get("error")


def test_hinged_parts_say_which_way_they_fold_and_open_from_the_pose_shown(m):
    """The fire station's designer (round 29): the second leaf of a pair of doors, attach(angle=0), "landed at
    53.9 degrees" - on the far jamb a door stands shut at angle 180 - and a ladder's hinge "only folds between
    flat-toward-the-back and vertical, and seats() doesn't say which way". Each hinge seat says how far it folds
    each way from the pose shown and where the part's far end goes; open= counts from that pose."""
    J(m.place_on_grid("3811", "Green", cell=[0, 0], level=0))
    f = J(m.place_on_grid("42205", "White", cell=[4, 4], level=0))["id"]       # a 1 x 6 x 6 frame for two leaves
    ss = J(m.seats("80683", "Trans_Clear", onto=[f]))["seats"]
    up = [x for x in ss if x["its_top_faces"] == "up"]
    assert len(up) == 2 and sorted(x["angle"] for x in up) == [0.0, 180.0]      # a leaf on each jamb, shut
    for x in up:
        assert x["folds"][0]["open"] > 90 and x["folds"][1]["open"] <= 0
    ways = {x["folds"][0]["its_far_end_goes"] for x in up}
    assert len(ways) == 1                                                       # both swing out to the same side
    def leaves(how):
        # (seat numbers belong to a listing: the second leaf's is listed again once the first is on)
        for _ in range(2):
            x = next(x for x in J(m.seats("80683", "Trans_Clear", onto=[f]))["seats"] if x["its_top_faces"] == "up")
            a = J(m.attach("80683", "Trans_Clear", onto=[f], seat=x["seat"], open=how))
            assert a["seat"]["opened"] == how and not a["verdict"].get("collisions"), a
    leaves(90)
    m.undo()
    m.undo()
    leaves(0)
    # a 2 x 2 hinge top on its base: laid flat it lifts a few degrees only; standing, it folds back to flat
    b = J(m.place_on_grid("3937", "Red", cell=[12, 12], level=0))["id"]
    rows = J(m.seats("6134", "Red", onto=[b]))["seats"]
    flat = next(x for x in rows if x["its_top_faces"] == "up")
    lift = next(w for w in flat["folds"] if w.get("its_far_end_goes") == "up")
    assert abs(lift["open"]) < 10
    stand = next(x for x in rows if x["its_top_faces"] not in ("up", "down"))
    assert stand["folds"][0]["open"] > 85


def test_a_roof_dry_run_says_what_it_would_run_into(m):
    """A farm's dry run came back clean; laid, the gable bricks went 8 LDU into the hayloft's frame."""
    J(m.place_on_grid("3811", "Green", cell=[0, 0], level=0))
    J(m.wall("Red", cells=[[3, 3], [12, 12]], level=0, courses=4))
    beam = J(m.place_on_grid("3008", "Tan", cell=[7, 3], to=[7, 10], level=12))["id"]       # across under the ridge
    n = len(m._sess().model(None).refs)
    r = J(m.roof("Dark_Bluish_Grey", cells=[[3, 3], [12, 12]], level=12, eaves=0, gables=1, ridge="z",
                 gable_color="Red", dry_run=True))
    assert r["dry_run"] and "ids" not in r and len(m._sess().model(None).refs) == n
    assert r["would_collide"] and {w["with"] for w in r["would_collide"]} == {beam}
    assert all(w["roof_part"] and w["depth"] > 0 for w in r["would_collide"])
    assert not m._sess()._redo                                       # redo() would not lay it either


def test_the_booklet_names_what_hides_a_part_by_the_steps_list_parts_shows(m):
    """A tram stop's designer tried seven cameras on figures put in after two roofs: nothing said what hid
    them - and the booklet called their step "tramstop:46" where list_parts showed 47 (an empty step closed)."""
    tile = _canopy(m)
    J(m.set_step([tile], 9))                                         # steps 1-4 and 9: the booklet's fifth page
    h = J(m.make_instructions(dry_run=True))["new_parts_hidden"]
    assert h["pages"] == {"5": [tile]} and h["steps"] == {"5": "scene:9"}
    front = h["in_front"]["5"]
    rows = {x["id"]: x for x in J(m.list_parts())["parts"]}
    assert front and all(rows[f["id"]]["step"] == f["step"] < 9 and f["lines_stopped"] > 0 for f in front)
    assert "p1" not in {f["id"] for f in front}                      # not the plate it stands on
    g = J(m.make_instructions(dry_run=True, views={"scene:9": [88, 45]}))["new_parts_hidden"]   # by the model's step
    assert g["with_the_view_given"] == [5] and rows[g["in_front"]["5"][0]["id"]]["part"] == "41539"   # the canopy


def test_parts_brought_forward_together_go_in_steps_of_max_parts(m):
    """A farm's 59 floor tiles and flowers, all hidden and all joined to the same floor, were brought forward
    into one step - and nothing said so."""
    J(m.place_on_grid("41539", "Dark_Bluish_Grey", cell=[0, 0], level=0, step=1))
    J(m.wall("Tan", cells=[[0, 0], [7, 7]], level=1, courses=3, step=2))
    J(m.place_on_grid("41539", "Red", cell=[0, 0], level=10, step=3))
    tiles = J(m.paving([[1, 1], [6, 6]], ["Tan"], "slabs", sizes=[[1, 1]], level=1, step=4))["ids"]
    assert len(tiles) == 36
    r = J(m.plan_steps(max_parts=8))
    n = len(r["brought_forward"])
    assert n >= 30 and r["changed"] >= n                              # (a few show from one side or another)
    by = {}
    for x in J(m.list_parts())["parts"]:
        by.setdefault(x["step"], []).append(x["id"])
    assert max(len(v) for k, v in by.items() if set(v) & set(tiles)) <= 8
    a = J(m.assembly_check())
    assert a["in_that_order"] and not a.get("built_in_the_air")


def test_leave_out_colliding_takes_out_every_overlap_not_the_first_forty(m):
    """A canopy's fifty leaves laid with leave_out_colliding kept overlaps of 0.9 to 4 LDU: the check it read
    listed the first 40 collisions only."""
    J(m.place_on_grid("3811", "Green", cell=[0, 0], level=0))                            # a 32 x 32 baseplate
    items = [["3022", "Green", [i, k], 0] for k in (0, 4) for i in range(30)]           # each 2 x 2 on the next
    d = J(m.place_many(items, dry_run=True))
    assert d["n_collisions"] == 58 and len(d["collisions"]) == 20                       # all counted, 20 listed
    r = J(m.place_many(items, leave_out_colliding=True))
    assert r["collisions"] == [] and r["placed"] + len(r["left_out"]) == 60 and r["placed"] == 30
    assert J(m.check())["n_collisions"] == 0


def test_straight_track_sits_on_the_baseplate_and_joins_the_next_track(m):
    """53401 had no connector under it nor at its ends: a tram stop's rails were held down by plates laid over
    their ends, and two tracks laid end to end were two loose pieces (round 29)."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    a = J(m.place_on_grid("53401", "72", cell=[0, 4], level=0))
    assert a["verdict"]["joined"] == {"p1": {"stud": 12}} and not a["verdict"]["collisions"]
    x, y, z = m._sess().find(a["id"]).m[:3, 3]
    b = J(m.add_part("53401", "72", at=[float(x) + 320, float(y), float(z)]))
    assert b["verdict"]["joined"] == {"p1": {"stud": 12}, a["id"]: {"fixed": 2}}


def test_9v_track_and_a_point_join_at_their_ends_and_sit_on_studs(m):
    """LDraw cut 9V track's subparts anew (2865as01 ..., 2867as04/05) and the shadow library's snaps stayed on the
    old ones: a straight, a curve or a point joined nothing, and a siding had no point to leave the line by (round
    30, a water tower's brief). The three end sleepers carry the 9V end's joint and six stud holes again."""
    J(m.place_on_grid("782", "2", cell=[0, 0], level=0))                 # (its middle at x = z = 500)
    a = J(m.add_part("74746", "72", at=[340.0, -8.0, 500.0]))
    assert a["verdict"]["joined"] == {"p1": {"stud": 12}} and not a["verdict"]["collisions"]
    pt = J(m.add_part("75541c01-f1", "72", at=[820.0, -8.0, 500.0]))       # its entry at x = 500, on a's end
    assert pt["verdict"]["joined"].get(a["id"]) == {"fixed": 2}
    assert pt["verdict"]["joined"].get("p1") == {"stud": 6}              # (its entry's end sleeper)
    on = J(m.add_part("74746", "72", at=[1300.0, -8.0, 500.0]))            # past its straight exit
    assert on["verdict"]["joined"].get(pt["id"]) == {"fixed": 2}
    # the branch: 22.5 degrees off, its end sleeper at (333.85, 0, -259.10) in the point
    c, s_ = 0.923883, 0.382686
    br = J(m.add_part("74746", "72", at=[820 + 333.853 + 160 * c, -8.0, 500 - 259.104 - 160 * s_],
                      rot=[-c, 0, -s_, 0, 1, 0, s_, 0, -c]))
    assert br["verdict"]["joined"].get(pt["id"]) == {"fixed": 2}


def test_taking_a_part_out_says_what_it_leaves_loose(m):
    """The modular's tree leaves and the water tower's door (round 30): taken out from under them, the parts they
    held were left loose without a word, and found later in the way of what was built next."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    a = J(m.place_on_grid("3001", "Red", cell=[4, 4], level=0))
    b = J(m.place_on_grid("3020", "Blue", cell=[4, 4], level=3))
    c = J(m.place_on_grid("3024", "Yellow", cell=[4, 4], level=4))
    d = J(m.place_on_grid("3001", "Red", cell=[10, 10], level=0))
    assert J(m.remove_part(a["id"]))["left_loose"]["ids"] == sorted([b["id"], c["id"]])
    assert "left_loose" not in J(m.remove_part(d["id"]))          # (a base standing alone is not loose)
    J(m.undo())
    J(m.undo())
    assert J(m.remove_part([a["id"], b["id"]]))["left_loose"]["ids"] == [c["id"]]


def test_removing_ids_that_are_no_parts_of_the_model_is_an_error(m):
    """A garage's floors were laid twice (round 30): the ids of a floor's parts, given without model=, removed
    nothing, and `not_found` - the one word of it - went unread."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    a = J(m.place_on_grid("3001", "Red", cell=[4, 4], level=0))
    b = J(m.place_on_grid("3001", "Red", cell=[8, 4], level=0))
    sub = J(m.make_submodel([a["id"], b["id"]], "floor2.ldr"))
    r = J(m.remove_part([a["id"], b["id"]]))
    assert r["error"].startswith("nothing was removed") and sub["inside"][a["id"]] in r["error"]
    r = J(m.remove_part([sub["inside"][a["id"]], "p999"]))
    assert r["removed"] == [sub["inside"][a["id"]]] and "1 of the 2" in r["warning"]


def test_a_tree_at_the_edge_keeps_its_crown_over_the_base(m):
    """Three designers of round 30 (pagoda, garden, petrol station) had bushes and bamboo leaves reach past the
    baseplate - said tenth among the reply's keys, or by review() at the end - and turned leaves back by hand."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    r = J(m.tree([31, 20], kind="bush"))
    assert "reaches_past_the_base" not in r and r["cell"][0] < 31 and "past the base" in r["why_moved"]
    r = J(m.tree([16, 31], kind="bamboo", near=0))                  # kept where asked: what still reaches is said
    assert r["cell"] == [16, 31] and list(r)[0] == "reaches_past_the_base"


def test_a_9v_line_lifted_a_plate_takes_a_point_on_tiles(m):
    """The water tower's designer (round 30): the skill said to tile the studs under a 9V point - on a baseplate
    that cannot be done without lifting it. The line lifted a plate (plates under the track, tiles where the point
    goes, as the skill now says) takes the point without a collision, held by the track at its entry."""
    J(m.place_on_grid("782", "2", cell=[0, 0], level=0))
    J(m.place_on_grid("782", "2", cell=[50, 0], level=0))
    J(m.slab([[5, 21], [19, 28]], "72", level=0, layers=1))                # under the straight: x 100..400
    J(m.paving([[20, 8], [55, 28]], "72", "slabs", level=0))                  # under the point (its box's cells)
    a = J(m.add_part("74746", "72", at=[260.0, -16.0, 500.0]))
    assert not a["verdict"]["collisions"] and any("stud" in v for v in a["verdict"]["joined"].values())
    pt = J(m.add_part("75541c01-f1", "72", at=[740.0, -16.0, 500.0]))
    assert pt["verdict"]["collisions"] == [] and pt["verdict"]["joined"] == {a["id"]: {"fixed": 2}}


def test_an_inverted_slope_on_studs_is_told_it_is_held_from_above(m):
    """The modular's cornice (round 29): 13 inverted curved slopes 24201 stood loose on a course of bricks, each
    0.9 LDU into the stud under its curve, and nothing said why."""
    J(m.place_on_grid("3958", "72", cell=[0, 0], level=0))
    r = J(m.place_on_grid("24201", "Red", cell=[2, 2], level=1))
    assert "held from above" in r["verdict"]["not_joined_yet"]
    r = J(m.place_on_grid("3001", "Red", cell=[0, 3], level=3))                 # in the air: no such word
    assert "held from above" not in r["verdict"].get("not_joined_yet", "")


def test_part_info_says_where_the_grid_levels_put_its_origin(m):
    """What the diner's designer (round 29) missed most: "a part's stud plane and top in levels from its origin",
    to mix add_part and place_on_grid."""
    lv = J(m.part_info("3001"))["levels"]
    assert lv["origin_y"] == "-24 - 8 * level" and lv["top_level"] == "level + 3"
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    a = J(m.place_on_grid("3001", "4", cell=[4, 4], level=2))
    assert float(m._sess().find(a["id"]).m[1, 3]) == -24 - 8 * 2 and a["top_level"] == 2 + 3


def test_a_figure_holds_a_rolling_suitcase_by_its_handle(m):
    """37178 had no connector at all - a traveller's suitcase stood loose beside them - and its handle, once a bar,
    was in the hand only with the case into the floor: a bar that turns in its clip is now looked along at other
    turns too (train station, round 29)."""
    J(m.place_on_grid("3958", "72", cell=[0, 0], level=0))
    hand = J(m.minifig(cell=[2, 2], level=1))["ids"]["hand_right"]
    a = J(m.attach("37178-f1", "Lime", onto=[hand]))
    assert a["verdict"]["joined"].get(hand) == {"clip": 1} and not a["verdict"]["collisions"]


def test_a_storey_built_in_its_own_model_is_told_what_it_meets_in_the_scene(m):
    """A storey built with model= is checked in its own model: its parts did not see the walls they stand on nor
    what of the scene they ran into (the modular's designer's wish, round 30). Where the submodel is placed in the
    main model, each placing's verdict says `in_the_scene` - what the new parts are joined to outside it and what
    they collide with there - and a collision there comes first in the reply (`collides_in_the_scene`)."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    m.new_submodel("floor1.ldr")
    J(m.place_on_grid("3958", "72", cell=[2, 2], level=0, model="floor1.ldr"))
    J(m.wall("Tan", [[2, 2], [7, 7]], level=1, courses=3, model="floor1.ldr"))
    m.new_submodel("floor2.ldr")
    f1 = J(m.add_part("floor1.ldr", "16", at=[0, 0, 0]))["id"]
    f2 = J(m.add_part("floor2.ldr", "16", at=[0, 0, 0]))["id"]
    post = J(m.place_on_grid("3001", "4", cell=[10, 10], level=1))["id"]          # of the main model
    r = J(m.place_on_grid("3958", "72", cell=[2, 2], level=10, model="floor2.ldr"))    # on floor1's wall
    sc = r["verdict"]["in_the_scene"]
    assert sc["placed_as"] == [f2] and not sc.get("collisions") and r["verdict"]["ok"]
    assert sc["joined_outside"] and all(k.startswith(f1 + ".") for k in sc["joined_outside"])
    assert "collides_in_the_scene" not in r
    r = J(m.place_on_grid("3001", "1", cell=[10, 10], level=2, model="floor2.ldr"))      # into the main's brick
    assert list(r)[0] == "collides_in_the_scene" and not r["verdict"]["collisions"] and not r["verdict"]["ok"]
    assert r["collides_in_the_scene"]["first"][0] == dict(r["verdict"]["in_the_scene"]["collisions"][0])
    assert r["verdict"]["in_the_scene"]["collisions"][0]["into"] == post
    # the scene tools say it too, of every part they laid
    r = J(m.place_many([["3001", "1", [14, 14], 1], ["3001", "1", [10, 9], 2]], model="floor2.ldr"))
    assert list(r)[0] == "collides_in_the_scene" and r["in_the_scene"]["collisions"][0]["into"] == post
    # a submodel placed nowhere has no scene to be told of
    m.new_submodel("lamp.ldr")
    assert "in_the_scene" not in J(m.place_on_grid("3062b", "0", cell=[0, 0], level=0, model="lamp.ldr"))["verdict"]


def test_cladding_lays_bands_on_side_studs_and_a_panel_round_the_windows(m):
    """Tiles and plates on their side on a wall's face (round 32: the big scenes had 0.4-1.8% of their parts on
    their side, the modulars 3.6-19.5%). A band: the course's own bricks become bricks with studs on the side
    looking out - a brick half in the band split at its end - and the band's parts lie over those studs, the top
    20 LDU of the course, 8 LDU out (16 with plates under them). A panel: two layers lapped, hung on the courses
    whose row is one of its own, left open where the wall is."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    w = J(m.wall("Tan", [[2, 4], [17, 4]], level=0, courses=10,
                 openings=[{"cells": [[6, 4], [8, 4]], "levels": [6, 15]}]))
    assert w["pieces"] == 1 and not w["collisions"]
    s = m._sess()
    n0 = len(s.model(None).refs)
    r = J(m.cladding([[4, 4], [15, 4]], "-z", [3, 6], part="tile", color="White"))
    assert r["collisions"] == [] and r["pieces"] == 1 and "joined_to_nothing" not in r
    assert r["bands"][0]["level"] == 3 and r["bands"][0]["row_ldu"] == [28.0, 48.0]
    assert r["bands"][0]["cells"] == [[[4, 4], [15, 4]]] and r["anchors"]["bricks_split"] >= 1
    tiles = [x for x in s.model(None).refs if x.id in set(r["ids"])]
    assert tiles and all(abs(float(x.m[1, 1])) < 0.1 for x in tiles)          # on their side
    assert all(abs(float(x.m[2, 3]) - (80.0 - 8.0)) < 1e-6 for x in tiles)       # their top 8 LDU out of z = 80
    cells = set()
    for x in tiles:
        n_ = {"3070b": 1, "3069b": 2, "63864": 3, "2431": 4, "6636": 6, "4162": 8}[x.name.removesuffix(".dat")]
        c0 = int(round(float(x.m[0, 3]) / 20.0 - n_ / 2.0))
        cells |= set(range(c0, c0 + n_))
    assert cells == set(range(4, 16))
    sides = [x for x in s.model(None).refs if x.id in set(r["anchors"]["ids"])]
    assert sides and all(x.name.removesuffix(".dat") in ("87087", "11211", "30414") for x in sides)
    assert J(m.check())["ok"]
    # the wall's bricks it took out, each with what stands in its place: an id kept from before says so when it
    # is used again (a sticker for a sign's brick: "no part 'p18'"; round 33)
    rep = r["anchors"]["replaced"]
    assert 1 <= rep["n"] <= r["anchors"]["bricks_swapped"] + r["anchors"]["bricks_split"]
    row = rep["rows"][0]
    assert row["was"] in w["ids"] and row["now"] and all(x in {y.id for y in s.model(None).refs} for x in row["now"])
    err = J(m.sticker(row["was"], text="CAFE"))["error"]
    assert "taken out by cladding()" in err and row["now"][0] in err
    m.undo()                                                                       # one undo, anchors and all
    assert "taken out" not in J(m.inspect_part(row["was"])).get("error", "")
    assert len(s.model(None).refs) == n0 and not any(x.name.startswith(("87087", "11211", "30414"))
                                                     for x in s.model(None).refs)
    # plates under the band; every other course; a mix of colours
    r = J(m.cladding([[2, 4], [17, 4]], "-z", [0, 12], part="tile", depth=2, every=2,
                     colors={"White": 2, "Light_Bluish_Grey": 1}, seed=3))
    assert [b["level"] for b in r["bands"]] == [0, 6] and r["stands_out_ldu"] == 16.0
    assert r["collisions"] == [] and r["pieces"] == 1 and "joined_to_nothing" not in r
    # the course at level 6 has the window in it: the band goes round it, and says so
    assert r["bands"][1]["cells"] == [[[2, 4], [5, 4]], [[9, 4], [17, 4]]]
    assert any(e["level"] == 6 and e["cells"][0] == [6, 4] for e in r["left"])
    m.undo()
    # a panel round the window: rows of 20 LDU from the course at level 3, open over the window
    r = J(m.cladding([[2, 4], [17, 4]], "-z", [3, 27], part="tile", color="Sand_Blue", rows=0))
    p = r["panel"]
    assert p["rows"] == 9 and p["from_ldu"] == 28.0 and p["anchored_courses"] == [3, 18]
    assert {tuple(c) for c, _ in p["left_open"]} == {(6, 4), (7, 4), (8, 4)}
    assert r["collisions"] == [] and r["pieces"] == 1 and "not_held" not in p and "joined_to_nothing" not in r
    assert "sideways_now" not in r                    # (said of a model of 150 parts and more: shares of a few say nothing)
    # a face the line cannot have, and a line with no wall in it
    assert "face" in J(m.cladding([[2, 4], [17, 4]], "-x", [3, 6]))["error"]
    no = J(m.cladding([[4, 4], [15, 4]], "-z", [3, 6], part="round", color="Dark_Green"))
    assert "Dark_Green" in no["error"] and "White" in no["made_in"]          # (and what it is made in; round 33)
    assert "no brick course" in J(m.cladding([[2, 9], [17, 9]], "-z", [3, 6]))["error"]


def test_paving_lays_large_slabs_and_says_when_a_size_is_not_made(m):
    """slabs of sizes=[[6, 6]] were laid as 1 x 1 tiles, 36 a slab, where no 6 x 6 tile was known (round 32's
    museum: some 530 tiles for its floor): the large tiles are known now (3 x 6, 4 x 4, 4 x 8, 6 x 6, 6 x 8,
    8 x 16), a slab not made in the colour is laid as the largest tiles that are, and the edges too."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    r = J(m.paving([[2, 2], [27, 15]], colors="Light_Bluish_Grey", style="slabs", sizes=[[6, 6]]))
    assert r["by_part"].get("6881a Light_Bluish_Grey") == 8 and r["parts"] <= 16 and r["collisions"] == []
    assert "not_made_so_laid_as" not in r
    m.undo()
    r = J(m.paving([[2, 2], [27, 15]], colors="Dark_Bluish_Grey", style="slabs", sizes=[[6, 6]]))
    assert "6 x 6 in Dark_Bluish_Grey" in r["not_made_so_laid_as"]["sizes"] and r["parts"] <= 40
    m.undo()
    r = J(m.paving([[0, 0], [31, 31]], colors=["White", "Black"], style="checker"))
    assert r["parts"] == 1024 and "sizes=[[2, 2]]" in r["many_small_tiles"]


def test_stairs_cut_a_floor_of_ribbed_16x16_plates(m):
    """slab()'s largest plate, "Plate 16 x 16 with Underside Ribs" (91405), was not taken for a floor plate: the
    stairs ran into it and named it in their way (round 32's street block and museum)."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    J(m.new_submodel("gf.ldr")); J(m.add_part("gf.ldr", at=[0, 0, 0]))
    J(m.wall("Tan", [[0, 0], [17, 17]], level=0, courses=8, model="gf.ldr"))
    J(m.new_submodel("f2.ldr")); J(m.add_part("f2.ldr", at=[0, 0, 0]))
    r = J(m.slab([[0, 0], [17, 17]], "White", level=24, layers=2, model="f2.ldr"))
    assert r["by_part"]["91405 White"] == 2
    r = J(m.stairs([3, 6], "+x", to_level=26, level=0, width=2, color="Reddish_Brown", model="gf.ldr"))
    assert [o["part"] for o in r["opening"]] == ["91405", "91405"] and not r.get("in_the_way")
    assert r["collisions"] == []
    c = J(m.check())
    assert c["pieces"] == 1 and c["collisions"] == []


def test_a_car_lowers_onto_the_road_though_its_tyres_touch_its_arches(m):
    """a car placed as a submodel, its tyres 2 LDU into its mudguard's arches, was lowered 0 LDU by
    move_part(by=[0, 200, 0], until_contact=True): the tyres were found at the first step. Only what it runs
    into outside itself stops it now; and the arch says how high the sets put that mudguard (round 32's street
    block, #7 and #8)."""
    J(m.place_on_grid("3811", "71", cell=[0, 0], level=0))
    J(m.new_submodel("car.ldr"))
    inst = J(m.add_part("car.ldr", at=[0, 0, 0]))
    g = lambda part, col, cell, to=None, lv=0, **k: J(m.place_on_grid(part, col, cell=cell, to=to, level=4 + lv,
                                                                    model="car.ldr", **k))
    h = g("4600", "Black", [11, 11], [12, 12], 0, turn=90)
    for _ in range(2):
        rim = J(m.attach("4624", "Light_Bluish_Grey", onto=[h["id"]], model="car.ldr"))
        J(m.attach("3641", "Black", onto=[rim["id"]], model="car.ldr"))
    g("3788", "Red", [11, 10], [12, 13], 1)
    c = J(m.check("car.ldr"))
    whys = [x.get("why", "") for x in c["collisions"]]
    assert whys and all("official sets put it 24 LDU (3 plates)" in w and "raise it" in w for w in whys)
    mv = J(m.move_part(inst["id"], by=[0, 200, 0], until_contact=True))
    assert 10 < mv["moved"] < 20


def test_cladding_takes_a_wall_two_thick(m):
    """A bank's frieze laid two thick (wall(thick=2), 2 x N bricks) could not be clad - "2 x N bricks have no
    1 x N to swap" - and its builder laid two walls one thick instead (round 33's D #3). The face's row of each
    2 x N brick in a band's course becomes bricks with side studs, a plain 1 x N brick goes behind it; where that
    leaves the two rows untied - nothing under or over them - it says so."""
    J(m.place_on_grid("3811", "Dark_Bluish_Grey", cell=[0, 0], level=0))
    w = J(m.wall("White", [[2, 4], [13, 4]], level=0, courses=4, thick=2))
    assert set(w["by_part"]) <= {"3003", "3002", "3001", "2456", "3007", "3006"}
    c = J(m.cladding([[2, 4], [13, 4]], "-z", [0, 12], part="tile", color="Tan", every=2))
    assert "error" not in c and [b_["level"] for b_ in c["bands"]] == [0, 6]
    rep_ = c["anchors"]["replaced"]["rows"]
    assert {r_["part"] for r_ in rep_} <= {"3003", "3002", "3001", "2456", "3007", "3006"} and len(rep_) == 4
    by_ = collections.Counter(p_.name.lower().removesuffix(".dat") for p_ in m._sess().model(None).refs)
    assert by_["30414"] + by_["11211"] + by_["87087"] > 0 and by_["3010"] + by_["3004"] + by_["3005"] + by_["3009"] > 0
    assert c["collisions"] == [] and c["pieces"] == 1 and "rows_untied" not in c
    ch = J(m.check())
    assert ch["ok"] and ch["pieces"] == 1
    # every course clad, a wall standing on nothing (a frieze before its cornice): its rows come apart, and it says
    m.new_model("frieze")
    J(m.wall("White", [[2, 4], [9, 4]], level=0, courses=2, thick=2))
    f = J(m.cladding([[2, 4], [9, 4]], "+z", [0, 6], part="tile", color="Tan"))
    assert f["face_row"]["row"] == 5 and f["line"] == [[2, 5], [9, 5]]     # (the wall grew toward +k: k = 4 and 5)
    assert f["pieces"] > 1 and "every=2" in f["rows_untied"]["what"] and f["rows_untied"]["n"] >= 2


def test_cladding_stops_at_what_stands_in_front_of_the_face(m):
    """a museum's band of tiles ran on through the panels round its door, 8 LDU into them (round 32): it stops at
    them now - their cells left, no side stud given there - and says so; as a band, a band on plates, a panel."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    J(m.wall("White", [[2, 4], [17, 4]], level=0, courses=6, openings=[{"cells": [[8, 4], [9, 4]], "levels": [0, 12]}]))
    for c in ([7, 3], [10, 3]):                                    # pilasters either side of the door, flush on the face
        for lv in range(0, 12, 3):
            J(m.place_on_grid("3005", "Tan", cell=c, level=lv))
    d = J(m.cladding([[2, 4], [17, 4]], "-z", [3, 6], part="tile", color="Red", dry_run=True))
    r = J(m.cladding([[2, 4], [17, 4]], "-z", [3, 6], part="tile", color="Red"))
    assert d["stops_at"] == r["stops_at"] and r["collisions"] == [] and r["pieces"] == 1
    assert [x["cells"] for x in r["stops_at"]["rows"]] == [[[7, 4]], [[10, 4]]]
    assert r["stops_at"]["rows"][0]["levels"] == [3] and r["stops_at"]["rows"][0]["part"] == "3005"
    assert r["bands"][0]["cells"] == [[[2, 4], [6, 4]], [[11, 4], [17, 4]]]
    m.undo()
    r = J(m.cladding([[2, 4], [17, 4]], "-z", [3, 6], part="tile", depth=2, color="Red"))
    assert r["collisions"] == [] and r["stops_at"]["n_cells"] == 2
    m.undo()
    r = J(m.cladding([[2, 4], [17, 4]], "-z", [3, 15], part="tile", color="Sand_Blue", rows=0))
    assert r["collisions"] == [] and {tuple(c) for x in r["stops_at"]["rows"] for c in x["cells"]} == {(7, 4), (10, 4)}
    assert J(m.check())["collisions"] == []
    # what stands in front of the whole band leaves it no stud: the error names it (a sill band's builder, ledge
    # tiles laid in front of the wall first, read "no stud for the cladding to hold on" and nothing else; round 33)
    m.undo()
    J(m.wall("White", [[2, 10], [7, 10]], level=0, courses=6))
    ledge = J(m.place_on_grid("3009", "Tan", cell=[2, 9], to=[7, 9], level=3))["id"]
    e = J(m.cladding([[2, 10], [7, 10]], "-z", [3, 6], part="tile", color="Red"))
    assert "no stud for the cladding to hold on" in e["error"] and "(ran_into)" in e["error"]
    assert e["ran_into"] == [dict(by=ledge, part="3009", cells=[[i, 10] for i in range(2, 8)], levels=[3])]


def test_cladding_in_a_storey_says_it_reaches_past_the_base(m):
    """a museum's back wall clad at the baseplate's edge, in its floor's submodel: nothing said so until review()
    found 186 parts past the base; and review() named 12 of the street block's 205 (round 32)."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    J(m.new_submodel("f1.ldr")); J(m.add_part("f1.ldr", at=[0, 0, 0]))
    J(m.wall("White", [[0, 0], [31, 31]], level=0, courses=6, model="f1.ldr"))
    r = J(m.cladding(model="f1.ldr", cells=[[2, 31], [29, 31]], face="+z", levels=[3, 6], part="tile", color="Tan"))
    past = r["reaches_past_the_base"]
    assert past["n"] >= 13 and len(past["parts"]) == 12 and len(past["all_ids"]) == past["n"]
    rv = J(m.review())
    row = next(x for x in rv["look_at"] if "past the base" in x["what"])
    assert row["n"] == past["n"] and row["by_where"][0]["side"] == "+z" and row["by_where"][0]["what"] == "f1.ldr"


def test_a_hat_that_runs_into_a_beam_stays_on_the_figure_and_says_so(m):
    """a police hat that ran into a column was lost from the figure (its id still in the reply) and the reply
    said the hat had no connector for a head - the same hat sat on two other guards (round 32's museum)."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    for lv in range(0, 12, 3):
        J(m.place_on_grid("3005", "15", cell=[5, 5], level=lv))
    beam = J(m.place_on_grid("3034", "15", cell=[3, 5], to=[10, 6], level=12))["id"]
    r = J(m.minifig(cell=[8, 5], level=0, face=0, torso="Dark_Blue", legs="Black", headgear="3624",
                    headgear_color="Black"))
    hat = r["ids"]["headgear"]
    assert hat in {p["id"] for p in J(m.list_parts())["parts"]}
    assert {beam, hat} in [{c["a"], c["b"]} for c in r["collisions"]]
    assert "no connector" not in r.get("headgear_warning", "")


def test_a_submodel_placed_as_soon_as_it_is_made_is_said_to_be_empty(m):
    """add_part("floor1.ldr") right after new_submodel - as lift_off's help says to - answered
    verdict: {"error": "no parts ['p3']"} (round 32's museum)."""
    J(m.new_submodel("floor1.ldr"))
    v = J(m.add_part("floor1.ldr", at=[0, 0, 0]))["verdict"]
    assert "error" not in v and v["empty_submodel"]


def test_a_parasol_goes_on_a_bar(m):
    """958, the 8 x 8 umbrella, had no connector: a square's parasol was a dish on an axle instead (round 32's town
    square). The hole under its middle takes a bar now."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    pole = J(m.place_on_grid("3957", "Black", cell=[10, 10], level=0))["id"]
    r = J(m.attach("958", "White", onto=[pole]))
    assert pole in r["verdict"]["joined"] and r["verdict"]["collisions"] == []
    ref = next(x for x in m._sess().model(None).refs if x.id == r["id"])
    assert float(ref.m[1, 1]) > 0.99                                    # upright: the canopy over the pole
    # and on its own stand, 957: the stand on its 3 x 2 sockets (put half a stud off them, it joined nothing), the
    # umbrella on its pole, 170 LDU up as the sets have it (it "took no seat" - a beach's planner, round 34)
    st = J(m.place_on_grid("957", "Blue", cell=[20, 20], level=0))
    assert st["occupies"] == [[20, 20], [22, 21]] and st["verdict"]["joined"] == {"p1": {"stud": 6}}
    u = J(m.attach("958", "Red", onto=[st["id"]]))
    assert st["id"] in u["verdict"]["joined"] and u["verdict"]["collisions"] == []
    assert abs((u["at"][1] - st["at"][1]) + 170) <= 2.5 and J(m.check())["ok"]


def test_paving_and_slab_in_a_new_storey_use_the_baseplate_under_it(m):
    """paving(model="station_f1.ldr") on a new storey said "no free studs" over the baseplate it stands on, and
    slab() and terrain() the same (round 32's railway station); and once laid there, the tiles are not "joined to
    nothing" - they hold on the baseplate."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    J(m.new_submodel("f1.ldr")); J(m.add_part("f1.ldr", at=[0, 0, 0]))
    r = J(m.paving([[2, 2], [13, 9]], colors="Tan", style="slabs", sizes=[[2, 4]], model="f1.ldr"))
    assert r["level"] == 0 and r["parts"] == 12 and r["collisions"] == [] and "joined_to_nothing" not in r
    r = J(m.slab([[16, 2], [25, 9]], "White", layers=1, model="f1.ldr"))
    assert r["rests_on_studs"] == 80 and r["collisions"] == []
    r = J(m.scatter(["33291:Magenta"], [[0, 12], [9, 15]], count=6, model="f1.ldr"))
    assert r["placed"] == 6 and "taken_off" not in r
    assert J(m.check())["pieces"] == 1


def test_a_4x4_tile_is_held_by_the_studs_under_it(m):
    """1751 (Tile 4 x 4) had no connector in the shadow library: a panel of cladding() or paving() laid one joined to
    nothing (round 32's street block). overlay/plates.dat gives it the stud holes of a 4 x 4 plate."""
    J(m.place_on_grid("3031", "4", cell=[0, 0], level=0))
    r = J(m.place_on_grid("1751", "15", cell=[0, 0], level=1))
    assert r["verdict"]["joined"] == {"p1": {"stud": 16}} and r["verdict"]["collisions"] == []


def test_style_names_the_parts_a_familys_sets_use_that_the_model_hardly_does(m):
    """review(like=) and describe_model(like=) list the parts at least half of the family's official sets use that
    the model uses a quarter as much of or less (per 1,000 parts) - the big scenes of round 31 had a 1 x 2 plate
    2 times per 1,000 parts, the modulars 50."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    J(m.wall("Tan", [[1, 1], [30, 30]], level=0, courses=12))                 # (150 parts and more)
    st = J(m.describe_model(like="modular"))["style"]
    few = {r["part"]: r for r in st["their_parts_little_used_here"]}
    assert "3023b" in few and few["3023b"]["here_per_1000"] == 0.0 and few["3023b"]["in_their_sets"] == "14 of 14"
    import collections
    most = collections.Counter(r.name.removesuffix(".dat") for r in m._sess().model(None).refs).most_common(2)
    assert not ({p for p, _ in most} & set(few))                          # what the wall is made of
    assert len(few) <= 12 and all(r["here_per_1000"] <= 0.25 * r["their_per_1000"] for r in few.values())
    r = J(m.review(like="modular"))
    assert any(x.get("parts") and "3023b" in x["parts"] for x in r["look_at"])


def _lay_track(m, seq, start, model=""):
    """Lay track pieces end to end from `start` (a point and the way out of it): [(part, its end to join)]."""
    import numpy as np
    from brickcad import ride
    s = m._sess()
    p, d = np.asarray(start[0], float), np.asarray(start[1], float)
    ids = []
    for part, e_in in seq:
        g = ride.piece(s, s.doc().scope, part + ".dat")
        q, dq = g["ends"][e_in]
        a = np.arctan2(-d[2], -d[0]) - np.arctan2(dq[2], dq[0])
        c, sn = np.cos(a), np.sin(a)
        R = np.array([[c, 0, -sn], [0, 1, 0], [sn, 0, c]])
        t = p - R @ q
        t[1] = 0.0
        ids.append(J(m.add_part(part, "7", at=[round(float(v), 3) for v in t],
                                rot=[round(float(v), 6) for v in R.reshape(-1)], model=model))["id"])
        o = [i for i in range(len(g["ends"])) if i != e_in][-1 if len(g["ends"]) == 2 else 0]
        p, d = R @ g["ends"][o][0] + t, R @ g["ends"][o][1]
    return ids, p


def test_ride_puts_a_train_on_its_rails_and_runs_it_round_the_track(m):
    """ride(): the track read from its pieces (9V straights, curves, a point and its S-shaped branch); each
    vehicle let down onto the rails, its axles over the middle of the track; the train run round the loop with
    what it runs into, two vehicles that touch on a curve, the platform beside and the canopy over it, and an
    axle held rigidly in a long wheelbase pulled off the middle of a curve past its flanges' room."""
    import numpy as np
    from brickcad import ride
    s = m._sess()
    g = ride.piece(s, s.doc().scope, "75541c01-f2.dat")
    assert [w["kind"] for w in g["ways"]] == ["straight", "S"] and np.allclose(g["ends"][1][0][[0, 2]],
                                                                             [333.9, -259.1], atol=0.2)
    assert g["ways"][0]["pts"][:, 1].max() == -16.0                    # the rails' tops
    ids, end = _lay_track(m, [("75541c01-f2", 2), ("74746", 1)] + [("74747", 1)] * 8 + [("74746", 1)] * 3 +
                          [("74747", 1)] * 8, start=([-320.0, 4.0, 0.0], [1.0, 0.0, 0.0]))
    assert np.allclose(end, [-320.0, 4.0, 0.0], atol=0.1)               # an oval that closes
    J(m.new_submodel("coach.ldr"))
    J(m.add_part("3026", "4", at=[0, -8, 0], model="coach.ldr"))
    for x in (-90, 90):
        J(m.add_part("2878c01", "0", at=[x, 0, 0], rot=[0, 0, 1, 0, 1, 0, -1, 0, 0], model="coach.ldr"))
    J(m.new_submodel("wagon.ldr"))
    J(m.add_part("3026", "1", at=[0, -8, 0], model="wagon.ldr"))
    for x in (-110, 0, 110):                                            # three axles held rigid
        J(m.add_part("2878c01", "0", at=[x, 0, 0], rot=[0, 0, 1, 0, 1, 0, -1, 0, 0], model="wagon.ldr"))
    coach = J(m.add_part("coach.ldr", "16", at=[-120, -76, 3]))["id"]   # 5 too high, 3 off the middle
    wagon = J(m.add_part("wagon.ldr", "16", at=[400, -71, 0]))["id"]
    for x in (-200, -40, 120):
        J(m.add_part("3008", "71", at=[x, -24, 110]))                    # a platform edge
    J(m.add_part("3958", "15", at=[-80, -150, 40]))                     # a canopy
    r = J(m.ride([wagon, coach], studs=0, apply=True))
    assert r["closest_beside"]["after_studs"] == 0.0                   # where it stands (null till round 32)
    seated = r["vehicles"][1]["on_the_rails"]
    assert seated["how"] == "let down onto the rails" and abs(seated["moved_ldu"][2] + 3.0) < 0.2
    bog = [i for i in s._instances_of(s.main)[0] if str(i.part).startswith("2878c01")]
    assert all(36.5 <= -(i.m[1, 3] + 34.0) <= 37.1 for i in bog), [-(i.m[1, 3] + 34.0) for i in bog]  # axles 37 over the track origin
    J(m.undo())
    # round the loop: the point is set to branch, so the second time round it goes off onto the branch
    r = J(m.ride([wagon, coach]))
    assert r["toward"] == "+x" and r["runs_into"] == []
    assert any(p_["goes"] == "branching" for p_ in r["line"]["points"])
    assert r["closest_beside"]["what"] == "Brick 1 x 8" and r["closest_beside"]["ldu"] <= 45
    assert r["closest_over"]["what"].startswith("Plate 6 x 6")
    mid = next(a for a in r["axles"] if a["vehicle"] == wagon and a["axle"] == 2)
    assert mid["most_off_the_middle_ldu"] > 6.0 and mid.get("rides_up_on_the_rail")
    assert "ride up on the rail" in r["says"]
    for a in r["axles"]:
        if a["vehicle"] == coach:
            assert a["most_off_the_middle_ldu"] < 0.6 and not a.get("rides_up_on_the_rail")
    # set straight, it goes once round; a brick on the line stops it
    r = J(m.ride([wagon, coach], switches={ids[0]: "straight"}))
    assert "once round the loop" in r["says"] and r["line"]["ahead"] == "goes on"
    J(m.add_part("3005", "4", at=[1333, -40, -400]))                   # 60 degrees round the first curve
    r = J(m.ride([wagon, coach], switches={ids[0]: "straight"}, apply=True))
    assert r["runs_into"] and r["runs_into"][0]["what"] == "Brick 1 x 1" and 20 < r["clear_for_studs"] < 60
    assert "undo()" in r["moved"]
    assert "error" in J(m.ride("nothing_here"))


def test_a_wagon_on_legos_bogies_turns_them_round_a_curve(m):
    """LEGO's own bogie (round 37): a 4092b bogie plate pinned up into a train base's round hole - named with
    to= and stood upright by align (align froze every turn of a seat that spins free, and none was left) - with
    two wheel holders on the plate's own stud holes; its pin's end in a plate laid over the hole is tight, not a
    collision; ride() turns each bogie under its middle round the curves, axles on the middle of the track."""
    import numpy as np
    UP = [[0, -1, 0], [0, -1, 0]]
    ids, end = _lay_track(m, [("74746", 1)] * 2 + [("74747", 1)] * 8 + [("74746", 1)] * 2 + [("74747", 1)] * 8,
                          start=([-320.0, 4.0, 0.0], [1.0, 0.0, 0.0]))
    assert np.allclose(end, [-320.0, 4.0, 0.0], atol=0.1)
    W = "wagon.ldr"
    J(m.new_submodel(W))
    base = J(m.place_on_grid("92339", "72", cell=[0, 0], to=[27, 5], level=0, model=W))["id"]
    plates = []
    for x in (80, 480):
        hole = J(m.connectors(base, near=[x, 4, 60], model=W))["connectors"][0]
        r = J(m.attach("4092b", "0", to=[hole["id"]], align=UP, model=W))
        assert r["verdict"]["joined"][base] == {"pin": 1} and np.allclose(r["at"], [x, 4, 60]), r
        plates.append(r["id"])
        for dx in (-30, 30):
            w = J(m.attach("2878c01", "0", onto=[r["id"]], prefer=[x + dx, 12, 60],
                           align=[UP, [[0, 0, 1], [1, 0, 0]]], model=W))
            assert w["verdict"]["joined"][r["id"]] == {"stud": 6}, w
    J(m.place_on_grid("3022", "4", cell=[3, 2], to=[4, 3], level=1, model=W))     # a plate over the hole
    c = J(m.check(model=W))
    assert c["pieces"] == 1 and c["collisions"] == [], c
    t = J(m.travel(plates[0], model=W, ground=base))
    assert t["range"][0] <= -14.5 and t["range"][1] >= 14.5, t                     # R40 asks 14.5 degrees
    wagon = J(m.add_part(W, "16", at=[-280, -100, -60]))["id"]
    J(m.ride([wagon], studs=0, apply=True))
    r = J(m.ride([wagon]))
    assert "once round the loop" in r["says"] and r["runs_into"] == [], r["says"]
    assert r["vehicles"][0]["carried_by"] == "two bogies that turn", r["vehicles"][0]
    axles = [a for a in r["axles"] if a["vehicle"] == wagon]
    assert len(axles) == 4 and all(a["most_off_the_middle_ldu"] < 1.0 and not a.get("rides_up_on_the_rail")
                                   and a.get("on_a_bogie_that_turns") for a in axles), axles


def test_a_figure_between_columns_says_what_of_it_runs_into_them(m):
    """standing figures 0.9 LDU into the columns of a station's hall came with no word of the room a figure
    takes (round 32): its arms and hands, by name, and to leave a stud beside it."""
    m.add_part("3811", "2", at=[0, 0, 0])
    for L in range(0, 18, 3):
        J(m.place_on_grid("3062b", "15", cell=[6, 4], level=L))
        J(m.place_on_grid("3062b", "15", cell=[3, 4], level=L))
    r = J(m.minifig(cell=[4, 4], level=0, near=0))
    rows = r["body_into"]["rows"]
    assert {x["its"] for x in rows} >= {"arm right", "arm left"} and all(x["what"].startswith("Brick 1 x 1 Round")
                                                                       for x in rows)
    assert "leave a stud free beside it" in r["body_into"]["what"]
    assert "body_into" not in J(m.minifig(cell=[10, 10], level=0))
    # by default its arms, which no pose clears of the columns, take it a stud off their line (round 34)
    m.undo()
    m.undo()
    d = J(m.minifig(cell=[4, 4], level=0))
    assert d["moved_from"] == [4, 4] and d["feet_on"] == [[4, 3], [5, 3]] and d["collisions"] == [] and \
        "body_into" not in d and "1 stud to -z" in d["moved"]


def test_a_wall_laid_in_a_submodel_says_what_it_runs_into_in_the_scene(m):
    """a station's wall, laid in its storey's submodel, ran into the slab above - placed elsewhere - and its reply
    said nothing (round 32): what it meets where the submodel stands comes first, as from the other tools."""
    m.add_part("3811", "2", at=[0, 0, 0])
    J(m.new_submodel("f1.ldr"))
    J(m.add_part("f1.ldr", "16", at=[0, 0, 0]))
    slab = J(m.place_on_grid("3958", "72", cell=[2, 0], level=8))["id"]
    r = J(m.wall("15", [[0, 0], [7, 0]], level=0, courses=3, model="f1.ldr"))
    assert list(r)[0] == "collides_in_the_scene" and r["collides_in_the_scene"]["first"][0]["into"] == slab


def test_a_wheel_holder_plate_asked_on_the_grid_says_it_goes_under_a_plate(m):
    """place_on_grid("6157", ...) said only "no turn takes the cells" to a station's designer (round 32): a part
    held by nothing underneath but one pin hole goes under what it carries, by attach()."""
    m.add_part("3811", "2", at=[0, 0, 0])
    r = J(m.place_on_grid("6157", "0", cell=[4, 4], level=0, to=[5, 5]))
    assert "attach('6157', onto=[" in r["error"]
    p = J(m.add_part("3020", "72", at=[300, -100, 300]))["id"]
    a = J(m.attach("6157", "0", onto=[p]))
    assert a["verdict"]["joined"] == {p: {"stud": 4}} and not a["verdict"]["collisions"]


def test_ride_crosses_a_gap_between_ends_in_line_when_asked(m):
    """a rail depot's engine stopped at its turntable deck's 30 LDU gap, the line "ended" (round 32): the gap is
    named with how to cross it, and gap= takes the train across ends in line with each other."""
    J(m.new_submodel("cart.ldr"))
    J(m.add_part("3026", "4", at=[0, -8, 0], model="cart.ldr"))
    for x in (-60, 60):
        J(m.add_part("2878c01", "0", at=[x, 0, 0], rot=[0, 0, 1, 0, 1, 0, -1, 0, 0], model="cart.ldr"))
    a = J(m.add_part("74746", "72", at=[0, 0, 0]))["id"]
    b = J(m.add_part("74746", "72", at=[350, 0, 0]))["id"]            # its end 30 LDU from a's
    cart = J(m.add_part("cart.ldr", "16", at=[-40, -67, 0]))["id"]
    r = J(m.ride(cart, toward="+x", studs=20))
    assert r["line"]["ends_that_do_not_meet"] == [dict(pieces=[a, b], apart_ldu=30.0)]
    assert "gap=" in r["line"]["across_a_gap"] and r["line"]["ahead"] == "the track ends"
    r = J(m.ride(cart, toward="+x", studs=20, gap=32))
    assert r["line"]["gaps_crossed"] == [dict(pieces=[a, b], apart_ldu=30.0)]
    assert r["clear_for_studs"] == 20.0 and r["runs_into"] == []


def test_a_jumper_goes_over_a_window_whose_one_stud_stands_between_two_cells(m):
    # a 30044 window is 8 plates high: the wall lays a plate over it to come level with its courses - over the
    # window's one stud, between its two cells, a jumper (the station's #7: a 1 x 2 plate there joined nothing)
    m.add_part("3811", "2", at=[0, 0, 0])
    w = J(m.place_on_grid("30044", "47", cell=[2, 0], level=0, turn=0))
    assert w["occupies"] == [[2, 0], [3, 0]]
    r = J(m.wall("15", [[0, 0], [5, 0]], level=0, courses=3))
    assert r["by_part"].get("15573") == 1 and "3023" not in r["by_part"], r["by_part"]
    assert r["jumpers_on_a_stud_between_cells"]["n"] == 1
    c = J(m.check())
    assert c["ok"] and c["pieces"] == 1 and not c["loose"]
    jp = J(m.list_parts(part="15573"))["parts"][0]
    assert jp["at"] == [60.0, -72.0, 10.0]                   # its middle over the window's stud


def test_a_wall_two_thick_lays_a_jumper_over_a_windows_stud_too(m):
    """A campus hall's side windows (round 35, block E), a 60593 with an arched top 30044 on it turned to face x:
    the wall two thick round them laid a 2 x 2 plate over the arch's one stud, between two cells, and ran 0.9 LDU
    into it - its builder made them square-headed. A wall two thick lays its two rows apart there, a jumper in the
    window's row and the next plate over the jumper's own stud a 1 x n; where a brick course comes down on such a
    stud, the reply says so (`laid_over_a_stud_between_cells`), as a wall one thick does."""
    for base, jumper in ((3, True), (5, True), (4, False)):
        m.new_model(f"t{base}")
        m.add_part("3811", "2", at=[0, 0, 0])
        a = J(m.place_on_grid("60593", "White", cell=[2, 6], level=base, turn=90))
        b = J(m.place_on_grid("30044", "White", cell=[2, 6], level=a["top_level"], turn=90))
        assert b["occupies"] == [[2, 6], [2, 7]]
        w = J(m.wall("White", cells=[[2, 3], [2, 11]], level=0, courses=(int(b["top_level"]) + 3) // 3, thick=2))
        c = J(m.check())
        if jumper:
            assert w["by_part"].get("15573") == 1 and w["jumpers_on_a_stud_between_cells"]["n"] == 1, w["by_part"]
            assert c["collisions"] == [], (base, c["collisions"])
            assert "laid_over_a_stud_between_cells" not in w
        else:
            assert w["laid_over_a_stud_between_cells"]["at"] == [dict(cells=[[2, 6], [2, 7]], level=21)]


def test_no_seam_comes_down_on_a_jumpers_stud(m):
    """The jumper over a 30044 has its one stud between two cells too: a seam of the course over it there ran
    0.9 LDU into it (round 32's street block, its bakery's arched windows) - the wall's bond, and cladding's
    split of a brick into bricks with side studs, keep a brick across such a stud."""
    items = [dict(part="30044", color="White", cell=[i, 24], level=29, to=[i + 1, 24]) for i in (7, 12)]
    J(m.place_many(items))
    w = J(m.wall("Tan", cells=[[4, 24], [17, 30]], level=26, courses=6))
    assert w["jumpers_on_a_stud_between_cells"]["n"] == 2 and w["collisions"] == []
    r = J(m.cladding([[4, 24], [17, 24]], "-z", [38, 41], part="tile", color="White"))
    assert r["collisions"] == [] and r["pieces"] == 1
    c = J(m.check())
    assert c["pieces"] == 1 and c["collisions"] == []


def test_an_auto_arch_stays_under_the_top_of_its_wall(m):
    # an opening as high as the wall but for a course: a tall arch would stand over the wall's top (the castle's
    # #6, 15254 at levels 11 to 17 on a wall to 15); auto picks one that fits, a named one is warned of
    r = J(m.wall("71", [[24, 22], [24, 31]], level=0, courses=5,
                 openings=[{"cells": [[24, 25], [24, 28]], "levels": [0, 12], "arch": "auto"}]))
    assert r["top_level"] == 15 and "15254" not in r["by_part"] and r["by_part"].get("3455") == 1, r["by_part"]
    assert "arch_over_the_wall_top" not in r
    m.new_model("arch2")
    r = J(m.wall("71", [[24, 22], [24, 31]], level=0, courses=5,
                 openings=[{"cells": [[24, 25], [24, 28]], "levels": [0, 12], "arch": "15254"}]))
    assert r["arch_over_the_wall_top"][0]["arch"] == "15254" and r["arch_over_the_wall_top"][0]["reaches_level"] == 17


def test_a_part_turned_in_place_stays_on_its_studs(m):
    # turned about its origin a horse turned round ended off its studs (the castle's #11): one part turned by
    # quarter turns about the up axis turns about the middle of what takes the studs under it
    for part, cell, deg in (("4493c01", [3, 3], 180), ("4493c01", [3, 3], 90), ("3004", [2, 2], 90)):
        m.new_model("t")
        m.place_on_grid("3958", "2", cell=[0, 0], level=0)
        pid = J(m.place_on_grid(part, "88", cell=cell, level=1))["id"]
        r = J(m.move_part(pid, turn=[0, 1, 0, deg]))
        assert r.get("turned_about"), r
        c = J(m.check())
        assert c["pieces"] == 1 and not c["collisions"], (part, deg, c)
    assert r["then_onto_the_grid_by"] == [-10.0, 0.0, -10.0]          # a 1 x 2 turned a quarter: half a stud back


def test_every_connector_row_has_its_id(m):
    # the station's #5: rows without one, a KeyError
    rows = J(m.connectors("3001", detail=True))["connectors"]
    assert rows and all(r["id"] == r["name"] for r in rows)
    pid = J(m.add_part("3001", "4", at=[0, 0, 0]))["id"]
    rows = J(m.connectors(pid, detail=True))["connectors"]
    assert all(r["id"] == f"{pid}:{r['name']}" for r in rows)
    J(m.new_submodel("sub.ldr"))
    J(m.add_part("3001", "4", at=[0, 0, 0], model="sub.ldr"))
    sid = J(m.add_part("sub.ldr", "16", at=[0, -24, 0]))["id"]
    rows = J(m.connectors(sid, detail=True))["connectors"]
    assert rows and all(r["id"] == r["name"] and r["id"].startswith(sid + ".") for r in rows)


def test_steps_cut_anew_go_from_below(m):
    # the station's ground floor began its file with a window frame and the fourth course: the steps cut anew
    # followed it, 101 parts put in before what they stand on. From below now; a lamp hung under a roof waits
    # for nothing
    from brickcad import assembly
    s = m._sess()
    m.place_on_grid("3958", "2", cell=[0, 0], level=0)
    m.place_on_grid("60593", "15", cell=[1, 0], level=4)
    J(m.wall("19", [[0, 0], [5, 5]], level=1, courses=4))
    mdl = s.models[s.main]
    win = next(r for r in mdl.refs if r.name.startswith("60593"))
    top_course = [r for r in mdl.refs if r.name.startswith("30") and r.m[1, 3] < -95]
    assert top_course
    first = [win] + top_course
    mdl.refs[:] = first + [r for r in mdl.refs if r not in first]   # the file begun from the top
    s._doc_cache = None
    p = J(m.plan_steps(keep_steps=False, dry_run=True, max_parts=6))
    step = {u: row["step"] for row in p["steps"] for u in row["parts"]}
    A = assembly.Assembly(s, None)
    lo, hi = A.lo, A.hi
    unit = {A.top[k]: k for k in range(len(A.top))}
    bad = []
    for a_ in step:
        for b_ in step:
            i, j = unit.get(a_), unit.get(b_)
            if i is None or j is None or a_ == b_:
                continue
            over = min(hi[i][0], hi[j][0]) - max(lo[i][0], lo[j][0]) >= 2 and min(hi[i][2], hi[j][2]) - max(lo[i][2], lo[j][2]) >= 2
            gap = hi[i][1] - lo[j][1]
            if over and (abs(gap) <= 1 or abs(gap - 4) <= 1) and step[a_] < step[b_]:
                bad.append((a_, b_))
    assert not bad, bad


def test_a_tree_that_runs_into_something_once_placed_is_taken_out_and_stood_on_the_next_cell(m, monkeypatch):
    """The campus's merge undid two pines by hand: their replies listed a collision 0.9 LDU deep with a site tree's
    leaves turned 30 degrees, which the cells they fill had not shown. A tree that runs into something once placed
    is taken out again in the same change and stood on the next cell with room (`ran_into`); near=0, nowhere."""
    from brickcad import scene
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    J(m.wall("Red", [[5, 4], [5, 12]], level=0, courses=7))           # where a pine's crown at [8, 8] reaches
    monkeypatch.setattr(scene.Ground, "filled_in", lambda self, level, cells: set())   # (the cells show nothing)
    pines = lambda: sum(1 for x in J(m.list_parts())["parts"] if x["part"] == "3471")
    r = J(m.tree([8, 8], "pine", near=0))
    assert "ran into" in r["error"] and [x["cell"] for x in r["ran_into"]] == [[8, 8]] and pines() == 0
    r = J(m.tree([8, 8], "pine"))
    assert "error" not in r and not r["collisions"] and pines() == 1
    assert [x["cell"] for x in r["ran_into"]] == [[8, 8], [8, 7]] and r["cell"] == [9, 8] and r["moved_from"] == [8, 8]
    assert "ran into" in r["why_moved"] and r["ran_into"][0]["parts"] and r["ran_into"][0]["depth"] > 0
    J(m.undo())                                                         # one change, taken back whole
    assert pines() == 0


def test_a_slab_goes_round_what_its_plates_would_run_into(m, monkeypatch):
    # the fair's #9: a worm hung 1.5 LDU over the studs, its gear chamber open under it - the slab filled it and
    # only check() caught it. What the cells by shape miss, the plates laid on trial find: those cells left open
    from brickcad import scene
    m.place_on_grid("3958", "2", cell=[0, 0], level=0)
    J(m.add_part("4716", "7", at=[60, -26.2, 60]))                     # its lowest point 1.5 over the stud tips
    monkeypatch.setattr(scene.Ground, "filled", lambda self, level: set())   # (as if the shape had been missed)
    monkeypatch.setattr(scene.Ground, "filled_in", lambda self, level, cells: set())
    r = J(m.slab([[0, 0], [5, 5]], color="72", level=1, layers=1))
    assert r["gone_round_what_it_ran_into"]["n"] >= 2 and not r["collisions"], r
    assert r["cells"] == 36 - r["gone_round_what_it_ran_into"]["n"]
    assert not J(m.check())["collisions"]


def test_an_arm_asked_into_the_figures_own_hat_stops_short_of_it(m):
    """A mayor waving under a top hat (arms=[160, 90]) and hands raised into long hair (arms=[120, 120]): the arm went
    into the figure's own hat, three or four tries a figure (the town square's #3, the street block's #10 - round
    32). The arm now stops at the nearest pose clear of the figure's own parts, and the reply says so."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    f = J(m.minifig(cell=[4, 4], level=0, face=180, arms=[160, 90], headgear="3878", headgear_color="Black"))
    assert f["collisions"] == [] and "arms_run_into_the_figure" not in f
    assert f["arms"]["asked"] == {"right": 160.0} and f["arms"]["right"] < 160 and f["arms"]["left"] == 90.0
    assert "own head" in f["arms"]["moved"] and "a smaller hat" in f["arms"]["moved"]
    f = J(m.minifig(cell=[8, 4], level=0, face=180, arms=[120, 120], headgear="40251"))
    assert f["collisions"] == [] and set(f["arms"]["asked"]) == {"right", "left"}
    assert 90 < f["arms"]["right"] < 120 and 90 < f["arms"]["left"] < 120
    f = J(m.minifig(cell=[12, 4], level=0, face=180, arms=[180, 0], headgear="3901"))     # clear as asked: kept
    assert f["arms"]["right"] == 180.0 and "asked" not in f["arms"]
    assert J(m.check())["ok"]


def test_a_case_in_a_hand_hangs_and_a_violin_is_held_by_its_neck(m):
    """A station's suitcase was held straight up over its traveller's head, and nothing said how to turn it in the
    hand (the station's most missed); a busker could not hold a violin, nor a reader the book 33009 (the town
    square's #4 - round 32). A thing held by a handle across it hangs by its own weight, as near straight down as
    it is clear - a long-handled case resting against the floor, as one pulled along -, and the reply says how to
    turn it further; the violin's round neck is a grip; the old book is said to have none, and the book that has
    one is named."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    f = J(m.minifig(cell=[4, 4], level=0, face=180))
    a = J(m.attach("4449", "Red", onto=[f["ids"]["hand_right"]]))
    assert a["verdict"]["joined"] == {f["ids"]["hand_right"]: {"clip": 1}} and not a["verdict"]["collisions"]
    assert a["held"]["hangs"] == "straight down from the hand, by its own weight" and "turn_joint" in a["held"]["turn_it"]
    lo, hi = m._sess().lib.flat("4449.dat").bbox()
    M = m._sess().find(a["id"]).m
    mid_y = float((M[:3, :3] @ ((lo + hi) / 2) + M[:3, 3])[1])
    assert mid_y > a["seat"]["at"][1] + 8                       # its middle under the grip (+y is down)
    f = J(m.minifig(cell=[9, 4], level=0, face=180, arms=[-30, 0]))
    c = J(m.attach("37178-f1", "Dark_Blue", onto=[f["ids"]["hand_right"]]))
    assert not c["verdict"]["collisions"] and "short of straight down" in c["held"]["hangs"]
    assert "p1" in c["held"]["hangs"] and "pulled along" in c["held"]["hangs"]
    f = J(m.minifig(cell=[14, 4], level=0, face=180))
    s_ = J(m.attach("3846", "Light_Bluish_Grey", onto=[f["ids"]["hand_right"]]))     # held at its middle: as placed
    assert "held" not in s_ and s_["verdict"]["joined"]
    f = J(m.minifig(cell=[19, 4], level=0, face=180, arms=[60, 0]))
    v = J(m.attach("69947", "Reddish_Brown", onto=[f["ids"]["hand_right"]]))
    assert v["verdict"]["joined"] == {f["ids"]["hand_right"]: {"clip": 1}} and not v["verdict"]["collisions"]
    e = J(m.attach("33009-f1", "Reddish_Brown", onto=[f["ids"]["hand_left"]]))
    assert "no connector at all" in e["error"] and "24324" in e["error"]
    assert J(m.check())["ok"]


def test_where_a_figure_fits_on_a_square_paved_all_over(m):
    """The town square's most missed: "give it a footprint or a minifig pose and an area, and get back the positions
    that are free and the poses that don't collide" - placing figures and street furniture after paving was most
    of its trial and error (94 unpave() calls - round 32). On a square paved all over the studs under the tiles are
    tried, each place saying the cells to unpave first; figure= is the pose the figure is tried in."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    J(m.paving([[0, 0], [15, 15]], colors="Light_Bluish_Grey", style="random"))
    n = len(m._sess().model(None).refs)
    r = J(m.where_it_fits("minifig", cells=[[2, 2], [9, 9]], limit=3,
                          figure={"arms": [160, 90], "headgear": "3878"}))
    assert r["level"] == 0 and r["free_studs"] == 0 and r["studs_under_tiles"] == 64 and len(r["fits"]) == 3
    assert len(m._sess().model(None).refs) == n                              # nothing placed, nothing taken off
    f0 = r["fits"][0]
    assert len(f0["unpave"]) == 2 and f0["arms"]["right"] < 160 and "then minifig(" in f0["then"]
    u = J(m.unpave(f0["unpave"], level=0))
    assert u["cells_cleared"] == 2 and u["free_studs_now"] == 2
    g = J(m.minifig(cell=f0["cell"], level=0, face=f0["face"], arms=[160, 90], headgear="3878"))
    assert g["joined"] == {"p1": {"stud": 2}} and g["collisions"] == []
    c = J(m.where_it_fits("4079", cells=[[10, 2], [15, 9]], color="Reddish_Brown", limit=1))["fits"][0]
    assert len(c["unpave"]) == 4
    J(m.unpave(c["unpave"], level=0))
    p = J(m.place_on_grid("4079", "Reddish_Brown", cell=c["cell"], level=0, turn=c["turn"]))
    assert p["verdict"]["joined"] and not p["verdict"]["collisions"]
    assert J(m.where_it_fits("minifig", cells=[[2, 2], [9, 9]], under_tiles=False)).get("error")
    # asked a level up (the tiles' tops: where a figure stands on a plate put in their place) - the level under
    # them is named
    up = J(m.where_it_fits("minifig", cells=[[2, 2], [9, 9]], level=1))
    assert up["fits"] == [] and up["studs_under_tiles_at"]["level"] == 0 and "level=0" in up["why"]
    assert J(m.check())["ok"]


def test_a_hip_roof_a_pyramid_and_a_gable_with_room_for_a_clock(m):
    """No hip or pyramid roof (the station - round 32), and the gable bricks roof() laid could not be reached to
    build a clock's Technic brick into (the town square's #7). hip=True slopes all four sides with a corner piece
    at each corner and caps its ridge with triple slopes; gable_leave leaves a box of the gable open, and `gables`
    lists each gable brick by course."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    J(m.wall("Tan", [[1, 1], [10, 6]], level=0, courses=4))
    h = J(m.roof("Red", [[1, 1], [10, 6]], level=12, hip=True, eaves=0))
    assert h["by_part"]["3045"] == 8 and h["by_part"]["3048b"] == 2 and h["collisions"] == []
    assert "triple slope at each end" in h["ridge"] and h["top_level"] == 21
    J(m.wall("Tan", [[1, 12], [6, 17]], level=0, courses=4))
    p = J(m.roof("Dark_Bluish_Grey", [[1, 12], [6, 17]], level=12, hip=True, eaves=0))
    assert p["by_part"] == {"3045": 8, "3039": 4, "3048b": 2} and "pyramid" in p["ridge"]
    d = J(m.roof("Dark_Red", [[14, 1], [23, 6]], level=12, hip=True, eaves=0, dry_run=True))
    assert "33-degree" in d["ridge"]                        # no 45-degree double slope in dark red: 33s between
    assert "no corner piece" in J(m.roof("Red", [[14, 1], [23, 6]], level=12, hip=True, pitch=18))["error"]
    # (the pitches whose corners are made in that colour, said: a tower's spire in Sand_Green, round 35)
    e = J(m.roof("Sand_Green", [[14, 1], [23, 6]], level=12, hip=True, pitch=65, dry_run=True))["error"]
    assert "78886" in e and "in Sand_Green the corners of pitch 33, 45, 75 are made" in e
    J(m.wall("Tan", [[18, 13], [27, 22]], level=0, courses=4))
    g = J(m.roof("Dark_Red", [[18, 13], [27, 22]], level=12, eaves=0, gable_color="Tan",
                 gable_leave=[{"cells": [[18, 17], [18, 18]], "levels": [15, 18]}]))
    west = {r_["level"]: r_["bricks"] for r_ in g["gables"]["i=18"]}
    east = {r_["level"]: r_["bricks"] for r_ in g["gables"]["i=27"]}
    assert sorted(west) == sorted(east) == [12, 15, 18]
    held = {tuple(c_) for b_ in west[15] for c_ in b_["cells"]}
    assert (18, 16) in held and (18, 19) in held and not held & {(18, 17), (18, 18)}       # the hole left
    assert len(east[15]) == 1 and east[15][0]["cells"] == [[27, 16], [27, 19]]
    assert all(b_["id"] in g["ids"] for rows_ in g["gables"].values() for r_ in rows_ for b_ in r_["bricks"])
    # the docstring says that shape (it said "lists each course of them - its end, level, cells and ids", and a
    # bank's builder read a list of records: round 33's D #1)
    assert '{"i=18": [{"level": 12, "bricks": [{"id", "part", "cells"}' in m.roof.__doc__
    assert set(g["gables"]) == {"i=18", "i=27"} and set(west[12][0]) == {"id", "part", "cells"}
    assert J(m.check())["ok"]


def test_a_roof_with_dormers_a_chimney_short_slopes_and_masonry_gables(m):
    """A seaside restaurant's builder re-laid 70 slopes in short lengths and the gables in masonry by hand and cut
    the chimney through; its bookshop's re-laid slopes by hand round three dormers (round 34's B #7, E #6). The
    roof lays them: longest=2 and gable_bricks="masonry", a chimney stack up through the slopes from the ground,
    dormers whose fronts stand on the roof's studs with the course behind them on a brick across their cheeks -
    and an opening of one's own, bridged by the course over it."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    J(m.wall("Tan", [[2, 2], [17, 11]], level=0, courses=6))
    r = J(m.roof("Dark_Bluish_Grey", [[2, 2], [17, 11]], level=18, eaves=1, gables=1, gable_color="Tan",
                 gable_bricks="masonry", longest=2,
                 dormers=[{"cells": [[5, 2], [8, 5]], "color": "White"}, {"cells": [[8, 8], [11, 11]], "color": "White"}],
                 chimneys=[{"cells": [[15, 8], [16, 9]], "color": "Reddish_Brown", "from": 0}],
                 openings=[{"cells": [[12, 3], [13, 4]]}]))
    assert r["collisions"] == [] and r["pieces"] == 1 and "unheld" not in r
    assert not {"3037", "3038", "3041", "3042"} & set(r["by_part"]) and r["by_part"]["98283"] > 10
    front, back = r["dormers"]
    assert (front["faces"], back["faces"]) == ("-z", "+z") and front["on"] == "the studs of course 1"
    # its front at k=2 on course 1's studs (level 21), two bricks of wall and window, the roof going on at 30
    assert front["stands_at"] == 21 and front["walls_top"] == 27 and front["roof_behind_from_level"] == 30
    assert front["cells"] == [[5, 2], [8, 5]] and back["cells"] == [[8, 8], [11, 11]]
    assert front["window"] == "60592" and front["window_id"] in r["ids"] and front["roof_behind_stands_on"]
    # glazed already: its glass is named (a terrace's designer heard "filled already" fitting a second, round 35)
    assert J(m.part_info(front["glass_id"]))["part"].startswith("60601")
    ch = r["chimneys"][0]
    assert ch["from"] == 0 and ch["top_level"] > ch["roof_there"] and "joined_to_nothing" not in ch
    assert r["openings"][0]["cells"] == [[12, 3], [13, 4]]
    # a stack started where nothing is says so; a dormer whose front is not on a row of studs is refused
    J(m.wall("Tan", [[22, 2], [31, 9]], level=0, courses=4))
    r2 = J(m.roof("Red", [[22, 2], [31, 9]], level=12, chimneys=[{"cells": [[25, 5], [26, 6]]}]))
    assert "stands on nothing" in r2["chimneys"][0]["joined_to_nothing"]
    bad = J(m.roof("Red", [[22, 2], [31, 9]], level=12, dry_run=True, pitch=33,
                   dormers=[{"cells": [[24, 4], [27, 6]]}]))              # 33-degree courses: studs on k=3, 5
    assert "row of the roof's studs" in bad["error"] and "[2, 3]" in bad["error"]
    low = J(m.roof("Red", [[22, 2], [31, 9]], level=12, dry_run=True, dormers=[{"cells": [[24, 4], [27, 6]]}]))
    assert "too low" in low["error"]                                     # its roof would stand over the ridge
    # an opening the course over it cannot reach across from either side: said
    wide = J(m.roof("Red", [[22, 2], [31, 9]], level=12, longest=1, dry_run=True,
                    openings=[{"cells": [[25, 2], [27, 3]]}]))
    assert wide["unheld"]["parts"] and "ids" not in wide["unheld"]      # (a dry run keeps no ids)
    assert all(p_["part"] == "3040b" for p_ in wide["unheld"]["parts"])   # 1 x 2 slopes over the hole's middle
    assert "slopes over an opening" in wide["unheld"]["what"]
    # hip roofs at 33 and 75 degrees: their own corner pieces
    J(m.wall("Tan", [[2, 16], [11, 23]], level=0, courses=3))
    h = J(m.roof("Red", [[2, 16], [11, 23]], level=9, hip=True, eaves=0, pitch=33))
    assert h["by_part"]["3675"] == 4 and h["pitches"] == [33, 45] and h["collisions"] == []
    J(m.wall("Tan", [[16, 16], [25, 23]], level=0, courses=3))
    mh = J(m.roof("Dark_Bluish_Grey", [[16, 16], [25, 23]], level=9, hip=True, eaves=0, pitch=[75, 45]))
    assert mh["by_part"]["3685"] == 4 and mh["pitches"][0] == 75 and mh["collisions"] == []
    assert J(m.check())["pieces"] == 2                                   # the stack on nothing, apart


def test_a_band_two_layers_deep_shows_its_longest_tiles(m):
    """A sign's course laid with depth=2 came out in short tiles - the plates under it laid first and the tiles cut
    round their joints - and the sticker on it had a face 37.5 LDU wide (the town square's #8 - round 32). The
    tiles that show are laid in as few pieces as can be; the plates under them take the staggered joints."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    J(m.wall("Tan", [[0, 4], [20, 4]], level=0, courses=8))
    r = J(m.cladding([[0, 4], [20, 4]], "-z", [18, 21], part="tile", color="White", depth=2))
    tiles = [k for k in r["by_part"] if k.split()[0] in ("4162", "2431", "6636", "63864", "3069b", "3070b")]
    assert sum(r["by_part"][k] for k in tiles) == 4 and r["by_part"]["4162 White"] == 2
    assert r["collisions"] == [] and r["pieces"] == 1
    assert J(m.check())["ok"]


def test_paving_in_the_fewest_tiles(m):
    """A museum's hall floor round its exhibits came out in 530 small tiles asked as 6 x 6 slabs, 158 at best by
    hand, and no mode kept the count down (the museum's #5 and second most missed - round 32). style="fewest"
    lays the largest tile made in the colour wherever it fits, round what stands there."""
    for i in (0, 32):
        J(m.place_on_grid("3811", "2", cell=[i, 0], level=0))
    items = [{"part": "3005", "color": "15", "cell": [i, k], "level": 0} for i in range(7, 60, 9) for k in (5, 12)]
    J(m.place_many(items))
    few = J(m.paving([[3, 1], [60, 18]], style="fewest", dry_run=True))
    rnd = J(m.paving([[3, 1], [60, 18]], dry_run=True))
    assert few["cells_paved"] == rnd["cells_paved"] == 58 * 18 - 12          # (twelve columns stand there)
    assert few["parts"] * 4 < rnd["parts"] and few["parts"] < 60
    r = J(m.paving([[3, 1], [60, 18]], style="fewest", sizes=[[2, 4], [1, 2], [1, 1]]))
    assert set(k.split()[0] for k in r["by_part"]) <= {"87079", "3069b", "3070b"} and not r["collisions"]
    assert J(m.check())["ok"]


def test_a_car_chassis_laid_as_the_sets_lay_it_drives_off(m):
    """A street block's car went out with open wheels - its 3788 a plate too low, the tyres 2 LDU into the arches
    - and a station's taxi took a dozen tries to fit (round 32). chassis() lays the running gear as official cars
    are built: the mudguards as high over the holders as the sets put them, the rims and tyres as they fit them."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    J(m.paving([[0, 0], [31, 11]], colors="Dark_Bluish_Grey", style="fewest"))
    J(m.new_submodel("old.ldr"))
    r = J(m.chassis([[0, 0], [3, 9]], kit="classic", color="Red", model="old.ldr"))
    assert r["collisions"] == [] and r["pieces"] == 1 and r["top_level"] == 4 and r["axles"] == [1, 7]
    assert r["levels"]["spine"] == [1] and r["mudguard_over_holder_ldu"] == 24 and r["tyres_bottom_y"] == 15
    assert r["by_part"]["3641 Black"] == 4 and r["by_part"]["3788 Red"] == 2 and r["by_part"]["4600 Black"] == 2
    car = J(m.add_part("old.ldr", at=[60, -8 - 15, 20]))["id"]       # (the road's top: level 1, tiles on the base)
    d = J(m.drive_out(car, toward="+x"))
    assert d["runs_into"] == [] and len(d["wheels"]) == 4 and all(w["on_at_the_start"] for w in d["wheels"])
    # the modern kit's tyres reach a level's floor: it is laid straight over the road and stands on it
    q = J(m.chassis([[10, 2], [19, 5]], level=2, kit="modern", color="Blue"))
    assert q["stands_on_level"] == 1 and q["collisions"] == [] and q["levels"]["spine"] == [3, 4]
    ids = [i for v in q["ids_by_role"].values() for i in v]
    d = J(m.drive_out(ids, toward="+x"))
    assert d["runs_into"] == [] and all(w.get("on_what") for w in d["wheels"])
    assert "4 studs wide" in J(m.chassis([[0, 20], [5, 29]]))["error"]


def test_a_bus_chassis_six_studs_wide_is_laid_as_the_official_ones_and_drives_off(m):
    """A seaside town's coach was built 6 wide on a 4-wide chassis, its body overhanging the wheels (round 34).
    kit="wide" lays it as 7641's bus and 3221's truck are: two 4488s back to back at each axle, a 50745 over each
    wheel four plates over the holders, held by the deck."""
    J(m.place_on_grid("3811", "Dark_Bluish_Grey", cell=[0, 0], level=0))
    J(m.paving([[0, 0], [31, 31]], colors="Dark_Bluish_Grey", style="fewest"))
    J(m.new_submodel("bus.ldr"))
    r = J(m.chassis([[0, 0], [5, 15]], kit="wide", color="Red", model="bus.ldr"))
    assert r["collisions"] == [] and r["pieces"] == 1 and r["axles"] == [2, 12] and r["top_level"] == 6
    assert r["levels"] == dict(holders=0, spine=[1, 2, 3], between_the_mudguards=4, mudguard_tops=5, deck=5)
    assert r["mudguard_over_holder_ldu"] == 32 and r["tyres_bottom_y"] == 22
    assert r["by_part"]["4488 Red"] == 4 and r["by_part"]["50745 Red"] == 4 and r["by_part"]["87697 Black"] == 4
    assert r["by_part"]["6014a Light_Bluish_Grey"] == 4
    bus = J(m.add_part("bus.ldr", at=[100, -8 - 22, 100]))["id"]      # (the road's top: level 1, tiles on the base)
    d = J(m.drive_out(bus, toward="+z"))
    assert d["runs_into"] == [] and len(d["wheels"]) == 4 and all(w.get("on_at_the_start") for w in d["wheels"])
    q = J(m.chassis([[20, 2], [33, 7]], kit="wide", level=3, dry_run=True))
    assert q["along"] == "x" and q["axles"] == [2, 10] and q["levels"]["deck"] == 8 and "ids" not in q
    assert "6 studs wide" in J(m.chassis([[0, 20], [3, 29]], kit="wide"))["error"]
    assert "4 rows apart" in J(m.chassis([[0, 20], [5, 29]], kit="wide", axles=[1, 4]))["error"]


def test_a_part_joined_inside_a_placed_submodel_names_the_submodel(m):
    """The campus's merge tied the concert hall to the site with plates whose `joined` was "p24822.p21531.p21535",
    and worked out by hand, from bring_in's ids_anew, that it was a part of the hall's ground floor e_floor1.ldr:
    a tool's verdict names the submodel each joined part is inside (`joined_inside`)."""
    J(m.place_on_grid("3958", "72", cell=[0, 0], level=0))
    a = J(m.place_on_grid("3001", "4", cell=[0, 0], level=1))["id"]
    sub = J(m.make_submodel([a], "floor1.ldr"))
    v = J(m.place_on_grid("3003", "1", cell=[0, 0], level=4))["verdict"]
    assert v["joined_inside"] == {"floor1.ldr": [sub["inside"][a]]} and sub["inside"][a] in v["joined"]
    assert "joined_inside" not in J(m.place_on_grid("3003", "1", cell=[4, 4], level=1))["verdict"]


def test_a_brought_blocks_footprint_is_its_parts_shapes_as_they_lie(m, tmp_path):
    """The campus's blocks A, G and H came in a row past their 32 x 32 plots ([96, -1]) and review() found nothing
    past them: bring_in took each part's box turned with it, larger than its shape for a part turned some way.
    A round plate turned 45 degrees in the base's corner reaches no further than the base."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    c_ = 0.7071068
    J(m.add_part("4073", "Red", at=[630, -8, 630], rot=[c_, 0, c_, 0, 1, 0, -c_, 0, c_]))
    J(m.save_model(str(tmp_path / "turned.mpd")))
    J(m.new_model("city"))
    r = J(m.bring_in(str(tmp_path / "turned.mpd"), cell=[0, 0]))
    assert r["footprint"] == [[0, 0], [31, 31]] and "reaches_past_its_base" not in r


def test_a_brought_block_says_what_reaches_past_its_base(m, tmp_path):
    """A city centre's block came in a row larger than its plot, with no reason given - a figure's hand 0.4 LDU
    past the edge, found by a box search on every side (round 33). Under half an LDU is no row more; what
    reaches further is named, by its id in the scene."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    J(m.add_part("3024", "Red", at=[630.4, -8, 90]))                # a plate 0.4 LDU past the base's edge
    J(m.save_model(str(tmp_path / "near.mpd")))
    b = J(m.place_on_grid("3001", "Red", cell=[30, 4], to=[33, 5], level=1))["id"]      # two studs past it
    J(m.save_model(str(tmp_path / "far.mpd")))
    J(m.new_model("city"))
    r = J(m.bring_in(str(tmp_path / "near.mpd"), cell=[0, 0]))
    assert r["footprint"] == [[0, 0], [31, 31]] and "reaches_past_its_base" not in r
    r = J(m.bring_in(str(tmp_path / "far.mpd"), cell=[0, 40]))
    assert r["footprint"] == [[0, 40], [33, 71]]
    past, add = r["reaches_past_its_base"], r.get("ids_anew", {}).get("add", 0)     # (its ids given anew)
    assert past["n"] == 1 and past["parts"] == [dict(id=f"{r['id']}.p{int(b[1:]) + add}", part="3001",
                                                     past_studs={"+x": 2.0})]


def test_a_model_from_another_file_brought_in_at_its_plot(m, tmp_path):
    """Several designers on one scene: a builder builds a block in a file of their own, and the block is brought
    into the scene at its plot with its submodels and stickers - a submodel named like one here renamed, its ids
    given anew (round 33)."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    J(m.wall("Tan", [[2, 2], [9, 7]], level=0, courses=4))
    J(m.new_submodel("floor1.ldr"))
    J(m.place_on_grid("3958", "Red", cell=[0, 0], level=0, model="floor1.ldr"))
    J(m.add_part("floor1.ldr", at=[40, -96, 40]))
    t = J(m.place_on_grid("3069b", "White", cell=[4, 1], level=0))
    J(m.sticker(t["id"], text="BAKERY", face="-z"))
    J(m.save_model(str(tmp_path / "house.mpd")))
    J(m.new_model("city"))
    for i in (0, 32, 64):
        J(m.place_on_grid("3811", "72", cell=[i, 32], level=0))
    J(m.new_submodel("floor1.ldr"))
    J(m.place_on_grid("3031", "Blue", cell=[0, 0], level=0, model="floor1.ldr"))
    J(m.add_part("floor1.ldr", at=[0, -40, 700]))
    r = J(m.bring_in(str(tmp_path / "house.mpd"), cell=[32, 0], turn=90, name="bakery"))
    assert r["brought"] == "bakery.ldr" and r["footprint"] == [[32, 0], [63, 31]] and r["parts"] == 19
    assert r["renamed"] == {"floor1.ldr": "bakery-floor1.ldr"} and r["submodels"] == ["bakery-floor1.ldr"]
    assert len(r["stickers"]) == 1 and r["collisions"] == []
    r2 = J(m.bring_in(str(tmp_path / "house.mpd"), cell=[64, 0]))
    assert r2["brought"] == "house.ldr" and r2["footprint"] == [[64, 0], [95, 31]]
    s = m._sess()
    ids = [x.id for mdl in s.models.values() for x in mdl.refs]
    assert len(ids) == len(set(ids))                       # (no id of the scene given twice)
    clash = J(m.bring_in(str(tmp_path / "house.mpd"), cell=[40, 0]))
    assert clash["collisions"]                             # (the plot is taken: said, not hidden)
    J(m.undo())
    assert "house-2.ldr" not in {x.name for x in s.models[s.main].refs}
    before = sorted(x["id"] for x in J(m.list_parts(model="bakery.ldr"))["parts"])
    J(m.save_model(str(tmp_path / "city.mpd")))
    text = (tmp_path / "city.mpd").read_text()
    assert text.count("0 FILE sticker-") == 1 and "0 FILE bakery-floor1.ldr" in text
    J(m.open_model(str(tmp_path / "city.mpd")))
    assert sorted(x["id"] for x in J(m.list_parts(model="bakery.ldr"))["parts"]) == before


def test_a_crane_brought_in_keeps_its_hoist_line_and_its_ids_by_one_offset(m, tmp_path):
    """A harbour's crane, built in a file of its own with its hoist line noted, was brought into the scene: the
    line stayed in the crane's submodel, so the scene's mechanism() had no string and its hook block counted as a
    loose piece; and the reply gave only how many ids were given anew - the designer worked out where the crank
    and the drum had gone (round 33). The strings come into the scene by their ids there, and each id of the
    file is moved on by the same number."""
    from pathlib import Path
    fix = Path(__file__).parent / "fixtures" / "winch.ldr"
    J(m.open_model(str(fix)))
    J(m.add_string("hoist", "p3", "p8", over=["p6"]))
    J(m.save_model(str(tmp_path / "winch.mpd")))
    J(m.new_model("yard"))
    J(m.place_on_grid("3811", "2", cell=[40, 40], level=0))
    r = J(m.bring_in(str(tmp_path / "winch.mpd")))
    add, rid = r["ids_anew"]["add"], r["id"]
    assert r["strings"]["names"] == ["hoist"] and f"{rid}.p{1 + add}" in r["ids_anew"]["what"]
    mech = J(m.mechanism())
    st, = mech["strings"]
    assert st["wound_on"] == f"{rid}.p{3 + add}" and st["runs_over"] == [f"{rid}.p{6 + add}"]
    c = J(m.check())
    assert c["on_strings"] == [{"string": "hoist", "parts": [f"{rid}.p{8 + add}"]}] and c["isolated"] == ["p1"]   # (the yard's plate alone)
    d = J(m.drive(f"{rid}.p{2 + add}", by=360))
    assert d["reached"] and abs(d["strings"][0]["load_rises_ldu"] - 62.8) < 0.5
    assert "hoist" in m._sess().models[r["brought"]].strings          # (the brought model keeps its own)


def test_a_close_up_draws_what_stands_in_front_whole_and_names_it(m):
    """A close-up of one building of a town square (render_model(frame=)) cut its neighbours through where they came
    nearer the camera than half the building's size (round 32): what stands in front is drawn whole, and named,
    and hide= them gives the clear look."""
    from PIL import Image
    J(m.place_on_grid("3811", "Dark_Bluish_Grey", cell=[0, 0], level=0))          # the ground: never "in front"
    back = J(m.place_on_grid("3005", "Blue", cell=[16, 30], level=0))["id"]
    wall = [J(m.place_on_grid("3008", "Red", cell=[12, 4], to=[19, 4], level=lv))["id"] for lv in (0, 3, 6)]

    def share(path, rgb):
        a = np.asarray(Image.open(path).convert("RGB")).astype(int)
        return float((np.abs(a - np.array(rgb)).sum(2) < 120).mean())
    r = J(m.render_model(lat=0, lon=0, frame=[back], width=200, height=150, name="close"))
    # (the top course stands over it, clear of its outline in a picture from the side: not in front)
    fr_ = {x["id"]: x for x in r["in_front"]}
    assert set(fr_) == set(wall[:2]) and all(x["what"] == "3008" for x in fr_.values())
    assert fr_[wall[0]]["covers"] > 0.5 and r["in_front"][0]["id"] == wall[0] and wall[0] in r["in_front_says"]
    assert share(r["picture"], (180, 0, 0)) > 0.3          # the wall drawn (it stood behind the camera's planes)
    r2 = J(m.render_model(lat=0, lon=0, frame=[back], hide=wall[:2], width=200, height=150, name="clear"))
    assert "in_front" not in r2 and share(r2["picture"], (0, 85, 191)) > 0.2
    # from behind, nothing is in front of it
    assert "in_front" not in J(m.render_model(lat=20, lon=180, frame=[back], width=200, height=150))


def test_each_panel_of_views_leaves_out_its_own(m):
    """views= took one hide= for all its panels, so a city centre's merger drew the street with its storeys off
    picture by picture (round 33's #6): a panel can leave out parts of its own, and come nearer."""
    from PIL import Image
    J(m.place_on_grid("3001", "Red", cell=[0, 0], level=0))
    top = J(m.place_on_grid("3001", "Blue", cell=[0, 0], level=3))["id"]
    r = J(m.render_model(views=[[30, 45], [30, 45, {"hide": [top]}], {"lat": 30, "lon": 45, "zoom": 2}],
                         width=300, height=200, name="panels"))
    assert r["views"] == [[30.0, 45.0], [30.0, 45.0, {"hide": [top]}], [30.0, 45.0, {"zoom": 2.0}]]
    a = np.asarray(Image.open(r["picture"]).convert("RGB")).astype(int)

    def blue(x0):                                                    # the panels: 300 wide, edge to edge, two a row
        q = a[20:220, x0:x0 + 300]
        return int(((q[..., 2] > 120) & (q[..., 0] < 60) & (q[..., 1] < 110)).sum())
    assert blue(0) > 200 and blue(300) == 0
    q3 = a[240:440, 0:300]                                           # (the third, nearer: more of the brick)
    assert ((q3[..., 2] > 120) & (q3[..., 0] < 60)).sum() > 2 * blue(0)
    assert "error" in J(m.render_model(views=[[30, 45, {"hide": [{"id": top}]}]]))
    assert "error" in J(m.render_model(views=[[30, 45, {"hides": [top]}]]))


def test_lines_that_crowd_are_faded_and_a_white_fluted_column_stays_white(m):
    """A white fluted column 92947 was drawn all but black at a building's scale - 730 edge lines on a 2 x 2 round
    brick, its flutes a pixel apart - and a designer built a bank's colonnade of plain round bricks instead (round
    33). Edge lines are faded where they crowd: from far off the fluted column is about as light as a plain one,
    close up its flutes show as before, a lone line is drawn as it was, and a part in front still hides the lines
    of one behind it."""
    from brickcad.document import Instance
    from brickcad.render import View, _uncrowded
    from brickcad.session import _renderer
    s = m._sess()
    scope, r = s.doc().scope, _renderer(s)

    def drawn(parts, half, view=View(20, 0), edges=True):
        ins = [Instance(s._part_name(p), s._color(c), np.array(M, float), (), 0, 0, False, "part") for p, c, M in parts]
        box = np.array([[-half, -24 - half / 2, -half], [half, 24 + half / 2, half]], float)
        return np.asarray(r.render(ins, scope, None, size=(400, 300), view=view, bbox=box, edges=edges,
                                   background=(0, 0, 1)).convert("RGB"), float)

    def light(a):                                                  # how light the part's pixels are, on blue
        part = ~((a[..., 2] > 200) & (a[..., 0] < 70) & (a[..., 1] < 70))
        return float(a[part].mean())
    eye = np.eye(4)
    # as light beside a plain round brick 3941 from far off as close up (it was 0.58 of the plain one's far off,
    # 0.86 close up)
    far, near_ = ({p: light(drawn([(p, "White", eye)], h)) for p in ("92947", "3941")} for h in (320, 80))
    assert far["92947"] / far["3941"] > near_["92947"] / near_["3941"] - 0.06
    # close up the flutes are drawn as they were: their lines darken 3.7 % of the picture by more than 60
    near, bare = drawn([("92947", "White", eye)], 24), drawn([("92947", "White", eye)], 24, edges=False)
    assert ((bare.mean(2) - near.mean(2)) > 60).mean() > 0.033
    # a lone line is drawn as it was; lines a pixel apart are faded to cover no more than 0.4 of their square
    px = np.zeros((40, 40, 4), np.uint8)
    px[20, 5:35] = (51, 51, 51, 255)
    assert (_uncrowded(px) == px).all()
    px[10:30:2, 5:35] = (51, 51, 51, 255)
    a_ = _uncrowded(px)[12:28, 10:30, 3].astype(float) / 255
    assert a_.mean() < 0.45 and a_.max() < 0.75
    # a red 2 x 2 brick in front of a blue 2 x 4: none of the blue's lines over the red's face
    back = np.eye(4)
    front = np.eye(4); front[2, 3] = -60.0
    a = drawn([("3001", "Blue", back), ("3003", "Red", front)], 60, view=View(0, 0))
    red = (a[..., 0] > 100) & (a[..., 1] < 60) & (a[..., 2] < 60)
    _, cols = np.nonzero(red)
    rows = np.nonzero(red.sum(1) > 0.9 * (cols.max() - cols.min()))[0]          # (its face, below the studs)
    assert red.sum() > 2000 and len(rows) > 40
    face = a[rows.min() + 4:rows.max() - 3, cols.min() + 4:cols.max() - 3]
    assert (face[..., 0] > 100).all()     # (the blue's lines drawn through it: 3.7 % of it dark)


def test_a_coupled_train_lifts_off_as_one(m):
    """lift_off([loco, coach1, coach2]) could only lift each vehicle by itself, each held by its coupling to the
    next (round 32's station): a section given as a list is lifted as one."""
    J(m.place_on_grid("3811", "Dark_Bluish_Grey", cell=[0, 0], level=0))
    for name, i0 in (("car1.ldr", 2), ("car2.ldr", 6)):
        m.new_submodel(name)
        J(m.place_on_grid("3020", "Red", cell=[i0, 2], to=[i0 + 3, 3], level=0, model=name))
    # car2's coupling: a 1 x 2 plate over car1's last stud and its own first
    J(m.place_on_grid("3023", "Black", cell=[5, 2], to=[6, 2], level=1, model="car2.ldr"))
    for name in ("car1.ldr", "car2.ldr"):
        J(m.add_part(name, "16", at=[0, 0, 0]))
    alone = J(m.lift_off(["car1.ldr"]))["sections"][0]
    assert not alone["comes_off_up"]
    r = J(m.lift_off([["car1.ldr", "car2.ldr"]]))
    sec = r["sections"][0]
    assert r["all_lift_off"] and sec["comes_off_up"] and sec["pieces_by_itself"] == 1
    assert sec["name"] == ["car1.ldr", "car2.ldr"] and sec["held_below_by"] == {"stud": 16}
    # one by one, top first, the coupled one first: as before
    assert J(m.lift_off(["car2.ldr", "car1.ldr"]))["all_lift_off"]


def test_part_info_says_what_sits_at_the_middle_of_a_round_plate(m):
    """The museum put a part on a 4032's middle for a stud and found an axle hole there only after placing it:
    part_info said the axle hole for its bottom alone (the box's top is its studs' tops). A hole that opens on the
    face its studs stand on is said for that side, and one of a kind at the middle says so."""
    side = J(m.part_info("4032"))["connectors_by_side"]
    assert side["top (-y)"] == "4 studs, 1 axle hole (in the middle)"
    # a hole that runs up into a hollow stud does not open on top; a 1 x 1 part's all is in its middle, unsaid
    assert J(m.part_info("4073"))["connectors_by_side"]["top (-y)"] == "1 pin"
    assert J(m.part_info("3005"))["connectors_by_side"]["top (-y)"] == "1 stud"
    assert J(m.part_info("3794b"))["connectors_by_side"]["top (-y)"].startswith("1 stud (in the middle)")
    near = J(m.connectors("4032", near=[0, 0, 0]))["connectors"][0]
    assert near["what"] == "axle hole"


def test_a_tyre_into_a_low_mudguard_is_told_the_spacer_plate(m):
    """attach("3641", onto=[rim]) under a mudguard one plate too low said "slide the rim out along its axle": a
    station's designer found the spacer plate by trial (round 32). The tyre is told the arch's height as the sets
    have it and the plate that lifts it, as check() tells a tyre placed there."""
    import numpy as np
    J(m.chassis(cells=[[4, 4], [7, 11]], level=1))
    s = m._sess()
    by = {}
    for r in s.models[s.main].refs:
        by.setdefault(r.name.removesuffix(".dat"), []).append(r.id)
    for k in ("3034", "3710", "3020", "3022"):                 # the spine and the deck out: the mudguards a plate down
        for i in by.get(k, []):
            m.remove_part(i)
    for g in by["3788"]:
        J(m.move_part(g, by=[0, 8, 0]))
    tyre = by["3641"][0]
    at_ = np.asarray(s.find(tyre).m, float)[:3, 3]
    rim = next(r for r in by["4624"] if np.linalg.norm(np.asarray(s.find(r).m, float)[:3, 3] - at_) < 12)
    m.remove_part(tyre)
    why = J(m.attach("3641", "Black", onto=[rim]))["why"]
    assert "runs into the arch of" in why and "raise it 8 LDU: a plate under it as a spacer" in why
    assert "slide the rim out" not in why
    rows = [c for c in J(m.check())["collisions"] if "3641.dat" in c["parts"]]
    assert rows and all("a plate under it as a spacer" in c["why"] for c in rows)


def test_a_figures_pose_trials_ask_the_parts_near_it_the_same_as_verdict(m):
    """minifig() tries its arms at one angle after another, each a question to verdict() - on an 8,600-part
    square a check of the whole model's joints each time: 1.5 to 4 s a figure (round 33). Asked of the parts near
    the figure alone (session.near_asker), the answers are verdict()'s own: what the parts join and run into."""
    J(m.place_on_grid("3811", "Dark_Bluish_Grey", cell=[0, 0], level=0))
    J(m.wall("Red", cells=[[0, 6], [15, 6]], level=0, courses=6))
    for i in range(0, 16, 4):
        J(m.place_on_grid("3005", "Blue", cell=[i, 3], level=0))
    f = J(m.minifig(cell=[6, 5], level=0, face=0, arms=[90, 150], headgear="3878"))
    s = m._sess()
    ids = list(f["ids"].values())
    ask = s.near_asker(ids)
    pair = lambda c: (min(c["a"], c["b"]), max(c["a"], c["b"]))
    for sub in (ids, [f["ids"]["arm_right"], f["ids"]["hand_right"]], [f["ids"]["headgear"]],
                [f["ids"]["arm_left"], f["ids"]["hand_left"]]):
        a, v = ask(sub), s.verdict(sub)
        assert a["joined"] == v["joined"]
        assert sorted(map(pair, a["collisions"])) == sorted(map(pair, v["collisions"]))
        assert sorted((pair(c), c["depth"], c["at"]) for c in a["collisions"]) == \
            sorted((pair(c), c["depth"], c["at"]) for c in v["collisions"])
    # an arm swung into the wall: both see it
    ref = s.find(f["ids"]["arm_right"])
    M0 = ref.m.copy()
    ref.m[:3, 3] += [0.0, 0.0, 12.0]
    s._doc_cache = None
    sub = [f["ids"]["arm_right"], f["ids"]["hand_right"]]
    a, v = ask(sub), s.verdict(sub)
    assert sorted(map(pair, a["collisions"])) == sorted(map(pair, v["collisions"]))
    ref.m = M0
    s._doc_cache = None
    assert s.near_asker([f["ids"]["torso"], "p1"]) is not None


def test_a_part_that_reaches_back_past_its_base_is_told_where_it_goes_in_clear(m):
    """A tram's wheel holders (2878c01, turned: its wheels reach a row past its base on both sides) asked for at
    the edge row of a 6-wide train base reached a row past it and into the base's rim; `base_is` said how the
    cell is read, and nothing said where it does go - its designer gave the train base up for a plate (round 33).
    `clear_by_its_cells`: with the whole part from the cell asked, where it goes in clear and what holds it."""
    J(m.place_on_grid("6584", "Black", cell=[0, 0], to=[23, 5], level=3))
    r = J(m.place_on_grid("2878c01", "Black", cell=[1, 0], level=0, turn=90))
    assert r["verdict"]["collisions"] and "base_is" in r
    c = r["clear_by_its_cells"]
    assert c["cell"] == [1, 1] and c["covers"] == [[1, 0], [3, 5]] and c["joins"] == {"p1": {"stud": 6}}
    assert "undo()" in c["what"]
    J(m.undo())
    d = J(m.place_on_grid("2878c01", "Black", cell=[16, 0], level=0, turn=90, dry_run=True))
    assert d["would"]["collide_with"] and d["clear_by_its_cells"]["cell"] == [16, 1] and "undo()" not in d["clear_by_its_cells"]["what"]
    ok = J(m.place_on_grid("2878c01", "Black", cell=c["covers"][0], to=c["covers"][1], level=0))
    assert ok["verdict"]["ok"] and "clear_by_its_cells" not in ok


def test_round_corner_tiles_and_plates_take_face_as_the_round_bricks_do(m):
    """A fountain's rim: four 27507 tiles put with face= on its four 48092 bricks were all laid turned the same
    way - the tile's round side was not found (its curved side too low for the search that finds a brick's), face=
    was not used and nothing said so - and ran 4 LDU into the column in the middle; its designer took the tile for
    a solid quarter (round 33's city centre). A flat part's round side is read from its outline."""
    ring = [([56, 12], "+x-z"), ([52, 12], "-x-z"), ([56, 16], "+x+z"), ([52, 16], "-x+z")]
    bricks = [J(m.place_on_grid("48092", "71", cell=c, to=[c[0] + 3, c[1] + 3], level=1, face=f))["id"] for c, f in ring]
    for (c, f), b in zip(ring, bricks):
        t = J(m.place_on_grid("27507", "71", cell=c, to=[c[0] + 3, c[1] + 3], level=4, face=f))
        assert t["faces"]["round_side"] == f and t["verdict"]["joined"] == {b: {"stud": 3}} and not t["verdict"]["collisions"]
    col = J(m.place_on_grid("3941", "71", cell=[55, 15], to=[56, 16], level=4))
    assert col["verdict"]["collisions"] == []
    for part, cell, to, want in (("25269", [0, 0], None, "+x-z"), ("27925", [2, 0], [3, 1], "+x-z"),
                                 ("30565", [4, 0], [7, 3], "+x-z"), ("22888", [8, 0], None, "-z")):
        kw = dict(to=to) if to else {}
        r = J(m.place_on_grid(part, "71", cell=cell, level=0, dry_run=True, **kw))
        assert r["faces"]["round_side"] == want, (part, r.get("faces"))
    for part in ("3022", "4032", "3958"):                                   # (square or wholly round: none)
        assert "round_side" not in (J(m.place_on_grid(part, "71", cell=[20, 20], level=0, dry_run=True)).get("faces") or {})
    r = J(m.place_on_grid("25269", "71", cell=[0, 4], level=0, face="-x+z"))
    assert r["faces"]["round_side"] == "-x+z" and "face_note" not in r


def test_a_block_brought_in_keeps_what_it_meant_to_lie_loose(m, tmp_path):
    """A seaside town's merge brought in the lifeguard station, whose builder had marked its fire engine and
    trailer as meant to lie loose: in the scene they were loose pieces again, and check() listed each by all its
    parts' ids - with loose_on_purpose() of the town, an 80 KB reply (round 34). A block's marks hold in the scene
    by their dotted ids, and a loose submodel inside a placed one goes by its own dotted id."""
    m.new_model("blockA")
    J(m.place_on_grid("3958", "Light_Bluish_Grey", cell=[0, 0], to=[5, 5], level=0))
    J(m.wall("Tan", [[0, 4], [5, 4]], level=1, courses=3))
    J(m.new_submodel("car.ldr"))
    for lv in (0, 1, 2):
        J(m.place_on_grid("3020", "Red", cell=[0, 0], to=[1, 3], level=lv, model="car.ldr"))
    car = J(m.add_part("car.ldr", at=[40, -24, 0]))["id"]                    # (standing off the base: loose)
    assert J(m.check())["pieces"] == 2
    assert J(m.loose_on_purpose([car], why="a parked car"))["pieces"] == 1
    J(m.save_model(str(tmp_path / "blockA.mpd")))
    m.new_model("site")
    J(m.place_on_grid("3811", "Dark_Bluish_Grey", cell=[0, 0], level=0))
    b = J(m.bring_in(str(tmp_path / "blockA.mpd"), cell=[2, 2], level=0))
    car_here = f"{b['id']}.p{int(car[1:]) + b['ids_anew']['add']}"
    c = J(m.check())
    assert c["pieces"] == 1 and c["loose_on_purpose"] == [dict(parts=[car_here], n=1, why="a parked car")]
    assert not J(m.review())["must_fix"]
    s_ = m._sess()
    s_.models[s_._model_name("blocka.ldr")].loose_ok.clear()
    assert J(m.check())["loose"] == [[car_here]]                     # (by its id, not its three plates' ids)


def test_a_plot_kept_for_a_block_says_what_is_put_into_it(m, tmp_path):
    """A city centre's site planner laid the street, the square and its furniture round four plots kept for four
    builders, and checked after each stage with list_parts(box=) that nothing reached into a plot - what it missed
    most was a way to keep the plots so that it is told at once (round 33). reserve() keeps them: a call whose new
    parts reach into one says so first; a block brought in within its own plot is what it is kept for."""
    m.new_model("blockA")
    J(m.place_on_grid("3958", "Red", cell=[0, 0], to=[5, 5], level=0))
    J(m.place_on_grid("3001", "White", cell=[1, 1], to=[2, 4], level=1))
    J(m.save_model(str(tmp_path / "blockA.mpd")))
    m.new_model("site")
    J(m.place_on_grid("3811", "Dark_Bluish_Grey", cell=[0, 0], level=0))
    assert J(m.reserve()) == {"reserved": []}
    J(m.reserve(cells=[[2, 2], [7, 7]], name="A"))
    r = J(m.reserve(cells=[[17, 7], [12, 2]], name="B"))
    assert [x["cells"] for x in r["reserved"]] == [[[2, 2], [7, 7]], [[12, 2], [17, 7]]]
    r = J(m.place_on_grid("3005", "Red", cell=[4, 4], level=1))
    assert list(r)[0] == "into_reserved" and r["into_reserved"]["areas"] == {"A": {"parts": [r["id"]], "cells": [[2, 2], [7, 7]]}}
    for part, cell, to in (("3005", [9, 4], None), ("3010", [8, 2], [8, 5]), ("3009", [6, 1], [11, 1])):
        got = J(m.place_on_grid(part, "Red", cell=cell, level=1, **({"to": to} if to else {})))   # (beside a plot)
        assert "error" not in got and "into_reserved" not in got
    b = J(m.bring_in(str(tmp_path / "blockA.mpd"), cell=[2, 2], level=1))
    assert b["fills_reserved"] == {"area": "A", "cells": [[2, 2], [7, 7]]} and "into_reserved" not in b
    b2 = J(m.bring_in(str(tmp_path / "blockA.mpd"), cell=[10, 2], level=1))            # (half on plot B)
    assert list(b2["into_reserved"]["areas"]) == ["B"] and "fills_reserved" not in b2
    J(m.undo())
    p = J(m.place_many([{"part": "3005", "color": "Red", "cell": [13, 3], "level": 1},
                        {"part": "3005", "color": "Red", "cell": [20, 3], "level": 1}]))
    assert list(p["into_reserved"]["areas"]) == ["B"] and len(p["into_reserved"]["areas"]["B"]["parts"]) == 1
    J(m.save_model(str(tmp_path / "site.mpd")))
    assert "0 !BRICKCAD RESERVE B 12 2 17 7" in (tmp_path / "site.mpd").read_text()
    J(m.open_model(str(tmp_path / "site.mpd")))
    assert [x["name"] for x in J(m.reserve())["reserved"]] == ["A", "B"]
    J(m.reserve(name="B", free=True))
    assert "into_reserved" not in J(m.place_on_grid("3005", "Red", cell=[16, 5], level=1))
    J(m.undo()), J(m.undo())
    assert [x["name"] for x in J(m.reserve())["reserved"]] == ["A", "B"]                  # (undo keeps it back)
    assert "error" in J(m.reserve(name="C", free=True)) and "error" in J(m.reserve(cells=[[1, 1]], name="D"))


def test_a_row_kept_bare_between_two_levels_says_what_reaches_over_it(m, tmp_path):
    """An inn's builder was to keep the pavement row before its plot bare up to the canopies (level 24): the
    crowns of two trees set down behind it reached over the row, and no call said so - plan() found them after
    (round 34's seaside town). reserve(cells, name, levels=[L0, L1]) keeps an area between two levels only: what
    reaches into it is said by the call that puts it in, in a storey too; the tiles under it and a canopy over it
    are not."""
    J(m.place_on_grid("3811", "Light_Bluish_Grey", cell=[0, 0], level=0))
    r = J(m.reserve([[0, 0], [15, 0]], name="pavement", levels=[24, 1]))
    assert r["kept"] == "pavement" and r["levels"] == [1, 24] and r["reserved"][0]["levels"] == [1, 24]
    assert "into_reserved" not in J(m.place_on_grid("3069b", "Light_Bluish_Grey", cell=[0, 0], to=[15, 0], level=0))
    b = J(m.place_on_grid("3005", "Red", cell=[6, 0], level=1))
    assert list(b)[0] == "into_reserved"
    assert b["into_reserved"]["areas"] == {"pavement": {"parts": [b["id"]], "cells": [[0, 0], [15, 0]], "levels": [1, 24]}}
    assert "into_reserved" not in J(m.place_on_grid("3005", "Red", cell=[6, 1], level=0))          # (beside it)
    t = J(m.tree([5, 3], "pine"))                                                                   # (its crown)
    assert list(t)[0] == "into_reserved" and "error" not in t
    assert "into_reserved" not in J(m.place_on_grid("3020", "Dark_Red", cell=[8, 0], to=[9, 3], level=24))  # (a canopy)
    J(m.new_submodel("f1.ldr"))
    placed = J(m.add_part("f1.ldr", at=[0, 0, 0]))["id"]
    st = J(m.place_on_grid("3005", "Blue", cell=[12, 0], level=5, model="f1.ldr"))
    assert st["into_reserved"]["areas"]["pavement"]["parts"] == [f"{placed}.{st['id']}"]
    assert J(m.reserve())["reserved"][0]["placed_in_it"] == 3                       # (the brick, the tree, the storey)
    path = tmp_path / "inn.mpd"
    J(m.save_model(str(path)))
    assert "0 !BRICKCAD RESERVE pavement 0 0 15 0 1 24" in path.read_text()
    J(m.open_model(str(path)))
    assert J(m.reserve())["reserved"][0]["levels"] == [1, 24]
    assert "error" in J(m.reserve([[0, 1], [3, 1]], name="x", levels=[4, 4]))


def test_a_plans_rules_go_into_each_builders_model_and_are_checked_again_at_the_merge(m, tmp_path):
    """A seaside town's planner wrote its shared rules - row k 96 bare up to the canopies, projections over the
    pavement only above level 24 - into plots.json: each builder kept its own or measured by hand, review() held
    none, and a figure's arms in one block reached over the bare row unseen by all (round 34; found by this
    round's probe of its blocks). The planner keeps them in the site with their words; a builder takes them, with
    its plot, in one call; every call says what breaks one, review() lists it, and bring_in says it again."""
    J(m.reserve([[0, 4], [31, 35]], name="A"))
    J(m.reserve([[32, 4], [63, 35]], name="B"))
    r = J(m.reserve([[0, 4], [63, 4]], name="kerb_row", levels=[0, 24], why="row k 4 stays bare up to the canopies"))
    assert r["levels"] == [0, 24] and r["why"] == "row k 4 stays bare up to the canopies"
    assert J(m.reserve([[32, 4], [63, 35]], name="B_height", levels=[30], why="block B no higher than level 30"))["levels"] == [30, 999]
    site = tmp_path / "site.mpd"
    J(m.save_model(str(site)))
    assert "0 !BRICKCAD RESERVE_WHY kerb_row row k 4 stays bare up to the canopies" in site.read_text()
    # builder A: its plot and the rules over it, not B's height limit
    m.new_model("block_A")
    t = J(m.reserve(plan=str(site), name="A"))
    assert t["plot"] == [[0, 4], [31, 35]] and [x["name"] for x in t["rules"]] == ["kerb_row"]
    assert t["rules"][0]["why"] == "row k 4 stays bare up to the canopies" and t["not_over_this_plot"] == ["B_height"]
    assert J(m.reserve(mine=True))["plot"] == [[0, 4], [31, 35]]
    assert "into_reserved" not in J(m.place_on_grid("3811", "Light_Bluish_Grey", cell=[0, 4], level=0))  # (its studs)
    b = J(m.place_on_grid("3005", "Red", cell=[3, 4], level=0))
    assert list(b)[0] == "into_reserved"
    assert b["into_reserved"]["areas"]["kerb_row"]["why"] == "row k 4 stays bare up to the canopies"
    assert "into_reserved" not in J(m.place_on_grid("3005", "Red", cell=[3, 5], level=0))            # (beside it)
    assert "into_reserved" not in J(m.place_on_grid("3020", "Dark_Red", cell=[8, 4], to=[9, 7], level=24))  # (a canopy)
    rv = J(m.review())
    br = next(x for x in rv["must_fix"] if "break a rule" in x["what"])
    assert br["areas"][0]["name"] == "kerb_row" and [p["id"] for p in br["areas"][0]["parts"]] == [b["id"]]
    assert br["areas"][0]["why"] == "row k 4 stays bare up to the canopies"
    J(m.save_model(str(tmp_path / "block_A.mpd")))
    # builder B: the height limit too - a course whose top is level 30 keeps it, studs and all
    m.new_model("block_B")
    assert [x["name"] for x in J(m.reserve(plan=str(site), name="B"))["rules"]] == ["kerb_row", "B_height"]
    assert "into_reserved" not in J(m.place_on_grid("3001", "Blue", cell=[40, 10], level=27))
    hi = J(m.place_on_grid("3001", "Blue", cell=[40, 10], level=30))
    assert list(hi["into_reserved"]["areas"]) == ["B_height"]
    assert "error" in J(m.reserve(plan=str(site), name="C")) and "A, B" in J(m.reserve(plan=str(site), name="C"))["error"]
    assert "error" in J(m.reserve(plan=str(site), name="B", cells=[[0, 0], [1, 1]]))
    # the merge: block A fills its plot, and the rule it breaks is said beside it - by its brick
    J(m.open_model(str(site)))
    g = J(m.bring_in(str(tmp_path / "block_A.mpd")))
    assert g["fills_reserved"]["area"] == "A" and list(g["into_reserved"]["areas"]) == ["kerb_row"]
    assert g["into_reserved"]["areas"]["kerb_row"]["parts_in_it"] == [f"{g['id']}.{b['id']}"]
    lamp = J(m.place_on_grid("3005", "Black", cell=[40, 20], level=0))
    rv = J(m.review())
    br = next(x for x in rv["must_fix"] if "break a rule" in x["what"])
    assert [p["id"] for p in br["areas"][0]["parts"]] == [f"{g['id']}.{b['id']}"]
    pl = next(x for x in rv["look_at"] if "kept for a block" in x["what"])
    assert [(a["name"], [p["id"] for p in a["parts"]]) for a in pl["areas"]] == [("B", [lamp["id"]])]   # (A is filled)


def test_a_figure_and_a_tree_say_the_room_they_take_and_a_dry_run_is_held_to_the_plan(m):
    """A seaside inn's designer missed most a preview of the cells and LDU a part, a figure (arms, hands), a plant
    or a tree takes at a cell, checked against the plot's rules before placing: a clerk's hand went 2 LDU into the
    wall beside it, two crowns over a row kept bare (round 34). minifig() and tree() say what they take
    (`takes`: cells, levels, box, how far past their own cells), and a dry run is held to the plot and the
    areas kept by the room it would take - a plant's leaves, a crown - not by the stud it stands on."""
    J(m.place_on_grid("3811", "Tan", cell=[0, 0], level=0))
    J(m.reserve([[0, 0], [31, 31]], mine=True))
    J(m.reserve([[0, 0], [31, 0]], name="kerb_row", levels=[0, 24], why="row k 0 stays bare"))
    n = len(m._sess().model(None).refs)
    t = J(m.tree([6, 2], "round", near=0, dry_run=True))
    assert list(t)[0] == "into_reserved" and t["into_reserved"]["areas"]["kerb_row"]["why"] == "row k 0 stays bare"
    assert t["takes"]["cells"][0][1] == 0 and t["takes"]["levels"][0] == 0.0 and t["takes"]["levels"][1] > 15
    assert t["takes"]["reaches_past_its_cells"]["-z"] > 20                    # (its crown, from its stud's cell)
    e = J(m.tree([30, 15], "round", near=0, dry_run=True))
    assert e["past_the_plot"]["cells"][0]["past_studs"] == {"+x": 1.0} and "into_reserved" not in e
    assert len(m._sess().model(None).refs) == n                                # (dry runs: nothing placed)
    p = J(m.place_on_grid("32607", "Green", cell=[3, 1], level=0, dry_run=True))
    assert p["covers"] == [[3, 0], [4, 1]] and "kerb_row" in p["into_reserved"]["areas"]   # (its leaves)
    assert "into_reserved" not in J(m.place_on_grid("3005", "Red", cell=[3, 1], level=0, dry_run=True))
    f = J(m.minifig(cell=[15, 15], level=0, face=90))
    assert f["feet_on"] == [[15, 15], [15, 16]] and f["takes"]["cells"] == [[14, 14], [16, 17]]
    past = f["takes"]["reaches_past_its_cells"]
    assert 10 < past["-z"] < 13 and 10 < past["+z"] < 13 and 12 < f["takes"]["levels"][1] < 14   # (its hands, its hair)
    pt = J(m.tree([20, 20], "small"))
    assert pt["takes"]["cells"][0][0] <= 20 <= pt["takes"]["cells"][1][0] and "dry_run" not in pt


def test_attach_onto_the_stud_or_hole_over_a_cell(m):
    """A post office's designer put lamps under a slab by slide_to= - where the part's origin goes - and got
    studs 40 to 140 LDU away, one over a wall top in the storey below; what it missed most was a way to put a part
    on a chosen stud of a target by its place (round 34). cell=[i, k] (and level=) takes the onto= parts' studs and
    holes over that cell, as seats() lists them and attach() places."""
    J(m.place_on_grid("3811", "Tan", cell=[0, 0], level=0))
    J(m.place_on_grid("2453", "White", cell=[10, 5], level=0))                            # (a pillar)
    slab = J(m.place_on_grid("3958", "Light_Bluish_Grey", cell=[10, 5], level=15))["id"]
    under = J(m.attach("4073", "Black", onto=[slab], cell=[13, 8], level=15))
    assert under["at"] == [270.0, -120.0, 170.0] and slab in under["verdict"]["joined"]   # (hanging under its hole)
    on = J(m.attach("4073", "Red", onto=[slab], cell=[13, 8], level=16))
    assert on["at"][0] == 270.0 and on["at"][2] == 170.0 and on["at"][1] < -128           # (on its stud)
    rows = J(m.seats("4073", onto=[slab], cell=[11, 6]))["seats"]
    assert rows and all(r_["at"][0] == 230.0 and r_["at"][2] == 130.0 for r_ in rows)
    assert "over cells [10, 5] to [15, 10]" in J(m.attach("4073", "Black", onto=[slab], cell=[20, 8]))["error"]
    assert "at level 15, 16" in J(m.attach("4073", "Black", onto=[slab], cell=[13, 8], level=3))["error"]
    assert "error" in J(m.attach("4073", "Black", onto=[slab], cell=[13, 8], to=[f"{slab}:c1"]))


def test_a_plot_kept_says_at_once_what_reaches_out_of_it(m, tmp_path):
    """a doorman's hand half a stud past his block's plot was found by review() alone, and "a plot-bounds guard"
    was block A's most missed (round 33's city centre). reserve(mine=True) keeps the plot: every call that puts
    parts in says first what reaches out of it - in the model or in a storey's submodel."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    assert J(m.reserve(mine=True)) == {"plot": None}
    r = J(m.reserve(cells=[[15, 15], [0, 0]], mine=True))
    assert r["plot"] == [[0, 0], [15, 15]] and r["studs"] == [16, 16]
    ok = J(m.place_on_grid("3003", "Red", cell=[13, 4], level=0))
    assert "past_the_plot" not in ok and "past_the_base" not in ok
    # a dry run says it too, by the cells it would take (it said nothing - a site planner's stand-in block, round 34)
    d = J(m.place_on_grid("3003", "Red", cell=[15, 8], level=0, dry_run=True))
    assert list(d)[0] == "past_the_plot" and d["past_the_plot"]["cells"][0]["past_studs"] == {"+x": 1.0}
    d = J(m.place_many([{"part": "3003", "color": "Red", "cell": [2, 2], "level": 0},
                        {"part": "3001", "color": "Red", "cell": [2, 14], "to": [3, 17], "level": 0}], dry_run=True))
    assert d["past_the_plot"]["cells"] == [dict(cells=[[2, 14], [3, 17]], past_studs={"+z": 2.0})]
    assert "past_the_plot" not in J(m.place_on_grid("3003", "Red", cell=[13, 8], level=0, dry_run=True))
    out = J(m.place_on_grid("3003", "Red", cell=[15, 8], level=0))
    assert list(out)[0] == "past_the_plot"
    assert out["past_the_plot"]["parts"] == [dict(id=out["id"], part="3003", past_studs={"+x": 1.0})]
    # in a storey's submodel: held to the plot where the storey stands
    J(m.new_submodel("f1.ldr"))
    placed = J(m.add_part("f1.ldr", at=[0, 0, 0]))["id"]
    st = J(m.place_on_grid("3003", "Blue", cell=[4, 15], level=0, model="f1.ldr"))
    row = st["past_the_plot"]["parts"][0]
    assert row["id"] == f"{placed}.{st['id']}" and row["past_studs"] == {"+z": 1.0}
    # kept in the file; review() holds the model to it
    path = tmp_path / "plot.mpd"
    J(m.save_model(str(path)))
    J(m.open_model(str(path)))
    assert J(m.reserve())["plot"] == [[0, 0], [15, 15]]
    rv = J(m.review())
    assert next(x for x in rv["look_at"] if "past the plot" in x["what"])["n"] == 2
    # given up, the base (32 x 32 studs) holds them: nothing to say
    J(m.reserve(mine=True, free=True))
    assert J(m.reserve(mine=True)) == {"plot": None}
    again = J(m.place_on_grid("3003", "Red", cell=[15, 10], level=0))
    assert "past_the_plot" not in again and "past_the_base" not in again
    J(m.undo())
    J(m.undo())
    assert J(m.reserve(mine=True))["plot"] == [[0, 0], [15, 15]]


def test_a_part_with_no_plot_kept_is_held_to_the_base(m):
    """with no plot kept, any call that puts a part in says when it reaches past the base the scene stands on -
    not only the scene tools (round 33: a plant's leaves past the baseplate went unsaid by place_on_grid)."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    r = J(m.place_on_grid("6255", "Green", cell=[31, 10], level=0))
    assert list(r)[0] == "past_the_base" and r["past_the_base"]["parts"][0]["id"] == r["id"]
    assert set(r["past_the_base"]["parts"][0]["past_studs"]) == {"+x"}
    fig = J(m.minifig(cell=[15, 15], level=0))
    assert "past_the_base" not in fig


def test_a_wall_in_a_submodel_stands_on_what_is_under_it_in_the_scene(m):
    """A post office's designer (round 34) built its clock tower as a model of its own on the roof, a model of its
    own too: wall() said the tower's whole bottom course `unsupported` - what held it was in the other model."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    J(m.new_submodel("roof.ldr"))
    J(m.add_part("roof.ldr", at=[0, 0, 0]))
    for c in ([0, 0], [7, 0], [0, 7], [7, 7]):
        J(m.place_on_grid("3005", "Red", cell=c, level=0, model="roof.ldr"))
    J(m.slab([[0, 0], [7, 7]], "Dark_Bluish_Grey", level=3, layers=1, model="roof.ldr"))    # its top at level 4
    J(m.new_submodel("tower.ldr"))
    J(m.add_part("tower.ldr", at=[0, 0, 0]))
    assert "unsupported" not in J(m.wall("Dark_Green", [[2, 2], [5, 5]], level=4, courses=2, model="tower.ldr",
                                         dry_run=True))
    r = J(m.wall("Dark_Green", [[2, 2], [5, 5]], level=4, courses=2, model="tower.ldr"))
    assert "unsupported" not in r and r["collisions"] == []
    # a course over nothing in the scene either is said still
    assert "unsupported" in J(m.wall("Dark_Green", [[12, 2], [14, 4]], level=4, courses=1, model="tower.ldr"))


def test_a_curved_slope_out_over_an_edge_hears_of_the_plate_under_its_tall_end(m):
    """An ice-cream shop's designer (round 34) laid curved slopes 11477 with the tall end on the roof's edge and the
    low end out over the street: "laid where no stud holds them", and the roof came apart in nine pieces. The hole
    under the tall end is a plate up in its hollow: a 1 x 1 plate there holds it - said, and it does."""
    J(m.place_on_grid("3958", "Light_Bluish_Grey", cell=[0, 0], level=0))
    r = J(m.place_on_grid("11477", "Coral", cell=[2, 5], to=[2, 6], level=1, face="+z"))
    assert "refused" in r["error"] and r["a_plate_under"]["cell"] == [2, 5] and "3024" in r["a_plate_under"]["what"]
    r = J(m.place_many([{"part": "11477", "color": "Coral", "cell": [i, 5], "to": [i, 6], "level": 1, "face": "+z"}
                        for i in range(4)]))
    assert r["placed"] == 0 and r["not_placed"] == 4
    assert [x["a_plate_under"]["cell"] for x in r["errors"]] == [[i, 5] for i in range(4)]
    J(m.place_on_grid("3024", "White", cell=[2, 5], level=1))
    r = J(m.place_on_grid("11477", "Coral", cell=[2, 5], to=[2, 6], level=1, face="+z"))
    assert list(r["verdict"]["joined"].values()) == [{"stud": 1}] and r["verdict"]["collisions"] == []


def test_flowers_on_a_spindled_fence_hear_where_its_studs_are(m):
    """A seaside restaurant's designer (round 34) laid a flower on each cell of 30055 fences: two of each four
    joined nothing, and nothing said the fence has studs at its two ends only. The reply now says so."""
    J(m.place_on_grid("3958", "Light_Bluish_Grey", cell=[0, 0], level=0))
    f = J(m.place_on_grid("30055", "White", cell=[1, 2], to=[4, 2], level=1))["id"]
    r = J(m.place_many([{"part": "24866", "color": "Coral", "cell": [i, 2], "level": 7} for i in range(1, 5)]))
    assert r["placed"] == 2 and r["not_placed"] == 2
    u = [x["under_them"] for x in r["errors"]]
    assert len(u) == 2 and all(x["on"] == f and x["studs_over"] == [[1, 2], [4, 2]] for x in u)


def test_a_child_stands_on_short_legs(m):
    """An ice-cream shop's designer (round 34) had no child for the queue. child=True: short legs 41879a (hips and
    legs one part, in the legs' colour) under the same torso and head - 16 LDU shorter, its feet on two studs."""
    J(m.place_on_grid("3958", "Light_Bluish_Grey", cell=[0, 0], level=0))
    a = J(m.minifig(cell=[1, 1], level=1))
    c = J(m.minifig(cell=[3, 3], level=1, child=True, legs="Green", hips="Black", face=90))
    assert "leg_right" not in c["ids"] and c["verdict"]["joined"] == {"p1": {"stud": 2}}
    assert c["verdict"]["collisions"] == [] and c["feet_on"] == [[3, 3], [3, 4]]
    at = {r["id"]: r for r in J(m.list_parts())["parts"]}
    assert at[c["ids"]["hips"]]["part"] == "41879a" and at[c["ids"]["hips"]]["color"] == "Green"
    assert at[c["ids"]["head"]]["at"][1] - at[a["ids"]["head"]]["at"][1] == 16
    assert "do not bend" in J(m.minifig(cell=[4, 1], level=1, child=True, sitting=True))["error"]


def test_a_figure_asked_clear_is_not_placed_into_anything(m):
    """An ice-cream shop's designer (round 34) undid every figure that clashed by hand - a seated one's head in the
    wall behind its bench. clear=True: placed only where it runs into nothing, else an error and nothing placed."""
    J(m.place_on_grid("3958", "Light_Bluish_Grey", cell=[0, 0], level=0))
    J(m.wall("White", [[0, 4], [9, 4]], level=1, courses=4))
    b = J(m.place_on_grid("3001", "Medium_Azure", cell=[3, 2], to=[6, 3], level=1))["id"]
    n0 = len(J(m.list_parts())["parts"])
    r = J(m.minifig(seat=b, face=0, arms=[0, 0], clear=True))
    assert "nothing was placed" in r["error"] and "p9" in r["error"] and len(J(m.list_parts())["parts"]) == n0
    r = J(m.minifig(cell=[1, 1], level=1, clear=True))
    assert r["collisions"] == [] and len(J(m.list_parts())["parts"]) == n0 + 10      # (hips to hair: ten)


def test_a_figure_in_a_storey_stands_on_the_baseplate_under_it(m):
    """A lifeguard station's designer (round 34): minifig(..., model=<the ground floor>) said "joined to nothing"
    of every figure standing on the baseplate - the baseplate is the main model's, the storey stands on it."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    J(m.new_submodel("F1.ldr"))
    J(m.add_part("F1.ldr", at=[0, 0, 0]))
    J(m.wall("White", [[0, 0], [9, 9]], level=0, courses=2, model="F1.ldr"))
    r = J(m.minifig(cell=[4, 4], level=0, model="F1.ldr"))
    assert "warning" not in r and r["joined_in_the_scene"] == {"p1": {"stud": 2}} and r["verdict"]["ok"]
    r = J(m.minifig(cell=[4, 6], level=3, model="F1.ldr"))                 # (in the air: said still)
    assert "joined to nothing" in r["warning"] and not r["verdict"]["ok"]


def test_a_part_in_a_storeys_way_up_is_said_when_it_is_placed(m):
    """block A's builder set plants and figures on the pavement and the floors, and lift_off() found them in the
    way of the storeys afterwards: "placement doesn't check the path a storey lifts along" (round 33's city
    centre). A part of the main model that a storey lifted straight up would run into is said at once."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    J(m.new_submodel("f1.ldr"))
    J(m.add_part("f1.ldr", at=[0, 0, 0]))
    J(m.wall("White", [[0, 0], [11, 11]], level=0, courses=6, model="f1.ldr"))
    J(m.new_submodel("f2.ldr"))
    f2 = J(m.add_part("f2.ldr", at=[0, 0, 0]))["id"]
    J(m.slab([[0, 0], [11, 11]], "Light_Bluish_Grey", level=18, layers=1, model="f2.ldr"))
    J(m.wall("White", [[0, 0], [11, 11]], level=19, courses=5, model="f2.ldr"))
    # a plate on the upper floor, put in the main model: the floor lifted runs into it
    r = J(m.place_on_grid("3024", "Red", cell=[5, 5], level=19))
    way = r["in_a_storeys_way_up"]["parts"]
    assert list(r)[0] == "in_a_storeys_way_up" and way[0]["part"] == r["id"] and way[0]["storey"] == f2
    assert way[0]["storey_is"] == "f2.ldr" and way[0]["its_part"].startswith(f2 + ".")
    # on the pavement beside the block, in the storey's own model, in the ground floor (it does not lift off):
    # nothing to say
    assert "in_a_storeys_way_up" not in J(m.place_on_grid("3024", "Red", cell=[20, 5], level=0))
    assert "in_a_storeys_way_up" not in J(m.place_on_grid("3024", "Red", cell=[6, 6], level=19, model="f2.ldr"))
    assert "in_a_storeys_way_up" not in J(m.place_on_grid("3024", "Red", cell=[5, 5], level=0))
    # nor in the storey above it, which lifts off first: a post office's designer was told so of nearly every
    # part of its upper floor, against the floor under it (round 34)
    J(m.new_submodel("f3.ldr"))
    J(m.add_part("f3.ldr", at=[0, 0, 0]))
    J(m.slab([[0, 0], [11, 11]], "Light_Bluish_Grey", level=34, layers=1, model="f3.ldr"))
    r = J(m.wall("White", [[0, 0], [11, 11]], level=35, courses=5, model="f3.ldr"))
    assert "in_a_storeys_way_up" not in r
    assert "in_a_storeys_way_up" not in J(m.place_on_grid("3024", "Red", cell=[5, 5], level=35, model="f3.ldr"))


def test_plan_of_a_storeys_floor_with_the_ids_in_each_cell(m):
    """"a map of which cells are taken on each storey's floor, with part ids" was block A's most missed: it read
    its free space off top-down pictures (round 33's city centre). plan(level, up_to=) maps a storey's height as
    one; cells= a part of it; ids=True the parts in each cell taken."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    table = J(m.place_on_grid("3031", "Brown", cell=[4, 4], level=6))["id"]        # a 4 x 4 plate up in the air
    leg = J(m.place_on_grid("3005", "Brown", cell=[4, 4], level=0))["id"]
    at = lambda d, i, k: d["map"][k - d["k"][0]][6 + i - d["i"][0]]               # (each row starts "k=  4 ")
    one = J(m.plan(0))
    assert at(one, 4, 4) == "#" and at(one, 5, 5) == "o"                            # under the table: free at 0
    st = J(m.plan(0, up_to=8, cells=[[2, 2], [9, 9]], ids=True))
    assert st["up_to"] == 8 and st["i"] == [2, 9] and st["k"] == [2, 9] and len(st["map"]) == 8
    assert at(st, 4, 4) == "#" and at(st, 5, 5) == "#" and at(st, 8, 8) == "o"
    assert st["who"]["4,4"] == sorted([table, leg], key=lambda x: (len(x), x)) and st["who"]["5,5"] == [table]
    assert "8,8" not in st["who"]
    assert "error" in J(m.plan(5, up_to=2))


def test_plan_tells_a_tiled_floor_from_an_opening(m):
    """a lab's builder read tile tops and the stairwell's opening both as `.` and put a fume cupboard and a
    bookcase over the stairwell (round 35): `_` a smooth top at the level, `.` nothing there and nothing under;
    a floor tiled all over and bare has a map."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    top = J(m.slab([[2, 2], [9, 9]], "Light_Bluish_Grey", level=6, leave=[[[3, 3], [4, 5]]]))["top_level"]
    J(m.paving([[2, 6], [9, 9]], "White", "checker", level=top))
    at = lambda d, i, k: d["map"][k - d["k"][0]][6 + i - d["i"][0]]
    d = J(m.plan(top, cells=[[2, 2], [9, 9]]))                     # the slab's top: studs, tiles on half of it
    assert at(d, 6, 3) == "o" and at(d, 7, 8) == "#" and at(d, 3, 3) == "." and at(d, 4, 5) == "."
    assert "_ a smooth top" in d["legend"] and "an opening" in d["legend"]
    t1 = J(m.plan(top + 1))                                        # the tiles' tops: a map, not "nothing here"
    assert t1["map"] and all(set(r_.split()[-1]) == {"_"} for r_ in t1["map"]) and t1["k"] == [6, 9]
    t2 = J(m.plan(top + 1, cells=[[2, 2], [9, 9]]))
    assert at(t2, 7, 8) == "_" and at(t2, 3, 3) == "." and at(t2, 6, 3) == "."
    b = J(m.plan(top + 1, cells=[[2, 2], [9, 9]], by="box"))
    assert at(b, 7, 8) == "_" and at(b, 3, 3) == "."


def test_a_string_of_flags_tried_first_and_why_a_longer_one_hangs(m):
    """A planner's lamps 21 studs apart took the 31-stud string (the 21 reaches 20), which sagged 188 LDU into the
    ground; with no dry run it tried strings in a scratch model (round 34)."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    a = J(m.place_many([{"part": "3005", "color": "White", "cell": [2, 10], "level": 3 * l} for l in range(4)]))["ids"][-1]
    b = J(m.place_many([{"part": "3005", "color": "White", "cell": [23, 10], "level": 3 * l} for l in range(4)]))["ids"][-1]
    before = J(m.describe_model())["parts"]
    d = J(m.bunting(a, b, dry_run=True))
    assert d["dry_run"] and d["length_studs"] == 31 and d["sag_ldu"] > 100 and d["collisions"]
    assert "21-stud string" in d["why_this_length"] and "31-stud string hangs instead" in d["why_this_length"]
    assert J(m.describe_model())["parts"] == before and not any(n.startswith("bunting_") for n in m._sess().models)
    c = J(m.place_many([{"part": "3005", "color": "White", "cell": [21, 12], "level": 3 * l} for l in range(4)]))["ids"][-1]
    t = J(m.bunting(a, c))
    assert t["length_studs"] == 21 and "why_this_length" not in t


def test_a_string_of_flags_hangs_between_two_posts(m):
    """"a string-of-flags part" was the market street's most missed: the braided string 14225 joined only with its
    ends 30 studs apart, dead straight (round 33). bunting() hangs a string as made (11, 21, 31 or 41 studs) between
    two free studs as that length hangs, and flags on it by their clips."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    posts = []
    for c in ([2, 8], [19, 10]):
        for lv in range(0, 30, 3):
            top = J(m.place_on_grid("3005", "Black", cell=c, level=lv))["id"]
        posts.append(top)
    r = J(m.bunting(posts[0], posts[1], colors=["Red", "White"]))
    assert r["string"] == "75924" and r["length_studs"] == 21 and 60 < r["sag_ldu"] < 120
    # (five: a flag a margin across from each post - the string drops steeply from its ends; round 34)
    assert r["flags"] == 5 and r["colours"] == ["Red", "White"] and r["collisions"] == []
    bom = {(x["part"], x["colour"]): x["count"] for x in J(m.bom())["parts"]}
    assert bom[("75924", "Black")] == 1 and bom[("44676a", "Red")] == 3 and bom[("44676a", "White")] == 2
    assert not any(p.startswith("71149k") for p, _ in bom)
    # (describe_model counts the string once, as bom() does - it counted its sections: round 34)
    d = J(m.describe_model())
    assert d["parts"] == J(m.bom())["total"] and d["kinds"]["String"] == 1
    c = J(m.check())
    assert c["pieces"] == 1 and c["n_collisions"] == 0 and not c["isolated"]
    # its ends sit on the studs: a second string between the same two would hang over it; one undo takes it back
    assert "already hangs between these two" in J(m.bunting(posts[0], posts[1]))["error"]
    J(m.undo())
    assert J(m.bunting(posts[0], posts[1], length=31, flags=0))["length_studs"] == 31
    J(m.undo())
    far = J(m.place_on_grid("3005", "Black", cell=[31, 31], level=0))["id"]
    assert "an 11-stud string (76384) reaches" in J(m.bunting(posts[0], far, length=11))["error"]


def test_strings_of_flags_from_poles_topped_with_round_plates_two_to_a_pole(m):
    """A sports day's poles were columns of round bricks under a 1 x 1 round plate: "no stud that faces up" (its
    stud is on its round body: a "pin"), and a second string from the middle pole "has something on it" (round 34).
    A round plate's stud takes a string's end; a second string from one pole sits on the first one's end stud, as
    two are tied to a post in the sets; the flags keep clear of the posts though the string drops steeply there."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    tops = []
    for c in ([2, 4], [16, 4], [30, 4]):
        r = J(m.place_many([{"part": "3062b", "color": "White", "cell": c, "level": 3 * j} for j in range(12)] +
                           [{"part": "4073", "color": "Red", "cell": c, "level": 36}]))
        tops.append(r["ids"][-1])
    one = J(m.bunting(tops[0], tops[1]))
    assert one["sits_on"] == [f"{tops[0]}:c1", f"{tops[1]}:c1"] and one["collisions"] == [] and one["flags"] >= 3
    two = J(m.bunting(tops[1], tops[2]))
    assert two["sits_on"][0].startswith(one["id"] + ".") and two["on_a_string_end"]["studs"] == [two["sits_on"][0]]
    assert two["collisions"] == [] and two["flags"] == one["flags"]
    assert "already hangs between these two" in J(m.bunting(tops[0], tops[1]))["error"]
    c = J(m.check())
    assert c["pieces"] == 1 and c["n_collisions"] == 0
    # (its 67 sections asked to be cut into steps: it is one part, put on whole)
    assert "flexible part" in J(m.plan_steps(model=one["submodel"], keep_steps=False))["note"]


def test_a_runner_stands_on_one_foot_and_a_leg_on_a_stud_swings_by_itself(m):
    """A sports day's designer turned a runner's leg in its hips with both feet on studs: 893 parts of the scene
    turned round the hip, the ground with the leg (round 34). A leg turned in its hips comes off the studs it
    stands on and swings by itself (`off_its_stud`, which way it went); minifig(stride=[right, left]) poses a
    runner in one call, the figure on its other foot, a foot that would dig into the ground swung clear."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    f = J(m.minifig(cell=[4, 6], level=0, face=90))
    ids = f["ids"]
    t = J(m.turn_joint(ids["leg_right"], about=ids["hips"], angle=-35))
    assert t["moved"] == [ids["leg_right"]] and "warning" not in t
    assert t["off_its_stud"]["left"] == ["p1"] and t["off_its_stud"]["swung"] in ("forward", "back")
    way = t["off_its_stud"]["swung"]
    J(m.undo())
    t = J(m.turn_joint(ids["leg_right"], about=ids["hips"], angle=35))
    assert t["moved"] == [ids["leg_right"]] and t["off_its_stud"]["swung"] == ("back" if way == "forward" else "forward")
    J(m.undo())
    assert J(m.check())["ok"]
    r = J(m.minifig(cell=[10, 6], level=0, face=90, stride=[35, 0]))
    assert r["stride"]["right"] == 35 and r["stride"]["stands_on"] == "its left foot"
    assert r["joined"] == {"p1": {"stud": 1}} and r["collisions"] == []
    r2 = J(m.minifig(cell=[16, 6], level=0, face=90, stride=[0, 20]))        # (its heel in the ground at 20)
    assert r2["stride"]["asked"] == {"left": 20} and 20 < r2["stride"]["left"] <= 45 and r2["collisions"] == []
    assert "two angles" in J(m.minifig(cell=[22, 6], level=0, stride=[30]))["error"]
    c = J(m.check())
    assert c["ok"] and c["pieces"] == 1


def test_a_trophy_held_upright_and_a_loudhailer_pointing_ahead(m):
    """A sports day's winner held its trophy 45 degrees off upright, by its handle as it hung, and a teacher's
    loudhailer pointed askew: align= gave "candidate poses made no joint" - "a way to hold an item in a given
    direction" was the designer's most missed (round 34). attach(onto=[a hand], align=) turns the hand in its wrist
    and raises the arm as far as it must, so that the bar lies in the clip the way asked; one undo takes it all."""
    import numpy as np
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    f = J(m.minifig(cell=[4, 8], level=0, face=0))
    s = m._sess()
    arm0 = s.find(f["ids"]["arm_right"]).m.copy()
    r = J(m.attach("10172", "Pearl_Gold", onto=[f["ids"]["hand_right"]], align=["up", "up"]))
    assert r["verdict"]["ok"] and r["verdict"]["joined"] == {f["ids"]["hand_right"]: {"clip": 1}}
    assert r["held"]["off_by_deg"] < 1 and np.allclose(s.find(r["id"]).m[:3, 1], [0, 1, 0], atol=0.02)
    assert 0 < r["held"]["arm_raised_deg"] <= 120                     # (raised forward, in front of it)
    J(m.undo())
    assert np.allclose(s.find(f["ids"]["arm_right"]).m, arm0) and not any(x.id == r["id"] for x in s.model().refs)
    g = J(m.minifig(cell=[12, 8], level=0, face=90))                    # (looks toward -x)
    r = J(m.attach("4349", "White", onto=[g["ids"]["hand_right"]], align=["up", "up", "-z", "forward"]))
    assert r["verdict"]["ok"] and r["held"]["off_by_deg"] < 1
    R = s.find(r["id"]).m[:3, :3]
    assert np.allclose(R @ [0, 0, -1], [-1, 0, 0], atol=0.02) and np.allclose(R @ [0, -1, 0], [0, -1, 0], atol=0.02)
    assert "a direction" in J(m.attach("4349", onto=[g["ids"]["hand_left"]], align=["up", "sideways"]))["error"]
    c = J(m.check())
    assert c["ok"] and c["pieces"] == 1


def test_a_tree_by_the_edge_of_the_base_keeps_its_leaves_over_it(m):
    """tree() let leaves 2 LDU past the base through, review() half an LDU: a sports day's trees stood 1 to 1.4 LDU
    past it and only review() said so (round 34). A tree at the edge stands in where its crown stays over the base."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    r = J(m.tree([1, 20], kind="round"))
    assert r["moved_from"] == [1, 20] and r["cell"][0] > 1 and "past the base" in r["why_moved"]
    assert not [x for x in J(m.review())["look_at"] if "past the base" in x["what"]]


def test_a_baby_lies_on_a_stud_and_a_carrot_top_says_what_takes_its_bar(m):
    """the market street's designer could not put the bundled baby 24067 in its pram ("no connector at all") nor a
    carrot's top 33183 on a 4073 round plate ("no connector of the part fits"), and block A's satchel 61976 in a
    hand (round 33)."""
    one = J(m.place_on_grid("3024", "White", cell=[0, 0], level=0))["id"]
    r = J(m.attach("24067", "White", onto=[one]))
    assert r["verdict"]["joined"] == {one: {"stud": 1}} and r["verdict"]["collisions"] == []
    plain = J(m.place_on_grid("4073", "Orange", cell=[4, 0], level=0))["id"]
    why = J(m.attach("33183", "Bright_Green", onto=[plain]))["why"]
    assert "85861" in why and "4589" in why
    cone = J(m.place_on_grid("4589", "Orange", cell=[6, 0], level=0))["id"]
    assert J(m.attach("33183", "Bright_Green", onto=[cone]))["verdict"]["joined"] == {cone: {"bar": 1}}
    fig = J(m.minifig(cell=[10, 10], level=0, arms=[0, 0]))
    bag = J(m.attach("61976", "Brown", onto=[fig["ids"]["hand_right"]]))
    assert "93092" in bag["why"]


def test_a_figure_by_a_wall_stands_a_stud_clear_of_it(m):
    """figures one stud from a wall collided with no nudge (the town square's #6), arms beside a container
    were said and not mended (the harbour's #7), and B read the figure's cell as its middle (round 33)."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    J(m.wall("White", [[10, 0], [10, 20]], level=0, courses=4))
    fr = m.minifig(cell=[8, 5], level=0, face=0)
    f = J(fr)
    assert f["moved_from"] == [8, 5] and "1 stud to -x" in f["moved"] and f["feet_on"] == [[7, 5], [8, 5]]
    assert f["collisions"] == [] and f["joined"]
    # said first: a bus depot's designer logged the replies of a queue's figures cut short, and missed that one
    # had stood a cell on (round 35)
    assert fr.startswith('{"moved_from":[8,5],"moved":')
    g = J(m.minifig(cell=[8, 10], level=0, face=0, near=0))                 # there or as it is
    assert "moved_from" not in g and g["feet_on"] == [[8, 10], [9, 10]] and g["body_into"]["rows"]
    h = J(m.minifig(cell=[2, 15], level=0, face=0))                          # clear where asked: kept
    assert "moved_from" not in h and h["feet_on"] == [[2, 15], [3, 15]]


def test_a_hand_a_little_into_a_table_is_raised_clear(m):
    """a seated diner's hands touched a tile on the table: "I had to try poses until one fitted" (round 33's
    block D #10). A hand asked into what stands round the figure takes the nearest clear pose within 25 degrees."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    tile = J(m.place_on_grid("3023", "Brown", cell=[5, 5], level=7))["id"]
    f = J(m.minifig(cell=[4, 4], level=0, face=180, arms=[90, 90]))
    assert f["arms"]["asked"]["right"] == 90 and f["arms"]["right"] != 90 and abs(f["arms"]["right"] - 90) <= 25
    assert tile in f["arms"]["moved_clear"] and f["arms"]["left"] == 90
    assert not [c for c in f["collisions"] if tile in (c["a"], c["b"])]


def test_a_held_case_hangs_at_the_angle_asked_and_a_part_below_the_base_is_said(m):
    """"control over which way a held item hangs" was block B's most missed (round 33): attach(hang=) turns it
    from straight down toward the way the figure looks. And a part that reaches down past the base's underside
    (the harbour's fishing rod through the table and the board) is said by the call that puts it in."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    f = J(m.minifig(cell=[4, 4], level=0, face=180, arms=[60, 0]))
    a = J(m.attach("4449", "Red", onto=[f["ids"]["hand_right"]], hang=60))
    assert a["held"]["hangs"].startswith("60 degrees from straight down, toward the way the figure looks")
    lo, hi = m._sess().lib.flat("4449.dat").bbox()
    M = m._sess().find(a["id"]).m
    mid = M[:3, :3] @ ((lo + hi) / 2) + M[:3, 3]
    assert float(mid[2]) > a["seat"]["at"][2] + 4                            # in front of the grip (it looks +z)
    r = J(m.add_part("3005", "Red", at=[250, 0, 250]))
    assert r["below_the_base"]["parts"][0]["id"] == r["id"] and r["below_the_base"]["parts"][0]["ldu"] == 20.0


def test_a_slab_in_the_upper_storey_is_in_no_way_of_the_storey_under_it(m):
    """a campus tower's builder heard `in_a_storeys_way_up` name the floor under on every slab it laid in the floor
    above - whose column reached down as low as that floor's underside (round 35): the storey above lifts off
    first, and which is above goes by where most of each one's parts stand."""
    J(m.place_on_grid("3811", "Green", cell=[0, 0], level=0))
    m.new_submodel("floor1.ldr")
    J(m.wall("White", cells=[[2, 2], [17, 17]], level=0, courses=5, model="floor1.ldr"))
    J(m.add_part("floor1.ldr", "16", at=[0, 0, 0]))
    m.new_submodel("floor2.ldr")
    J(m.slab([[2, 2], [17, 17]], "Light_Bluish_Grey", level=15, model="floor2.ldr"))
    J(m.wall("White", cells=[[2, 2], [17, 17]], level=16, courses=3, model="floor2.ldr"))
    J(m.add_part("floor2.ldr", "16", at=[0, 0, 0]))
    m.new_submodel("floor3.ldr")
    J(m.slab([[2, 2], [17, 17]], "Light_Bluish_Grey", level=25, model="floor3.ldr"))
    J(m.wall("White", cells=[[2, 2], [17, 17]], level=26, courses=3, model="floor3.ldr"))
    for lv in (15, 18, 21):                          # (a column of its own, down as low as the floor under it)
        J(m.place_on_grid("3003", "Dark_Bluish_Grey", cell=[20, 2], level=lv, model="floor3.ldr"))
    J(m.add_part("floor3.ldr", "16", at=[0, 0, 0]))
    s3 = J(m.slab([[2, 2], [17, 17]], "Tan", level=35, model="floor3.ldr"))
    assert "error" not in s3 and not s3.get("in_a_storeys_way_up")


def test_list_parts_takes_a_box_of_two_cells(m):
    """a cafe's builder asked list_parts(box=[[158, 136], [161, 139]]) - two cells, as the placing tools take them -
    and heard "cannot reshape array of size 4 into shape (2,3)" (round 35)."""
    J(m.place_on_grid("3811", "Green", cell=[0, 0], level=0))
    a = J(m.place_on_grid("3001", "Red", cell=[3, 3], level=0))["id"]
    b = J(m.place_on_grid("3001", "Blue", cell=[10, 10], level=0))["id"]
    up = J(m.place_on_grid("3003", "White", cell=[3, 3], level=3))["id"]
    r = J(m.list_parts(box=[[4, 4], [2, 2]]))
    ids = {x["id"] for x in r["parts"]}
    assert {a, up} <= ids and b not in ids and r["box_in_cells"]["cells"] == [[2, 2], [4, 4]]


def test_scatter_with_no_room_names_what_is_in_the_way(m):
    """a cafe's and a gym's builders heard scatter say "nothing found room" over planters under a sill band, and looked
    for what was in the way (round 35): the parts over the cells within two bricks up are named - not the part
    scattered on - in a dry run too."""
    J(m.place_on_grid("3811", "Green", cell=[0, 0], level=0))
    under = J(m.place_on_grid("3001", "Red", cell=[3, 3], level=0))["id"]
    for lv, p in ((0, "3003"), (3, "3022"), (4, "3022")):
        J(m.place_on_grid(p, "Dark_Bluish_Grey", cell=[8, 3], level=lv))
    over = J(m.place_on_grid("3958", "White", cell=[3, 3], level=5))["id"]
    r = J(m.scatter(["3062b:Red"], [[3, 3], [6, 6]], level=3))
    assert r["error"].startswith("nothing found room") and over in r["error"] and under not in r["error"]
    assert r["in_the_way"]["parts"] == [over] and r["tries_refused"]["a part there"] > 0
    d = J(m.scatter(["3062b:Red"], [[3, 3], [6, 6]], level=3, dry_run=True))
    assert d["placed"] == 0 and d["in_the_way"]["parts"] == [over]


def test_plan_steps_leaves_a_string_of_flags_to_itself(m):
    """a gym's builder was told by plan_steps to plan bunting_1.ldr "of 67 parts" - the string of flags' generated
    submodel, the one part it stands for (round 35)."""
    J(m.place_on_grid("3811", "2", cell=[0, 0], level=0))
    posts = []
    for c in ([1, 8], [37, 10]):
        for lv in range(0, 30, 3):
            top = J(m.place_on_grid("3005", "Black", cell=c, level=lv))["id"]
        posts.append(top)
    r = J(m.bunting(posts[0], posts[1], length=41))
    assert "error" not in r
    s = m._sess()
    gen = [n for n, md in s.models.items() if any("LDCAD GENERATED" in h for h in (md.header or []))]
    assert gen and max(len(s.models[n].refs) for n in gen) > 12
    p = J(m.plan_steps())
    assert not any(x["model"] in gen for x in p.get("submodels_with_big_steps", []))


def test_set_step_insert_splits_a_step_and_keeps_the_order(m):
    """a cafe's builder split a step of 32 parts by renumbering every later step by hand (round 35):
    set_step(ids, n, insert=True) gives them step n of their own, the rest of n and every later step one on."""
    J(m.place_on_grid("3811", "Green", cell=[0, 0], level=0, step=1))
    a = [J(m.place_on_grid("3001", "Red", cell=[2 + 2 * i, 2], level=0, step=2))["id"] for i in range(4)]
    b = J(m.place_on_grid("3001", "Blue", cell=[2, 2], level=3, step=3))["id"]
    r = J(m.set_step(a[:2], 2, insert=True))
    assert r["step"] == 2 and r["inserted"]["models"] and list(r["inserted"]["models"].values()) == [3]
    st = {x["id"]: x["step"] for x in J(m.list_parts())["parts"]}
    assert [st[i] for i in a] == [2, 2, 3, 3] and st[b] == 4 and min(st.values()) == 1
    J(m.undo())
    st = {x["id"]: x["step"] for x in J(m.list_parts())["parts"]}
    assert [st[i] for i in a] == [2, 2, 2, 2] and st[b] == 3


def test_place_many_in_a_storey_leaves_out_what_runs_into_the_scene(m):
    """a campus block's builder placed lamps in a storey with leave_out_colliding=True, and those that ran into the
    storey under it stayed (round 35): where the submodel stands in the scene counts too."""
    J(m.place_on_grid("3811", "Green", cell=[0, 0], level=0))
    m.new_submodel("down.ldr")
    J(m.place_on_grid("3001", "Red", cell=[4, 4], level=0, model="down.ldr"))
    J(m.add_part("down.ldr", "16", at=[0, 0, 0]))
    m.new_submodel("up.ldr")
    J(m.place_on_grid("3001", "Blue", cell=[10, 10], level=0, model="up.ldr"))
    J(m.add_part("up.ldr", "16", at=[0, 0, 0]))
    r = J(m.place_many([["3005", "White", [4, 4], 1], ["3005", "White", [12, 12], 0]], model="up.ldr",
                       leave_out_colliding=True))
    assert r["placed"] == 1 and r["left_out_items"] == [0]
    row = r["left_out"][0]
    assert row["in_the_scene"] is True and row["part"] == "3005" and row["collides_with"].count(".") == 1
    assert not (r.get("in_the_scene") or {}).get("collisions")


def test_move_into_puts_parts_of_the_scene_into_a_storey_where_they_stand(m):
    """an observatory's builder moved a porch from the main model into its storey by editing the saved file's text
    (round 35): move_into(ids, into=<the storey's placement>) - each part where it stood, its id kept, its sticker
    with it, its steps after the storey's own; the storey turned and moved in the scene."""
    J(m.place_on_grid("3811", "Green", cell=[0, 0], level=0))
    m.new_submodel("floor.ldr")
    J(m.place_on_grid("3001", "White", cell=[0, 0], level=0, model="floor.ldr", step=1))
    J(m.place_on_grid("3001", "White", cell=[0, 2], level=0, model="floor.ldr", step=2))
    st = J(m.add_part("floor.ldr", "16", at=[100, 0, 60], rot=[0, 0, 1, 0, 1, 0, -1, 0, 0]))["id"]
    a = J(m.place_on_grid("3003", "Red", cell=[12, 12], level=0, step=3))["id"]
    b = J(m.place_on_grid("3003", "Blue", cell=[12, 12], level=3, step=5))["id"]
    before = {i: J(m.list_parts(part=i))["parts"][0] for i in (a, b)}
    r = J(m.move_into([a, b], st))
    assert "error" not in r and r["parts"] == 2 and r["inside"] == {a: f"{st}.{a}", b: f"{st}.{b}"}
    assert r["steps"]["first"] == 3 and r["steps"]["last"] == 4
    for i in (a, b):
        row = J(m.list_parts(part=f"{st}.{i}"))["parts"][0]
        assert row["low"] == before[i]["low"] and row["high"] == before[i]["high"]
    top = {x["id"] for x in J(m.list_parts())["parts"]}
    assert a not in top and b not in top
    inside = {x["id"]: x["step"] for x in J(m.list_parts(model="floor.ldr"))["parts"]}
    assert inside[a] == 3 and inside[b] == 4
    assert J(m.check())["n_collisions"] == 0
    J(m.undo())
    assert {a, b} <= {x["id"] for x in J(m.list_parts())["parts"]}
    # a submodel that stands twice is refused, and a part that is not there
    J(m.add_part("floor.ldr", "16", at=[300, 0, 300]))
    assert "own_copy" in J(m.move_into([a], st))["error"]
    assert "error" in J(m.move_into(["p999"], st))
