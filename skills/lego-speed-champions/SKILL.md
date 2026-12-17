---
name: lego-speed-champions
description: Building in the style of LEGO's official Speed Champions sets (超级赛车) with brickcad - the 8-wide car on 3-stud wheels, axle-brick running gear, bracket-and-tile flanks, nose and tail, windscreen cockpit with a seated driver, sticker liveries, and the official numbers to check against. Use it when a brief names Speed Champions or 超级赛车, or asks for its typical subjects: a licensed supercar, race, rally or classic sports car at minifigure scale.
---
# Speed Champions the way LEGO builds it

Frame used throughout (brickcad's own): x across the car, z along it, -y up; 1 stud = 20 LDU, 1 plate = 8 LDU, 1 brick = 24 LDU. "Level L" is L plates above the ground (y = 0, where the tyres stand), the number `place_on_grid(level=)` takes. The car is 8 cells wide (i 0..7, x 0..160) and about 20 long (k 0..19, z 0..400), nose at k = 0 facing -z, so the car's own left is +x.

## 0. What the official sets do

Sources: brickcad `theme("Speed Champions")` and `theme("Speed Champions", since=2020)`; the seven official cars of six sets in the LDraw OMR, measured part by part in brickcad; New Elementary's January 2020 interview with designer Chris Stamp; Brickset's reviews of 76914 and 76918 (both 2023).

- **The theme**: 102 sets 2015-2026, median 275 parts. Since 2020: 67 sets, median 284 parts (middle half 253-351), usually one car and its driver.
- **2020: six wide became eight wide.** Every 2016-2019 OMR car is 6 studs wide at the body (75892 measures 6.8 at its door panels) and 7.0-7.4 over the tyres; 76897 (2020) is 8.00 at the doors, 8.98 over the mudguards and 9.00 over the tyres. Stamp: "From day one people said our cars are maybe a bit too thin"; eight wide gives room for "a driver and a navigator", asymmetric interiors, the steering wheel on either side, and more room "to use bricks instead of stickers". Brickset (76918, 2023) calls eight studs "the standard"; that set's Solus GT is nine wide as an exception.

| Set (year) | Car | Parts (car only) | Length | At doors | Over tyres | Wheelbase | Overhang F/R | Top at doors (highest), plates | Underside, plates |
|---|---|---|---|---|---|---|---|---|---|
| 75870 (2016) | Chevrolet Corvette Z06 | 177 | 17.8 | 6.00 | 7.00 | 10 | 4.0/3.8 | 14.0 (14.0) | 0.75 |
| 75878 (2017) | Bugatti Chiron | 179 | 17.0 | 6.00 | 7.00 | 9 | 4.0/4.0 | 13.5 (13.5) | 0.50 |
| 75892 (2019) | McLaren Senna | 186 | 19.0 | 6.80 | 7.00 | 10 | 5.0/4.0 | 12.6 (13.4) | 0.88 |
| 75893 (2019) | Dodge pair, car A | 202 | 18.0 | 6.00 | 7.40 | 10 | 3.6/4.4 | 14.5 (14.5) | 0.50 |
| 75893 (2019) | Dodge pair, car B | 203 | 19.2 | 6.00 | 7.00 | 10 | 4.0/5.2 | 14.5 (14.5) | 1.00 |
| 75895 (2019) | 1974 Porsche 911 Turbo 3.0 | 176 | 19.2 | 6.00 | 7.40 | 9 | 5.0/5.2 | 14.0 (14.0) | 1.00 |
| 76897 (2020) | 1985 Audi Sport quattro S1 | 250 | 20.0 | 8.00 | 9.00 | 10 | 5.0/5.0 | 16.5 (16.9) | 0.88 |

(lengths, widths, wheelbase and overhangs in studs)

- **What held through the change**: 3-stud tyres (18977, 60 LDU across) on every car; wheelbase 9-10 studs; underside 0.5-1 plate above the ground; length 17-20 studs. **What changed**: +2 studs of width, the roof up 2-4 plates (12.6-14.5 to 16.5), about 50 more parts per car (176-203 to 250), overhangs of 5 studs at both ends.
- **Chassis.** 76897: two 65635 axle bricks (Dark_Bluish_Grey) at level 1, front and rear; Tan 3749 axle pins in their end holes carrying 66727 rims and 18977 tyres; 18974 mudguards joined by two studs each to the axle bricks' ends, flush with the tyres; a 65634 car base at level 3 held by plates rather than joined to the axle bricks. `theme(..., part=)` dates the generations: 65634 base + 65635 axle brick 2020-23; 3385 base + 3668 axle brick 2023-26; 72206 one-piece wheel 2021-26; 3387 mudguard 2023-26 (18974 2015-23); newer wheels 105162 (2024-26) and 110100 (2025-26).
- **Body, since 2020, by kind of part**: plate 23%, curved 18% (curved slopes and round plates: `theme()` reads Rebrickable's names, where a curved slope is "Brick Curved"), bracket/SNOT 17%, tile 17%, slope 10%, Technic 4%, window 2%, brick 2%. Share of sets using a part: 3023 100%, 3070b 94%, 15573 92%, 3024, 3069b, 99780, 25269 91%, 11477, 54200, 36841, 3749 90%, 36840 85%, 3710 84%, 29119/29120 79%, 3666 78%, 85984 76%, 73825 73%, 4070 51%, 2412b 39%.
- **Colours since 2020**: Black 41% of all parts; Light_Bluish_Grey 8.8%, Dark_Bluish_Grey 8.1%, Red 7.9%, White 5.7%, Blue 3.8%, Yellow 3.1%, Orange 2.4%. A car is one body colour over a lot of Black, with grey structure inside.
- **Cockpit**: 65633 windscreen in 25% of sets since 2020, 65632 in 15%; 76897 uses the upright 92583. 76914 has a printed windscreen and room for two figures (Brickset).
- **Livery**: printed parts are 3.3% of parts since 2020; stickers carry the livery (76914: 261 pieces, 23 stickers; 76918: 581 pieces, 21 stickers). Stamp: racing liveries make stickers unavoidable; the tyres are not decorated.
- **What they avoid**: plain bricks (2% of parts since 2020; middle half 1.7-3.7% in the OMR cars); decorated tyres (Stamp); 61678 (curved 4x1) is in no Speed Champions set.

## 1. Rules

Do:
1. Build 8 studs wide at the body and 9 over the tyres; nose, belt line and tail span all 8.
2. Make the car 18-20 studs long with a 9-10 stud wheelbase and overhangs of 4-5 studs.
3. Use 3-stud wheels (72206, or 18977 on a 66727 rim slid out to `offset=-16`) on Tan 3749 axle pins pushed all the way in.
4. Hold the pins in two 3668 axle bricks (Dark_Bluish_Grey) at level 1, 10 studs apart.
5. Tie the axle bricks with a 2-wide plate spine laid in their recesses at level 2.
6. Put 18974 mudguards on the axle bricks' end studs, flush with the tyre faces.
7. Keep the underside 0.5-1 plate above the ground (the axle brick at level 1 gives 1 plate).
8. Clad the sides sideways: 99780 brackets on the sill, a 2x6 tile as the door skin.
9. Close every top you can see with tiles, slopes or curves; studs only where something sits.
10. Make the nose a bracket fascia: 98138/6141 Trans_Clear lamps and 2412b grilles, curves above.
11. Use Trans_Red round tiles or 1x2 tiles on brackets for tail lights, 6141 Dark_Bluish_Grey for exhausts.
12. Seat the windscreen on a cowl one plate above the belt line, with nothing else in its row.
13. Put the steering wheel and the driver in before the windscreen and roof, both on the spine at level 3 (driver at cell [3, 9]).
14. Bring the roof to 16-17 plates over the ground; 76897's nose is at 9.5 and its hood at 11.5.
15. One body colour plus Black (about 40% of parts) plus grey inside; lamps Trans_Clear and Trans_Red.
16. Put the livery on tiles with `sticker()`; run stripes as brick-built White tiles and slopes.

Don't:
17. Don't build a 6-wide car, or a 4-wide City chassis, for a post-2020 subject.
18. Don't stack plain bricks for doors or the nose: bricks are 2% of the parts.
19. Don't leave studs on the nose, doors or hood; don't decorate the tyres.
20. Don't try to seat the 3385/65634 car bases on axle bricks in brickcad; use the plate spine.
21. Don't read describe_model's "above" on tiles and brackets as a fault before comparing with `theme(since=2020)`.

## 2. Scale, frame and order

Levels in the showcase (section 5), front axle at z = 100 (k 4-5), rear at z = 300 (k 14-15):

| Level | What sits there |
|---|---|
| 0 | ground; tyre bottoms |
| 1 | axle bricks 3668; splitter and diffuser (2x8 plates, Black) |
| 2 | spine (4282, 3022) in the axle-brick recesses; wheel centres at y = -30 |
| 3 | sills 3795, bulkheads 3031 over the axles; on the spine between the sills the driver and the steering wheel's 3023; nose and tail brackets 99780 |
| 4-8 | door brackets at 4, door skin 69729 4-9, inner walls 3666 5-8; nose plates 4-5, curves 15068 at 6; hood stack 4-7 |
| 5 | mudguards 18974 (inner base on the axle bricks' studs; tops at 9) |
| 8 | hood slopes 85984, vents 2412b, White stripe tiles |
| 9 | belt line 3795, cowl 3023 + 3070b, rear deck 3035, 11477 on the mudguards |
| 10-14 | windscreen 65633, pillars 3005 + 3024, mirrors 36841 + 25269, fastback 50950, wing posts 3062b |
| 14-16 | roof plate and tiles; top of the car at 16 (128 LDU) |

Order (each step needs the one before; interior parts cannot go in after the windscreen and roof):
1. Running gear: axle bricks, pins, wheels, mudguards (technique 3.2).
2. Spine at level 2, then sills, bulkheads and the 1x4 ties at level 3.
3. Nose and tail brackets at level 3, their lamps and grilles, then the nose and tail plate stacks.
4. Door brackets, inner walls, door skins (technique 3.3).
5. Hood and rear deck stacks, curves on top.
6. Steering wheel and driver.
7. Belt line, cowl, windscreen, pillars, roof (technique 3.5).
8. Fastback, tail lights, wing; mirrors; then stickers.
9. `check()`, `review(like="speed_champions")`, `describe_model(like="speed_champions")`, `render_model`.

Tools: `place_on_grid` and `place_many` for everything on the grid; `attach` for pins, wheels and the windscreen; `place_on_grid(..., on=bracket_id)` for anything on a bracket's face; `list_parts(part="99780")` to find bracket ids; `plan(level)` to see free studs; `minifig(sitting=True)`; `sticker`; `undo` after any placement that reports a collision.

## 3. Techniques

### 3.1 Eight wide, measured

Measured in the OMR files (section 0): 75895's Porsche (2019) is 6 wide at the body and 7.4 over the tyres; 76897's Audi (2020) is 8 at the doors and 9 over the mudguards and tyres. Frame any new car like the Audi: body on cells i 0..7, wheels and mudguards half a stud beyond each side (x -10 and 170).

### 3.2 Running gear: axle bricks, pins, wheels, mudguards

![brickcad's City chassis kit (4 wide, right) beside the Speed Champions running gear (8 wide, left), with a driver for scale](pictures/chassis_city_kit_vs_speed_champions.png)

An agent without this skill reaches for `chassis(kit="modern")`: a 4-wide City car (right). The Speed Champions running gear (left) is twice as wide, on 3-stud wheels under mudguards.

```python
for k in (4, 14):                        # front and rear axle; wheel centre at z = 20*k + 20
    ab = place_on_grid("3668", "Dark_Bluish_Grey", cell=[1, k], level=1)["id"]
    z = 20 * k + 20
    pR = attach("3749", "Tan", onto=[ab], to=[f"{ab}:c1"], prefer=[20, -30, z])["id"]    # all the way in
    pL = attach("3749", "Tan", onto=[ab], to=[f"{ab}:c0"], prefer=[140, -30, z])["id"]
    attach("72206", "Black", onto=[pR], seat=1)
    attach("72206", "Black", onto=[pL], seat=1)
    place_on_grid("18974", "Red", cell=[1, k - 1], level=5, turn=90)
    place_on_grid("18974", "Red", cell=[6, k - 1], level=5, turn=270)
place_many([{"part": "4282", "color": "Light_Bluish_Grey", "cell": [2, 1], "to": [3, 16], "level": 2},
            {"part": "4282", "color": "Light_Bluish_Grey", "cell": [4, 3], "to": [5, 18], "level": 2},
            {"part": "3022", "color": "Light_Bluish_Grey", "cell": [4, 1], "to": [5, 2], "level": 2},
            {"part": "3022", "color": "Light_Bluish_Grey", "cell": [2, 17], "to": [3, 18], "level": 2},
            {"part": "3710", "color": "Black", "cell": [2, 2], "to": [5, 2], "level": 3},
            {"part": "3710", "color": "Black", "cell": [2, 17], "to": [5, 17], "level": 3}])
```

Numbers: 3668 is 6 x 2 studs (x 20..140), its side bricks reach level 5, its recess top is level 2; the pins sit at y = -30, so 60 LDU wheels touch y = 0, each pin's middle at the brick's end face (x 20 and 140; 76897's OMR file has its pins so). Wheels span x -10..20 and 140..170 (9 studs over the tyres). Each 18974 spans 4 studs along the car (z 60..140 for the front axle), x -9.8..40, top at level 9; it joins the axle brick by 2 studs. The two 2x16 plates are staggered by two studs and the 2x2 plates at their ends need a 1x4 across them at level 3, or they hang loose (check() reports them isolated). Ground clearance 8 LDU.

Two-part wheels stand wider unless the rim is slid out. At the rim's first seat (`offset` -10) the 18977 runs 4 LDU into the axle brick ("the wheel wants more room"); on pins pulled 10 LDU out (`prefer` x 10 and 150) the rim fits there, but the tyres stand 9.4 studs across and the rims 10.0. Slide the rim 6 LDU out instead:

```python
rim = attach("66727", "Pearl_Silver", onto=[pR], offset=-16)["id"]    # likewise on pL
attach("18977", "Black", onto=[rim])      # tyres x -10..170: 9.0 studs, as 76897; rims -16..176 (9.6)
```

### 3.3 Sideways flanks: brackets and a 2x6 tile door

![Left in each view: two courses of 1x6 bricks with a plate on top. Right: 99780 brackets on the sill, a 2x6 tile door skin with a sticker roundel, 1x6 plates behind it, a belt plate and a 1x6 tile on top](pictures/doors_bricks_vs_snot_tiles.png)

The brick wall shows seams and studs; the door made the official way is one smooth panel that takes a sticker.

```python
# sill 3795 Dark_Bluish_Grey on cells [1, 7]-[2, 12] (and [5, 7]-[6, 12]) at level 3, then:
place_on_grid("99780", "Black", cell=[1, 7], level=4, face="-x")   # also k 9 and 11; face "+x" at i = 6
# inner wall: 3666 Light_Bluish_Grey at i = 1 (and 6), k 7..12, levels 5, 6, 7, 8
door = place_on_grid("69729", "Red", cell=[0, 0], level=0, on=rear_most_bracket_on_minus_x)["id"]
# on the +x side start from the front-most bracket: the face grid runs the other way
# belt line: 3795 Red on [0, 7]-[1, 12] at level 9, 1x6 tile 6636 Red on [0, 7]-[0, 12] at level 10
sticker(door, draw=[{"circle": [60, 20, 17], "fill": "White"},
                    {"text": "27", "box": [43, 5, 34, 30], "color": "Black", "bold": True}], background="clear")
```

Numbers: the skin spans levels 4-9 (two studs of height on three brackets) and x 8..16, 0.4 stud inside the 8-wide line, so the belt plate above overhangs it like a shoulder. A floor plate wider than the sill (on cell i = 0) collides with the skin by 0.9 LDU: keep the sills at i 1-2 and 5-6.

### 3.4 Nose: bracket fascia, round lamps, curves

![Right in each view: 4070 headlight bricks and 45-degree slopes with studs between. Left: four 99780 brackets facing forward carrying 98138 and 6141 Trans_Clear lamps and 2412b grilles, two 2x8 plates and four 15068 curves on top](pictures/nose_bricks_vs_bracket_fascia.png)

```python
for i in (0, 2, 4, 6):
    place_on_grid("99780", "Black", cell=[i, 1], level=3, face="-z")
# on the brackets, left to right (ids from list_parts(part="99780"), sorted by x):
# 98138 + 6141 Trans_Clear | 2412b Black | 2412b Black | 6141 + 98138 Trans_Clear
place_on_grid("98138", "Trans_Clear", cell=[0, 0], level=0, on=b0)
place_on_grid("6141", "Trans_Clear", cell=[1, 0], level=0, on=b0)
place_on_grid("2412b", "Black", cell=[0, 0], level=0, on=b1)
# then 3034 Red on [0, 1]-[7, 2] at levels 4 and 5, and 15068 Red at [i, 1]-[i + 1, 2], level 6, face "-z"
```

The face stands at levels 3-5.5 just ahead of the k = 1 row, over a 2x8 Black splitter at level 1. 1x4 tiles laid at k = 0 on level 3 collide with the middle brackets' faces: leave the splitter's front row bare. The tail is the same idea facing +z: 99780 brackets at k = 18, level 3, carrying 98138 Trans_Red lamps, 3070b fillers and four 6141 Dark_Bluish_Grey exhaust tips; a second bracket row at level 6 takes 3069b Trans_Red light bars.

### 3.5 Cockpit: windscreen, roof and driver

![Close view: the seated driver in a Red helmet under a Trans_Brown 65633 windscreen, 36841 + 25269 mirrors, White roof stripe](pictures/showcase_cockpit_close.png)

```python
# steering wheel and driver first, both on the spine between the sills (level 3)
place_many([{"part": "3023", "color": "Black", "cell": [3, 7], "to": [4, 7], "level": 3},
            {"part": "3829c01", "color": "Black", "cell": [3, 7], "to": [4, 7], "level": 4}])
minifig(cell=[3, 9], level=3, sitting=True, face=0, torso="White", legs="Black", head="Yellow",
        headgear="2446", headgear_color="Red")      # stays where asked: hips at z = 208
# cowl one plate above the belt line: 3023 Black on [3, 6]-[4, 6] + 3070b Black on [2, 6] and [5, 6], level 9
ws = attach("65633", "Trans_Brown", onto=[cowl_3023], align=[[[0, -1, 0], [0, -1, 0]], [[0, 0, 1], [0, 0, 1]]],
            prefer=[80, -112, 230])                 # at [80, -112, 230] on 2 studs; reply says `tight` (the helmet)
# A-pillars 3005 Red on [1, 12] and [6, 12] at level 10, 3024 Red on them at 13; roof 3795 Red [1, 11]-[6, 12] at 14
# mirrors: 36841 Black at level 10 on [0, 7] face "-x" and [7, 7] face "+x"; on each (b) a 25269 on its side stud
place_on_grid("25269", "Red", cell=[0, 0], level=0, on=b)     # same as attach("25269", "Red", onto=[b], to=[f"{b}:c2"])
```

Numbers: the windscreen spans levels 10-14 (z 120..240) and meets the roof plate at 14; roof tiles end at 16. With belt plates in the windscreen's own row, `seats()` and `attach` report every seat colliding (naming the cowl, not the belt plate as the culprit): lift the cowl one plate and keep the row free. A driver seated on the floor plates put the helmet 2 LDU into the roof and 0.9 LDU into the windscreen; sitting on the spine at level 3, between the sills, clears both.

Where the driver sits: `minifig()` moves a figure only off a part that is already there. With the windscreen in first, `cell=[3, 10]` comes back `moved_from` [3, 10], one stud to -z (hips z = 208). Put in first, as the order says, it stays at [3, 10] (hips z = 228), and the windscreen's 2-stud seat then runs into the helmet. Ask for [3, 9]: the seat comes back `tight` (under 0.9 LDU into the helmet; `check()` clean), but only with both directions in `align`. With the up direction alone, `attach` passes the tight seat over for a clear 1-stud one turned 90 degrees (at x = 170), and the belt line's 2431 tiles then run 4 LDU into the glass.

The steering wheel's 3023 at level 3 stands on the spine; a 3023 at level 4 there has nothing under it. Mirrors: `attach("25269", onto=[bracket])` without `to=` takes the bracket's top stud (c1); its side stud is c2, and the heads sit at x -12 and 172.

### 3.6 Tail, wing and livery

![The showcase "Apex GT" from both front-quarter sides: Red body, Black trim, 27 roundels on the doors, round lamps, quad exhausts, APEX on the wing](pictures/showcase_apex_gt_34.png)

Fastback: a 3032 Black 4x6 at level 10 over the deck (3035 Red, level 9), six 50950 curves facing +z (Red outside, Black inside), 85984 at its end with a White pair continuing the roof stripe. Wing: four 3062b Black posts at (1, 17), (1, 18), (6, 17), (6, 18), level 10; 3034 Black at level 13; two 87079 Black tiles at 14 with `sticker(wing_tile, text="APEX", background="clear", ink="White", bold=True)`. Stickers are drawn by brickcad, counted apart from parts, and listed by `bom()` as print-yourself.

### 3.7 The whole car in one script

The showcase (section 5) in the order of section 2 (the tail's plate stack goes with the rear deck), run end to end as it stands here: `check()` gives 175 parts (and 3 stickers), one piece, no collisions; `assembly_check()` finds nothing out of order but the figure's hips with legs and each arm with its hand, which go in as one (`put_in_as_one`).

```python
import json
from brickcad import mcp_server as m
J = json.loads
R, K, L, D, W = "Red", "Black", "Light_Bluish_Grey", "Dark_Bluish_Grey", "White"
def P(part, color, cell, level, to=None, face=None):          # one item for place_many
    d = {"part": part, "color": color, "cell": cell, "level": level}
    return {**d, **({"to": to} if to else {}), **({"face": face} if face else {})}
def many(*items):
    r = J(m.place_many(list(items)))
    assert not (r.get("errors") or r.get("collisions") or r.get("not_placed")), r
    return r["ids"]
def on(br, part, color, cell=(0, 0)):                          # on a bracket's side studs
    return J(m.place_on_grid(part, color, cell=list(cell), level=0, on=br))["id"]
def brackets(z0, z1, level):                                   # 99780 ids in a z span at a level, by x then z
    ps = [p for p in J(m.list_parts(part="99780"))["parts"] if z0 <= p["low"][2] <= z1 and p["levels"][0] == level]
    return [p["id"] for p in sorted(ps, key=lambda p: (p["low"][0], p["low"][2]))]
m.new_model("apex_gt")
for k in (4, 14):                                              # 1. running gear (3.2)
    ab = J(m.place_on_grid("3668", D, cell=[1, k], level=1))["id"]
    for c, x in (("c1", 20), ("c0", 140)):
        pin = J(m.attach("3749", "Tan", onto=[ab], to=[f"{ab}:{c}"], prefer=[x, -30, 20 * k + 20]))["id"]
        m.attach("72206", K, onto=[pin], seat=1)
    m.place_on_grid("18974", R, cell=[1, k - 1], level=5, turn=90)
    m.place_on_grid("18974", R, cell=[6, k - 1], level=5, turn=270)
many(P("3034", K, [0, 0], 1, [7, 1]), P("3034", K, [0, 18], 1, [7, 19]),     # 2. splitter, spine, sills
     P("4282", L, [2, 1], 2, [3, 16]), P("4282", L, [4, 3], 2, [5, 18]), P("3022", L, [4, 1], 2, [5, 2]),
     P("3022", L, [2, 17], 2, [3, 18]), *[P("3023", K, [i, k], 2, [i + 1, k]) for i in (0, 6) for k in (1, 18)],
     P("3795", D, [1, 7], 3, [2, 12]), P("3795", D, [5, 7], 3, [6, 12]), P("3031", L, [2, 3], 3, [5, 6]),
     P("3031", L, [2, 13], 3, [5, 16]), P("3710", K, [2, 2], 3, [5, 2]), P("3710", K, [2, 17], 3, [5, 17]))
many(*[P("99780", K, [i, 1], 3, face="-z") for i in (0, 2, 4, 6)],            # 3. nose and tail (3.4)
     *[P("99780", K, [i, 18], 3, face="+z") for i in (0, 2, 4, 6)])
f, t = brackets(0, 30, 3), brackets(350, 400, 3)
on(f[0], "98138", "Trans_Clear"); on(f[0], "6141", "Trans_Clear", (1, 0)); on(f[1], "2412b", K); on(f[2], "2412b", K)
on(f[3], "6141", "Trans_Clear"); on(f[3], "98138", "Trans_Clear", (1, 0))
on(t[0], "98138", "Trans_Red", (1, 0)); on(t[0], "3070b", K); on(t[3], "3070b", K, (1, 0)); on(t[3], "98138", "Trans_Red")
for b in t[1:3]:
    on(b, "6141", D); on(b, "6141", D, (1, 0))
many(P("3034", R, [0, 1], 4, [7, 2]), P("3034", R, [0, 1], 5, [7, 2]),
     *[P("15068", R, [i, 1], 6, [i + 1, 2], "-z") for i in (0, 2, 4, 6)])
many(*[P("99780", K, [i, k], 4, face=fc) for i, fc in ((1, "-x"), (6, "+x")) for k in (7, 9, 11)],   # 4. doors (3.3)
     *[P("3666", L, [i, 7], lv, [i, 12]) for i in (1, 6) for lv in (5, 6, 7, 8)])
d = brackets(130, 270, 4)
doors = [on(d[2], "69729", R), on(d[3], "69729", R)]       # right side: its rear bracket; left: its front one
many(*[P("3031", L, [2, 3], lv, [5, 6]) for lv in (4, 5, 6, 7)],                  # 5. hood and rear deck
     P("85984", R, [2, 3], 8, [3, 3], "-z"), P("85984", R, [4, 3], 8, [5, 3], "-z"), P("2412b", K, [2, 4], 8, [3, 4]),
     P("2412b", K, [4, 4], 8, [5, 4]), P("3069b", W, [2, 5], 8, [3, 5]), P("3069b", W, [4, 5], 8, [5, 5]),
     P("3710", K, [2, 6], 8, [5, 6]), *[P("11477", R, [i, 4], 9, [i, 5], "-z") for i in (0, 1, 6, 7)],
     *[P("3031", L, [2, 13], lv, [5, 16]) for lv in (4, 5, 6, 7, 8)], P("3035", R, [0, 13], 9, [7, 16]),
     P("3034", R, [0, 17], 4, [7, 18]), P("3034", D, [0, 17], 5, [7, 18]), P("3460", D, [0, 17], 6, [7, 17]),
     *[P("99780", R, [i, 18], 6, face="+z") for i in (0, 2, 4, 6)],
     *[P("3034", R, [0, 17], lv, [7, 18]) for lv in (7, 8, 9)])
many(P("3023", K, [3, 7], 3, [4, 7]), P("3829c01", K, [3, 7], 4, [4, 7]),           # 6. steering wheel, seat, driver
     P("3069b", K, [3, 11], 3, [4, 11]), P("3004", K, [3, 12], 3, [4, 12]),
     P("3069b", K, [2, 7], 4, [2, 8]), P("3069b", K, [5, 7], 4, [5, 8]))
fig = J(m.minifig(cell=[3, 9], level=3, sitting=True, face=0, torso=W, legs=K, head="Yellow",
                  headgear="2446", headgear_color=R))
cowl = many(P("3795", R, [0, 7], 9, [1, 12]), P("3795", R, [6, 7], 9, [7, 12]),     # 7. belt, cowl (the 3023),
            P("3023", K, [3, 6], 9, [4, 6]), P("3070b", K, [2, 6], 9), P("3070b", K, [5, 6], 9))[2]   # windscreen
ws = J(m.attach("65633", "Trans_Brown", onto=[cowl], align=[[[0, -1, 0], [0, -1, 0]], [[0, 0, 1], [0, 0, 1]]],
                prefer=[80, -112, 230]))
many(P("3005", R, [1, 12], 10), P("3005", R, [6, 12], 10), P("3024", R, [1, 12], 13), P("3024", R, [6, 12], 13),
     P("3795", R, [1, 11], 14, [6, 12]), P("3069b", W, [3, 11], 15, [3, 12]), P("3069b", W, [4, 11], 15, [4, 12]),
     P("2431", R, [0, 8], 10, [0, 11]), P("2431", R, [7, 8], 10, [7, 11]), P("3070b", R, [0, 12], 10),
     P("3070b", R, [7, 12], 10))
mirrors = many(P("36841", K, [0, 7], 10, face="-x"), P("36841", K, [7, 7], 10, face="+x"))   # 8. mirrors (3.5)
for b in mirrors:
    on(b, "25269", R)
many(P("3032", K, [1, 13], 10, [6, 16]),                                           # fastback and wing (3.6)
     *[P("50950", R if i in (1, 6) else K, [i, 13], 11, [i, 15], "+z") for i in range(1, 7)],
     P("2412b", K, [0, 13], 10, [0, 14]), P("11477", R, [0, 15], 10, [0, 16], "+z"),
     P("2412b", K, [7, 13], 10, [7, 14]), P("11477", R, [7, 15], 10, [7, 16], "+z"),
     *[P("85984", W if i == 3 else R, [i, 16], 11, [i + 1, 16], "+z") for i in (1, 3, 5)],
     *[P("3062b", K, [i, k], 10) for i in (1, 6) for k in (17, 18)], P("3034", K, [0, 17], 13, [7, 18]),
     P("87079", K, [0, 17], 14, [3, 18]), P("87079", K, [4, 17], 14, [7, 18]),
     *[P("54200", K, [i, k], 10, face="+z") for i in (2, 3, 4, 5) for k in (17, 18)])
u = brackets(350, 400, 6)
on(u[0], "3069b", "Trans_Red"); on(u[1], "2412b", K); on(u[2], "2412b", K); on(u[3], "3069b", "Trans_Red")
for door in doors:                                                                 # stickers (3.3, 3.6)
    m.sticker(door, draw=[{"circle": [60, 20, 17], "fill": W},
                          {"text": "27", "box": [43, 5, 34, 30], "color": K, "bold": True}], background="clear")
wing = J(m.list_parts(part="87079"))["parts"][0]["id"]
m.sticker(wing, text="APEX", background="clear", ink=W, bold=True)
c = J(m.check())
print(c["parts"], c["pieces"], c["collisions"], ws["at"])     # 175 1 [] [80.0, -112.0, 230.0]; 3 stickers apart
```

## 4. Parts

Colours are ones brickcad's `part_info` lists the part as made in.

| Part | Name | Colours | What for |
|---|---|---|---|
| 3668 | Plate 2x6 with side bricks, axle holes (2023-26) | Dark_Bluish_Grey, Black | axle brick; holds both pins |
| 65635 | Same axle brick, 2020-23 | Dark_Bluish_Grey, Black | as 3668 |
| 3749 | Technic axle pin | Tan | axle stubs, 90% of sets |
| 72206 | Wheel 11 x 24 with integral tyre | Black | one-piece 3-stud wheel, 2021-26 |
| 18977 | Tyre 11.2/28 x 17.6 | Black | 3-stud tyre of every OMR car |
| 66727 | Wheel rim 11 x 18, drilled disc | Black, Pearl_Silver, White | rim for 18977 |
| 18974 | Car mudguard 4 x 2.5 x 2.333 | Red, Black, White, Yellow, Blue, Orange | wheel arch flush with the tyre |
| 3387 | Car mudguard 4 x 2.5 x 2 | Black, White, Red | newer arch, 2023-26 |
| 3385 | Car base 6 x 12, recessed centre | Black | official 2023-26 base (not seatable here) |
| 65634 | Car base 6 x 12, side studs | Black | official 2020-23 base (not seatable here) |
| 4282 | Plate 2 x 16 | Light_Bluish_Grey, Dark_Bluish_Grey, Black | spine in the axle-brick recesses |
| 3795 | Plate 2 x 6 | Dark_Bluish_Grey, Red, Black | sills, belt line, roof |
| 3034 | Plate 2 x 8 | Black, Red, Dark_Bluish_Grey | splitter, nose and tail layers, wing |
| 3035 | Plate 4 x 8 | Red, Black | rear deck |
| 3031 | Plate 4 x 4 | Light_Bluish_Grey, Black | bulkheads, hood stack |
| 3032 | Plate 4 x 6 | Black | fastback base |
| 3022 | Plate 2 x 2 | Light_Bluish_Grey, Black | spine ends |
| 3023 | Plate 1 x 2 | Black, Red | cowl (windscreen seat), fillers |
| 3710 | Plate 1 x 4 | Black, Red | ties across the spine |
| 3666 | Plate 1 x 6 | Light_Bluish_Grey, Red, Black | inner door walls |
| 3024 | Plate 1 x 1 | Red, Black, Trans_Clear | pillar caps, small lamps |
| 15573 | Plate 1 x 2 with 1 centre stud | Black, Light_Bluish_Grey | half-stud offsets |
| 99780 | Bracket 1 x 2 - 1 x 2 Up | Black, Red, Light_Bluish_Grey | door, nose and tail faces |
| 99781 | Bracket 1 x 2 - 1 x 2 Down | Black, Light_Bluish_Grey | faces hanging below a plate |
| 36840 | Bracket 1 x 1 - 1 x 1 Up | Black | single side studs |
| 36841 | Bracket 1 x 1 - 1 x 1 Down | Black | mirror arms |
| 73825 | Bracket 1 x 1 - 2 x 1 Up | Black | side studs, 73% of sets |
| 33909 | Plate 2 x 2 with 2 studs on one edge | Black, Light_Bluish_Grey | flank studs (76897) |
| 4070 | Brick 1 x 1 with headlight | Black, Red | side stud, 51% of sets |
| 69729 | Tile 2 x 6 | Red, Black | door skin |
| 87079 | Tile 2 x 4 | Black, White, Red | wing top, panels, livery |
| 6636 | Tile 1 x 6 | Red, Black | belt line top |
| 2431 | Tile 1 x 4 | Red, Black | shoulder line |
| 3069b | Tile 1 x 2 | White, Black, Red, Trans_Red | stripes, tail light bars |
| 3070b | Tile 1 x 1 | Black, Red, Trans_Red | fillers, small lamps |
| 98138 | Tile 1 x 1 round | Trans_Clear, Trans_Red, Trans_Orange | headlights, tail lights, indicators |
| 6141 | Plate 1 x 1 round | Trans_Clear, Trans_Red, Dark_Bluish_Grey | lamps, exhaust tips |
| 2412b | Tile 1 x 2 grille | Black, Pearl_Silver | grilles, vents |
| 25269 | Tile 1 x 1 quarter round | Red, Black | mirror heads, corners |
| 15068 | Slope curved 2 x 2 x 0.667 | Red, Black | nose and hood curves |
| 11477 | Slope curved 2 x 1 | Red, Black | mudguard tops, fenders |
| 50950 | Slope curved 3 x 1 | Red, Black | fastback |
| 24201 | Slope curved 2 x 1 inverted | Red, Black | under the nose and tail |
| 29119 | Slope curved 2 x 1, cutout right | Red, Black | wedge noses, 79% of sets |
| 29120 | Slope curved 2 x 1, cutout left | Red, Black | wedge noses, 79% of sets |
| 85984 | Slope 31 1 x 2 x 0.667 | Red, White, Black | hood and fastback steps |
| 54200 | Slope 31 1 x 1 x 0.667 | Black, Trans_Red, Trans_Clear | vents, wing ends, lamps |
| 3062b | Brick 1 x 1 round | Black | wing posts |
| 65633 | Windscreen 6 x 6 x 1.333 angled curved | Trans_Brown, Trans_Clear | low modern cockpit, 2020-26 |
| 65632 | Windscreen 6 x 6 x 1.667 curved | Trans_Clear, Trans_Brown, Trans_Black | taller cockpit, 2020-25 |
| 92583 | Windscreen 3 x 6 x 2 | Trans_Clear, Trans_Black | upright screen (76897) |
| 3829c01 | Car steering stand and wheel | Black | dashboard |

## 5. Check your model

1. `check()`: no collisions, one piece (two pieces is right only for a rig built as a before/after pair).
2. `review(like="speed_champions")`: `must_fix` empty; read `look_at` (single-stud parts such as the helmet, assembly order) and the sturdiness facts; call `sturdiness()` when a wing or mirror is on one stud.
3. `describe_model(like="speed_champions")` sets the car against the six OMR sets (2016-2020; only 76897 is eight wide). Their middle half: lots per 100 parts 34.5-43.9, shapes per 100 24.8-36.4, colours over 2% 7-9, top colour (Black) 0.36-0.43, sideways parts 0.21-0.27, small parts 0.49-0.51, parts per stud² 0.56-0.82, and by kind tile 0.10-0.15, plate 0.19-0.34, brick 0.017-0.037, slope 0.14-0.18, curved 0.06-0.12, bracket/SNOT 0.07-0.09, window 0.005-0.011. It refuses models under 150 parts (at 149: `too_small`, no shares).
4. How `describe_model` sorts a part into a kind: by words in its LDraw name, the first kind that fits in this order - tile ("Tile"), slope ("Slope", "Roof", "Wedge"), round/curved ("Round", "Cylinder", "Cone", "Dome", "Dish", "Arch", "Curved", "Macaroni", "Hemisphere"), window ("Window", "Door", "Glass", "Windscreen", "Fence", "Bar "), Technic, bracket/SNOT ("Bracket", studs on a side, "Headlight", "with Clip", "with Handle", "Hinge", "with Bar", "Jumper", "with 1 Stud", "with Pin"), plate, brick. Wheels, tyres, rims, mudguards, the steering wheel and the figure count in the total but in no share. So 98138, 2412b and 25269 are tiles; every curved slope (15068, 11477, 50950, 24201, 29119/29120: "Slope Brick Curved") is a slope; 6141, 4073, 3062b, 4589 and 4740 are round; the 65633 and 65632 windscreens ("... Curved") are round, not windows, while 92583 is a window; 33909 and 15573 are plates, 4070 a bracket. To raise the round share add round plates and bricks, cones or dishes: a curved slope or a round tile will not move it.
5. `theme("Speed Champions", since=2020)` for the modern shares: tile 0.17, bracket/SNOT 0.17, curved 0.18, plate 0.23, slope 0.10, brick 0.02. An 8-wide car built the modern way lands above the OMR range on tiles and brackets, near these shares. `theme()` sorts Rebrickable's names with the same words, and there a curved slope is "Brick Curved": its curved 0.18 holds the curved slopes that `describe_model` counts as slopes, so set slope and curved against it together, not one by one.
6. Measure with `list_parts`: width at the doors 8, over the tyres 9; length 18-20; wheelbase 9-10; top at the doors 16-17 plates; underside 0.5-1 plate; tyres 60 LDU.
7. Render `render_model(views=[[22, 35], [22, 215]])` and a close view of the cockpit. Look for: tyres half a stud proud of the body and level with the mudguards; no studs on the nose, doors or hood; windscreen meeting the roof; the top line rising from the nose (about 9.5 plates) over the hood (11.5) to the roof (16-17); lamps level left and right.

Showcase "Apex GT" (an original design, a mid-engined GT in Red and Black): 175 parts plus 3 stickers, 59 lots; 20 long, 8 wide at the belt line, 9.0 over the tyres (9.2 with mirrors); wheelbase 10, overhangs 5/5; top 16 plates; underside 8 LDU. `check()` clean, one piece; `review` must_fix empty, stands, sturdiness "holds" (least push 1.31 N). `describe_model`: 11 of 14 within; outside on tile 0.20 and bracket/SNOT 0.114 (modern theme: 0.17 each) and window 0 (the 65633 counts as round). Lots per 100 (32.6) and sideways share (0.16) are low: the officials put more parts sideways (33909 side-stud plates with tiles and slopes on the flanks). At 175 parts it is below the modern median of 284; spend the difference on the flanks, two-part wheels (rim + 18977 at `offset=-16`, 3.2) and the interior. Section 3.7 builds it in one script. What it took: the windscreen seated only after the cowl went up a plate; the helmet hit the roof until the driver sat at level 3; with the driver put in first, the windscreen's seat cleared the helmet only with the driver at [3, 9] and both directions in `align` (3.5); the door skins hit an 8-wide floor until the sills were narrowed; the 3385 base gave way to the plate spine.

## 6. Limits

- The official car bases do not fit in brickcad: `seats("3385", onto=[front_axle_brick, rear_axle_brick], to_all=True)` says all 8 seats collide; `place_on_grid("3385", "Black", cell=[1, 4], to=[6, 15], level=3)` says its base takes 7x7 cells (65634: 6x6); `add_part` at levels 2-5 joins nothing. Build the plate spine instead.
- `seats("18974", onto=[axle_brick])` never offers the axle-centred pose 76897 uses; `place_on_grid(level=5, turn=90 / 270)` gives it. `seats("3387", ...)` offers only seats half a stud off the axle.
- `describe_model(like="speed_champions")` compares only with 2016-2020 OMR cars, so tile and bracket shares of a modern car read as "above all of them"; it counts the 65633 windscreen as round, not as a window (section 5, point 4). No 2021+ official model is in the OMR, so 2021+ numbers here come from `theme()` and reviews, not measurement.
- `part_info` counts the sets that list a part by its own number: 105162 shows 2 sets, though 17 Speed Champions sets use it, most of them printed (`theme("Speed Champions", part="105162")` counts those).
- Printed parts (a printed windscreen, 87079 prints) are not modelled as such; use `sticker()` on a plain part.
- By eye: a real car's silhouette (where the wedge breaks, how far back the roof sits), asymmetric two-seat interiors and the steering-wheel side, and how much livery goes on stickers rather than coloured bricks.
