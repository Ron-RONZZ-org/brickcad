---
name: lego-modular-buildings
description: Building in the style of LEGO's official Modular Buildings sets (街景模块, Creator Expert / Icons, 10182 Cafe Corner 2007 on) with brickcad - the 32 x 32 plot and its pavement, storeys that lift off, the Technic-pin join to the neighbours, storey heights, facades in relief (cornices, window surrounds, SNOT bands, awnings, balconies), corner buildings, roofs, stairs and interiors. Use it when a brief names Modular Buildings or 街景模块, or asks for a modular-style shop, townhouse, cafe, hotel or street corner.
---
# Modular Buildings the way LEGO builds it

A modular building is one building on one 32 x 32 baseplate. It has a pavement in front, three storeys that lift
off one by one, and Technic pins that lock it to its neighbours. brickcad's own SKILL.md covers the tools; this
file says what the sets do and how to do the same.

Every number here was measured in an official model or read in a named source. Every technique was built and
checked in brickcad.

## 0. What the official sets do

**Sources**
- `theme("Modular Buildings")`: 22 sets, 2007-2026.
- 15 official models from the LDraw OMR, opened with `open_model` and measured with `list_parts`, `plan` and
  `lift_off`: 10182, 10185, 10190, 10197, 10218, 10224, 10230, 10232, 10243, 10246, 10251, 10264, 10270, 10278
  and 10297.
- brickarchitect.com, "MOC'ing the LEGO Modular Building Standard", and its 2018 interview with designer
  Jamie Berard.

**Size**
- Median 2,480 parts (middle half 2,194-2,923). Since 2014: median 2,900 (2,480-3,266); the largest has 4,015.
- One baseplate 3811, 32 x 32, in 92% of sets since 2014.
- Buildings are 16 or 32 studs wide ("widths in steps of 16", BrickArchitect).

**The join**
- A 3700 (Technic brick 1 x 2 with hole) sits in the first course of each side wall: 9 studs from the front edge
  and 9 from the back, 10 studs between them. The holes are 240 LDU apart.
- One 2780 pin (Black) goes in each hole of one side only. 3700 is in 100% of sets; 2780 in 73%.
- Measured in 10185, 10190, 10218, 10224, 10232, 10243, 10246, 10251, 10264, 10278 and 10297. The first set,
  10182, differs.
- Corner buildings (10232, 10251, 10264, 10297) have the 3700s on one side and on the back.

**The pavement** (found in 10224, 10232, 10243, 10246, 10251, 10278, 10297), from the kerb inwards:
- Kerb row: five Light Bluish Grey 6636 (1 x 6) and two 3070b (1 x 1) tiles; 10278 uses four 4162.
- Drain row: Dark Bluish Grey 3069b tiles with two 2412b silver grilles.
- Then Dark Bluish Grey 2 x 2 tiles 3068b, with an 87580 jumper wherever a figure or lamp stands.
- Depth 6-8 studs: 10297 6, 10278 7, 10246 and 10224 8; 10243 has 4 plus a terrace.
- "Each official set has one lamp post" (BrickArchitect). It is 11062 White, in 100% of sets since 2014. On
  10246 it stands on a jumper, with a 3626c Trans-Clear glass and a 4740 dish.

**Storeys** (floor slab to floor slab, in plates)
- Ground 28-35, median 31: 10182 28, 10297 28, 10243 30, 10185 31, 10246 31, 10264 33, 10232 34, 10278 34,
  10251 35. 10224 Town Hall has 44.
- Upper 21-28, median 24 (8 bricks); 10232 has 34.
- "Everybody knows the modular have three floors" (Berard). A minifigure needs 5-6 bricks (BrickArchitect).

**Lift-off**
- Each storey and the roof is its own submodel, held by studs only. `lift_off` counts them: 10224 and 10264 8
  each, 10243 8-9, 10246 8-12, 10232 4-9, 10297 4-16, 10278 10-19.
- Wall tops are tiled, with free studs in runs of 2-4: 10243 16, 10246 25, 10278 14, 10224 8, 10297 6.
- A floor is one layer of big plates, partly doubled.

**Look** (renders of 10224, 10243, 10246, 10264, 10278, 10297)
- A shop on the ground floor, cornices between storeys, corbels (10246), and columns before recessed windows
  (10278).
- Flat roofs behind parapets; a mansard with dormers on 10243; two facades on corner buildings.
- Berard: "a made up street in another time ... first half of the last century", "a mash-up of Tudor next to
  Victorian next to Art Deco", "we wouldn't do rooms that they can't access".

**From `theme()`**
- Palette (share of parts): Light Bluish Grey .189, White .133, Black .109, Dark Bluish Grey .107, Tan .084,
  Reddish Brown .061, Dark Tan .034, Trans Clear .025, Dark Red .025, Dark Orange .025, Medium Nougat .020.
- Kinds: plate .226, brick .202, tile .194, curved .110, bracket/SNOT .089, window/door .067, slope .046.
- In nearly every set: 3023, 3069b, 3024, 3004, 3005, 3010, 3070b, 3068b, 6141, 3710, 3622, 6636, 3062b, 2420,
  3020, 2357, 3022, 3460, 3700, 4740, 3009, 3666, 2431, 3623, 4070. Since 2014 also 15573, 63864, 32028, 4162.
- Since 2014, bracket 99780 and windows 60592 + 60601 are in every set (of all 22: 64% and 91%).

## 1. Rules

**Do**
1. Build on one 3811 and call `reserve(cells=[[0, 0], [31, 31]], mine=True)` first. Nothing may stand past the
   side edges: the next building's wall is there.
2. Lay the pavement first, 6-8 studs deep: a kerb of 6636 and 3070b, a drain row of 3069b with two 2412b, then
   2 x 2 slabs of 3068b. Add one lamp post 11062 on an 87580.
3. Put a 3700 in the first course of each side wall at k 9-10 and 21-22, and a 2780 in the holes of one side.
4. Make each storey and the roof a submodel on the same grid, and prove each lifts off with `lift_off`.
5. Use the sets' storey heights: ground 28-35 plates (31 is the median), upper 21-28 (24 is the median).
6. Tile the wall tops, leaving 8-16 studs free in 1 x 2 runs to hold the storey above.
7. Build the facade in relief, one stud in front of the wall line: a plinth, 3062b columns before recessed
   windows, 2431 sills, `cladding` bands, and a cornice of 3665 corbels under a 2-wide plate.
8. Make the ground floor a shop: 57894 windows, 60596 doors under 3659 arches, an awning, and a sign lettered
   with `sticker`.
9. Make every room reachable, with stairs, furniture and figures.
10. Put a parapet on the roof and things on it.
11. Measure: `describe_model(like="modular")` after the first storey. At the end `check()`, `lift_off`,
    `sturdiness()`, `doorways()` and `review(like="modular")`.

**Don't**
1. Build only with long bricks and big plates. The model falls below every set on lots, shapes, small parts and
   plates.
2. Tile everything. Tiled floors, wall tops and pavement gave my first pass 39% tiles; the sets have 14-22%.
3. Leave a `slab(layers=1)` floor untied. It is one layer of plates side by side; only what lies across its
   joints holds it.
4. Decorate the side walls. Mine stood 0.6 stud past the plot.
5. Put pins in both sides, or leave the 3700s out.
6. Call `minifig` in a storey submodel without `level=`. Level 0 is the pavement.
7. Set windows flush in a flat wall with plates on top (picture: facade, "before").
8. Pave two random grey and tan rows (picture: plot, "before").

## 2. Scale, frame and order

**Frame**
- In LDU, a stud is 20, a plate 8, a brick 24; -y is up.
- `place_on_grid` cell [i, k] spans x 20i to 20i+20 and z 20k to 20k+20. `level` counts plates; the top of the
  baseplate is level 0.
- The street is at -z, so k=0 is the kerb.

**Plan lines** (as in the showcase; a 6-deep pavement works the same)

| k | Line |
|---|---|
| 0 | kerb |
| 1 | drains |
| 2-7 | slabs |
| 8 | relief line: plinth, columns, sills, window boxes, cornice |
| 9 | front wall |
| 10-30 | rooms |
| 31 | back wall |

The side walls are at i=0 and i=31.

**Levels** in the showcase:

| Storey | Levels | What lies there |
|---|---|---|
| Ground | 0-31 | plinth 0, doors 0, shop windows 3, canopy 21, awning 22, sign 27-30, wall top 30 |
| First | 31-55 | slab 31, plinth 32, windows 35, lintel band 44-47, frieze 50-53, cap 53, wall top 54 |
| Second | 55-79 | slab 55, balcony 56, windows 59, lintels 68-71, frieze 74-77, cap 77, wall top 78 |
| Roof | 79-85 | slab 79, corbels and parapet 80-83, coping 83, crown 84 |

**Order**
1. Set up: `new_model`, `new_submodel("ground.ldr")` for each storey, and `add_part("ground.ldr", at=[0, 0, 0])`
   for each. Then `reserve`. From here on, give `model=` on every call.
2. Lay the baseplate and the pavement, leaving out the lamp's jumper.
3. For each storey, from the ground up:
   1. Place the frames (doors, windows) and the 3700s.
   2. Build the columns, then `wall()` round them.
   3. Add the `cladding` bands, the cap, and the wall top.
4. Build the roof.
5. Add the lettering, `stairs` (they cut the slab above), furniture and figures.
6. Lay the floors with `paving` last, so they go round what stands there.
7. `attach` the pins, then `save_model` and measure (section 5).

## 3. Techniques

### 3.1 The plot: pavement, lamp and the side join

![Plot before and after; the x-ray shows the 3700s meeting at the seam](pictures/plot.png)

```python
G = "ground.ldr"
m.place_on_grid("3811", "Light_Bluish_Grey", [0, 0], 0, model=G)
m.place_many([["3070b", "Light_Bluish_Grey", [0, 0], 0], ["3070b", "Light_Bluish_Grey", [31, 0], 0]] +
             [{"part": "6636", "color": "Light_Bluish_Grey", "cell": [1 + 6 * n, 0], "to": [6 + 6 * n, 0], "level": 0} for n in range(5)] +
             [{"part": "3069b", "color": "Dark_Bluish_Grey", "cell": [i, 1], "to": [i + 1, 1], "level": 0} for i in (0, 2, 4, 8, 10, 12, 14, 16, 18, 20, 22, 26, 28, 30)] +
             [{"part": "2412b", "color": "Metallic_Silver", "cell": [i, 1], "to": [i + 1, 1], "level": 0} for i in (6, 24)], model=G)
m.place_on_grid("87580", "Dark_Bluish_Grey", [1, 2], 0, to=[2, 3], model=G)       # the lamp's spot
m.paving([[0, 2], [31, 7]], colors="Dark_Bluish_Grey", style="slabs", sizes=[[2, 2]], level=0,
         leave=[[[1, 2], [2, 3]]], model=G)
# lamp: attach 11062 White onto the jumper, 3626c Trans_Clear onto the post, 4740 White onto that
for k in (9, 21):                                                                  # the join, before the walls
    m.place_on_grid("3700", "Light_Bluish_Grey", [0, k], 0, to=[0, k + 1], model=G)
    m.place_on_grid("3700", "Light_Bluish_Grey", [31, k], 0, to=[31, k + 1], model=G)
```

- `wall()` closes round the 3700s; make them in the wall colour (Dark Blue worked).
- **Pins.** Last of all, a 2780 in each 3700 of one side, half in and half out: its middle on the plot's edge, as
  in 10224, 10232, 10243, 10246 and 10264. For the 3700 at [31, k], id `t`:
  `attach("2780", "Black", onto=[t], slide_to=[640, -14, 20 * k + 20], model=G)` (on the i = 0 side x = 0; -14
  is the hole's y in a 3700 at level 0). On the i = 31 side that is `offset=10`: `seats` gives the pin's free
  `slide` as [-22, -10] and [10, 22]. Plain attach puts that pin into the room (its middle at x 620); `prefer=` a
  point outside slides it to the end of its shaft, 1.6 studs past the plot (said by a `warning` and
  `past_the_plot`).
- Two plots side by side: `attach("2780", "Black", onto=[id_a, id_b], to_all=True)` - one pin through both 3700s,
  its middle at x = 640, `pin: 1` in each; 1 piece, no collisions.
- `review(like="modular")` takes a Technic pin a stud or less past a side as the join next door: no fault.
- `bring_in("neighbour.mpd", cell=[32, 0], level=0)` would set another file's building at the next plot (not
  tried here).

### 3.2 Storeys that lift off

- Every storey shares the main grid and is placed at [0, 0, 0], so a level means the same in each submodel.
- **Slab.** `slab([[0, 7], [31, 31]], "Light_Bluish_Grey", level=31, layers=1, model="floor1.ldr")`, with the
  walls on it. The front rows (k 7-8) carry the plinth and the belt course.
- **A one-layer slab holds only where tiles, walls or a plate lie across its joints.**
  - When I tiled less of the top floor, three slab plates by the stairwell came loose. The reply says so
    (`one_layer`), and `check()` names the loose ones.
  - A 3032 rug plate across the joints fixed it. Or use layers=2, the default, and count one level more.
- **Wall top.** Eight 3023 plates at [2,9], [28,9], [0,14], [0,25], [31,14], [31,25], [2,31] and [28,31] give 16
  free studs. `paving(ring, style="fewest")` tiles the rest of the ring.
- **Check.** `lift_off(["roof.ldr", "floor2.ldr", "floor1.ldr", "ground.ldr"])` must give `comes_off_up` and
  `pieces_by_itself` 1 for each storey. The showcase: held by 16 studs each (the sets: 4-19).
- **Picture.** For an exploded view, `move_part` each storey up before `render_model`, and do not save.

### 3.3 The facade in relief

![Facade before and after, both sides and a close view](pictures/facade.png)

"Before" is what an agent writes without this skill. "After" is the same storey:

```python
F1 = "floor1.ldr"
m.wall("Light_Bluish_Grey", [[0, 8], [31, 8]], 32, 1, model=F1)                     # plinth on the relief line
for i in (1, 6, 11, 16, 21, 26):                                                    # 4-wide windows, a stud back
    m.place_on_grid("60594", "White", [i, 9], 35, face="-z", model=F1)             # then attach 60603 Trans_Clear
    m.place_many([{"part": "2431", "color": "White", "cell": [i, 8], "to": [i + 3, 8], "level": 35}], model=F1)
# columns at i 0, 5, 10, 15, 20, 25, 30, 31 on k=8: 3024 LBG, five 3062b White, 6141 White, 3024 LBG
m.wall("Medium_Nougat", [[0, 9], [31, 31]], 32, 7, bricks="masonry", model=F1)      # 98283 / 15533
m.cladding(cells=[[0, 9], [31, 9]], face="-z", levels=[44, 47], part="tile", color="White", model=F1)   # lintels
m.cladding(cells=[[0, 9], [31, 9]], face="-z", levels=[50, 53], part="round", color="White", model=F1)  # frieze
m.place_many([{"part": "3034", "color": "Light_Bluish_Grey", "cell": [8 * n, 8], "to": [8 * n + 7, 9], "level": 53}
              for n in range(4)], model=F1)                                          # cap over the columns
```

**`cladding`**
- It swaps wall bricks for side-stud bricks and hangs a band on them: part="round" gives 1 x 1 round plates (a
  frieze, 24 parts here), part="tile" gives tiles.
- It stops at parts in front of the face (`stops_at`), so the band runs between the columns by itself.
- A band covers the top 20 LDU of a course and stands 8 LDU proud.

**Corbel cornice**
- One 3665 White per stud on the relief line, `face="-z"`, then 3034 plates one stud further out (k 7-8).
- A crown of 6636 and 3070b on top.

### 3.4 The shopfront

- **Windows.** 57894 frames with 57895 glass on a one-brick plinth (level 3).
- **Doors.** 60596 frames with 60623 doors at level 0, a 2431 Dark Bluish Grey step in front, and a 3659 arch at
  level 18. `doorways()`: a figure steps out of both.
- **Canopy.** Plates 4 deep (3032, 3031, a 3710 turned; k 6-9) at level 21, laid before `wall()`, their back row
  in the wall line. A 57894 at level 3 and a 3659 at 18 both end at 21, so a plate over them joins them; a plate
  over wall cells only (a 3710 between window and door) comes back in `joined_to_nothing` until the wall is up.
  `wall()` leaves the back row out of the course at 21 (`left_open`: "<the plate> stands there", levels [21, 24]),
  lays 1 x 8 plates over it at levels 22 and 23 (`plates_round_what_stands_off_the_courses`: 4) and goes on in
  bricks at 24. Rig: a 16-wide canopy over a window and a door, then `wall("Tan", cells=[[0, 9], [17, 9]],
  level=0, courses=10, model=G)` and the awning - `check()` 1 piece, no collisions; `sturdiness()` names no place
  in the canopy.
- **Awning.** On the canopy, 50950 in Dark Blue and White by turns:
  `{"part": "50950", "cell": [i, 6], "to": [i, 8], "level": 22, "face": "-z"}`.
- **Sign.** `cladding(cells=[[1, 9], [29, 9]], face="-z", levels=[27, 30], part="tile", color="Black")` lays five
  4162 tiles. Then `sticker(on=tile_id, text="LINDEN BAKERY", background="Black", ink="White", face="-z")`.
- **A taller panel did not work.** One with rows=0 at levels 24-30 stopped at the awning slopes.

### 3.5 Balconies and window boxes

- **Balcony deck.** A 3035 (4 x 8) and a 3710 on the slab's front rows (k 5-8, level 56): two studs out over the
  cornice below.
- **Balcony doors and rail.** 60596 frames with White 60623 doors behind; on the deck edge, 15332 Black fences
  and 3062b posts.
- **What `doorways()` said.** It counted the deck as standing before those doors ("0.4 studs free"), but the
  deck lies at the frame's sill; check the render.
- **Window boxes.** A 3710 Reddish Brown under each window on the relief line, with 33291 flowers on its two
  middle studs only. On the end studs, the flower tabs reach into the columns.

### 3.6 The corner building

![Corner: the kerb turns, an entrance in a notch under a round column, a mansard](pictures/corner.png)

- **Pavement.** It runs along both streets: kerb at k=0 and at i=0, drains at k=1 and i=1, and `paving` in both
  arms.
- **Entrance.** It sits in a 4 x 4 notch: `wall(..., openings=[{"cells": [[8, 8], [11, 11]], "levels": [0, 30]}])`.
  Two short walls close it, with a door on one face and a window on the other.
- **Column.** The corner above stands on ten 3941 White and a 3022. `slab(..., layers=2)` spans the notch.
- **Mansard.** `roof("Dark_Bluish_Grey", cells=[[8, 8], [23, 23]], level=32, pitch=[75, 33], hip=True, eaves=1)`
  laid 67 parts. Result: 1 piece, no collisions.
- **The join.** The 3700s go on the side that meets a neighbour and on the back.

### 3.7 Roofs and roof terraces

- **Edge.** A slab of Dark Bluish Grey plates, the corbel row, then a one-course parapet `wall(..., 80, 1)`, coping
  and crown.
- **On the roof:**
  - a chimney (3003 Reddish Brown and a 3062b pot);
  - a water tank (two 3941 on 3062b legs, a 4032a lid);
  - a skylight 60806;
  - an AC unit (3003 with 2412b);
  - an antenna 3957;
  - planters;
  - a table with 4079 chairs.
- **Leave space.** Plants spread past their stud; keep them a stud from the parapet.

### 3.8 Stairs and interiors

![Storeys lifted off; ground and first floor from above](pictures/showcase_storeys.png)

**Stairs**
- `stairs([28, 29], "-z", to_level=32, level=0, width=2, color="Reddish_Brown", model="ground.ldr")` laid 11 steps
  over 12 studs. It cut the stairwell in floor1.ldr's slab and laid the cut plates again.
- `stairs([26, 18], "+z", to_level=56, level=32, ..., model="floor1.ldr")` laid 8 steps, beside the first flight
  as a switchback.

**Rooms**
- Shop: a counter (3008 and 4162), a bread shelf, an oven, café tables (3941, 4032a, 3068b) and 4079 chairs.
- Above: a sofa, a bookcase, a kitchen, a bed (2456 and 87079), a wardrobe, a desk.

**Floors and figures**
- `paving(..., style="fewest")` lays wood floors in Reddish Brown or Medium Nougat; the café has a White and
  Black checker.
- `minifig(seat=chair_id)` seats a figure, looking away from the chair's back. A 4079's `face=` is where its back
  goes: `place_on_grid("4079", ..., face="+z")` seats a figure looking -z, to the street; `face="-z"`, it looks
  +z. A standing figure's `face=0` looks -z (90: -x, 180: +z, 270: +x).
- **Render interiors from lat 70 or more,** with `hide=` on the storeys above. At lat 55 the front wall hides the
  first 8 studs of the shop.

### 3.9 The showcase: Linden Street Bakery

![Linden Street Bakery, my own design, from both front corners](pictures/showcase.png)

**The building**
- 32 x 32, three storeys and a roof terrace.
- Ground floor: a Dark Blue bakery and café.
- Upper floors: Medium Nougat masonry flats with White columns, Light Bluish Grey cornices and a balcony.

**What it took**
- 1,681 parts in 4 submodels; 31.7 bricks (30.4 cm) high; about 2.35 kg.
- One script of about 300 lines, run in six passes. A late change replays fast.

**How it measured**
- `check()`: 1 piece.
- `lift_off`: every storey comes off whole on 16 studs.
- `sturdiness()`: "holds". The weakest place is the first flight of stairs, on 2 studs over a seam (safety
  1.95).
- `review(like="modular")`: nothing to fix (the joining pin counts as the join next door).
- `describe_model(like="modular")`: within the 14 sets on 10 of 14 measures.

**Passes**
- Pass 1: 1,842 parts, within on 7 (tiles 0.387, plates 0.069).
- Fewer tiles and more details: within on 10.
- Taking off the side dentils: tiles 0.219, over the sets' 0.216.
- Tiling only the top flat's front room: back to 10 of 14.

**Still below every set:**
- lots per 100 parts: 12.1 (sets 12.3-22.2);
- shapes per 100: 5.4 (6.1-12.0);
- share of 1 x 1 and 1 x 2 parts: 0.423 (0.489-0.609);
- plates: 0.122 (0.139-0.246).

Review names what the sets use and I hardly did: 3004 (50.8 per 1,000 in theirs, 8.6 here), 3623, 32028, 4070,
54200, 63864, 2357, 2420, 15573 and 3021.

## 4. Parts

| Part | Name | Colours | What for |
|---|---|---|---|
| 3811 | Baseplate 32 x 32 | Light_Bluish_Grey | the plot |
| 6636 | Tile 1 x 6 | Light_Bluish_Grey | kerb |
| 3070b | Tile 1 x 1 with Groove | Light_Bluish_Grey | kerb ends |
| 4162 | Tile 1 x 8 | Light_Bluish_Grey, Black | kerb (10278); sign band |
| 3069b | Tile 1 x 2 with Groove | Dark_Bluish_Grey | drain row |
| 2412b | Tile 1 x 2 Grille | Metallic_Silver, Light_Bluish_Grey | drains; oven, AC unit |
| 3068b | Tile 2 x 2 with Groove | Dark_Bluish_Grey, White, Black | pavement; checker floor |
| 87580 | Plate 2 x 2 with 1 Centre Stud | Dark_Bluish_Grey | lamp's or figure's spot |
| 11062 | Lamppost 2 x 2 x 7 | White | the lamp post |
| 3626c | Minifig Head with Hollow Stud | Trans_Clear | lamp glass |
| 4740 | Dish 2 x 2 Inverted | White | lamp top |
| 3700 | Technic Brick 1 x 2 with Hole | Light_Bluish_Grey, Dark_Blue | side join |
| 2780 | Technic Pin with Friction | Black | the join, one side |
| 3062b | Brick 1 x 1 Round | White, Light_Bluish_Grey | columns, posts |
| 6141 | Plate 1 x 1 Round | White | capitals |
| 3024 | Plate 1 x 1 | Light_Bluish_Grey | column bases |
| 3665 | Slope Brick 45 2 x 1 Inverted | White | corbel cornice |
| 3034 | Plate 2 x 8 | Light_Bluish_Grey | cornice, storey cap |
| 3023 | Plate 1 x 2 | Light_Bluish_Grey | free studs on wall tops |
| 2431 | Tile 1 x 4 with Groove | White, Dark_Bluish_Grey | sills; door steps |
| 98283 | Brick 1 x 2 with Embossed Bricks | Medium_Nougat, Sand_Green | masonry |
| 15533 | Brick 1 x 4 with Embossed Bricks | Medium_Nougat, Sand_Green | masonry |
| 60594 | Window 1 x 4 x 3 | White | upper windows |
| 60603 | Glass for Window 1 x 4 x 3 | Trans_Clear | its glass |
| 60593 | Window 1 x 2 x 3 | White | narrow windows |
| 60602 | Glass for Window 1 x 2 x 3 | Trans_Clear | its glass |
| 60592 | Window 1 x 2 x 2 | White | back windows |
| 60601 | Glass for Window 1 x 2 x 2 | Trans_Clear | its glass |
| 57894 | Window 1 x 4 x 6 Frame | White | shop windows |
| 57895 | Glass for Window 1 x 4 x 6 | Trans_Clear | its glass |
| 60596 | Door 1 x 4 x 6 Frame | White | shop and balcony doors |
| 60623 | Door 1 x 4 x 6 with 4 Panes | Dark_Blue, Dark_Red, White | doors |
| 3659 | Arch 1 x 4 | White | over doors |
| 50950 | Slope Brick Curved 3 x 1 | Dark_Blue, White | striped awning |
| 3710 | Plate 1 x 4 | Reddish_Brown, Dark_Blue | window boxes; canopy |
| 33291 | Plate 1 x 1 Round with Tabs | Magenta, Yellow, Red, White | flowers |
| 15332 | Fence Spindled 1 x 4 x 2 | Black | balcony rail |
| 3941 | Brick 2 x 2 Round | White, Reddish_Brown | corner column; tables, tank |
| 4079 | Minifig Seat 2 x 2 | Dark_Blue, Reddish_Brown, Dark_Red | chairs |
| 60806 | Window 4 x 4 x 3 Roof | White | skylight |
| 3032 | Plate 4 x 6 | Light_Bluish_Grey, Dark_Red | slab; rug tying slab joints |
| 15573 | Plate 1 x 2 with 1 Centre Stud | Light_Bluish_Grey, Tan | half-stud steps (sets use it) |
| 32028 | Plate 1 x 2 with Door Rail | Light_Bluish_Grey, White | trim (sets use it) |
| 63864 | Tile 1 x 3 | Light_Bluish_Grey, White | trim (sets use it) |
| 99780 | Bracket 1 x 2 - 1 x 2 Up | Light_Bluish_Grey, Black | SNOT, in every set since 2014 |

## 5. Check your model

**Calls**
1. `check()`: 1 piece, no collisions, nothing isolated.
2. `lift_off([top storey first, ..., "ground.ldr"])`: each storey comes off up in 1 piece, on about 8-16 studs.
3. `sturdiness()`: "holds" or better.
4. `doorways()`: a figure steps out of every street door.
5. `review(like="modular")`: clear its must_fix.
6. `describe_model(like="modular")`: after the first storey, and again at the end. Its findings are under
   `style`: `style.outside_what_any_of_them_does` (each measure outside every set, with what the sets do) and
   `style.their_parts_little_used_here`.
7. `render_model`: from both front corners, a close view, and inside with `hide=`.

**`describe_model(like="modular")` against the 14 official buildings**

| Measure | Sets: full range | Sets: middle half | Showcase |
|---|---|---|---|
| lots per 100 parts | 12.3-22.2 | 14.7-20.9 | 12.1 |
| shapes per 100 parts | 6.1-12.0 | 8.4-10.1 | 5.4 |
| share of 1 x 1 / 1 x 2 | 0.489-0.609 | 0.519-0.581 | 0.423 |
| tiles | 0.143-0.216 | 0.167-0.204 | 0.207 |
| plates | 0.139-0.246 | 0.173-0.219 | 0.122 |
| bricks | | 0.193-0.247 | 0.377 |
| curved | | 0.083-0.119 | 0.132 |
| slopes | | 0.033-0.055 | 0.034 |
| bracket / SNOT | | 0.051-0.068 | 0.037 |
| windows / doors | | 0.039-0.065 | 0.033 |
| sideways | 0.036-0.195 | 0.048-0.136 | 0.041 |
| parts per stud² | | 1.63-2.31 | 1.6 |
| colours over 2% | | 8-10 | 7 |
| share of top colour | | 0.192-0.251 | 0.285 |

- Full ranges are as the replies quoted them; middle halves are from the reply for 10246.
- High bricks and low plates mean walls of long bricks. `wall(..., bands=[{"plates": 1, "after": 3, "color":
  "Tan"}])` lays a plate course (not tried here); 1 x 2 parts add variety.
- These numbers count parts; the renders decide.

## 6. Limits

- **Not built here:** a 45° corner (no tool for it), dormers, SNOT tile lettering (`sticker` instead), two
  16-wide houses on one plate, `bring_in` of a neighbour.
- **Meant, though flagged:** `doorways()` counts a balcony deck at the sill as an obstacle.
- **Hidden in renders:** the pins inside the 3700s; an x-ray (`highlight=`, `others="fade"`) shows only the
  bricks.
- **The fast tools pull away from the sets' style.** wall() with long bricks, slab() of big plates and paving
  "fewest" give few lots and few small parts. A set's variety is hundreds of 1 x 2 parts placed one by one.
- **Few sets behind some facts.** The pavement, storey and lamp facts come from 7-11 sets, not all 22. The
  2007-2012 sets differ most.
