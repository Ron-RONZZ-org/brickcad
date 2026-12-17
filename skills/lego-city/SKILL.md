---
name: lego-city
description: Building in the style of LEGO's official City sets (城市组) with brickcad - 6-wide cars on vehicle bases, trucks and fire engines on a wide chassis, open-backed stations, shops and houses whose floors lift off, the street with road plates, pavement and furniture, and minifigures at work. Use it when a brief names City or 城市组, or asks for one of its typical subjects (police or fire station, shop, garage, car, van, truck, fire engine, street scene at minifigure scale).
---
# City the way LEGO builds it

Sources: `theme("City")` (Rebrickable tables, read December 2026); the 71 official City models of brickcad's
OMR corpus, measured per submodel with `describe_model`; web pages, linked where used; my rigs, measured with
`check`, `sturdiness`, `physics`, `drive_out`, `lift_off`. The ground finish comes from lego-berkeley's City
guide (`CITY_STYLE.md`): §3e gives its rules in short - the credit is theirs.

## 0. What the official sets do

**The theme in numbers** (`theme("City")`): 825 sets 2005-2026, median 178 parts (middle half 48-378).
Since 2015 (`theme("City", since=2015)`): 558 sets, median 173 (middle half 49-384). Biggest sub-themes
since 2015: Police 100 sets, Fire 55, Construction 46, Traffic 40, Airport 18, Jungle 17, Space 16, Arctic 16.
- Palette since 2015 (share of parts): Black .197, Light_Bluish_Grey .147, White .123, Dark_Bluish_Grey .116,
  Red .065, Yellow .039, Blue .035, Tan .026, Orange .022, Reddish_Brown .018, Dark_Blue .016.
- City/Fire since 2018 (44 sets): Red .204, Black .16, Light_Bluish_Grey .148, Dark_Bluish_Grey .12,
  White .087, Trans_Light_Blue .033, Blue .029, Tan .028, Trans_Dark_Blue .026, Trans_Orange .025, Yellow .021,
  Reddish_Brown .021, Bright_Light_Yellow .017.
- City/Police since 2018 (71 sets): Black .168, Light_Bluish_Grey .145, White .134, Dark_Bluish_Grey .129,
  Blue .089, Red .046, Dark_Blue .039.
- Kinds since 2015: plates .199, tiles .148, curved .148, brackets/SNOT .101, bricks only .096, slopes .089,
  Technic .073, windows/doors .041. Printed parts only .015: City decorates with stickers.
- In most sets since 2015 (share of sets): 3023 .81, 3020 .68, 98138 .68, 3069b .67, 2412b .65, 3710 .62,
  3022 .62, 15068 .62, 3829c01 .60, 85984 .59, 3795 .58, 6141 .56, 3666 .55, 2431 .54, 3021 .53, 54200 .51;
  fewer: 48336 .36, 99780 .32, 30414 .30, 11211 .29. Parts that mark
  City (times likelier than in LEGO at large): 71771 road slope 25x, 11209 tyre 14x, 19220 radio 12x.

**Vehicles** (measured on each submodel):
- Cars are **6.0 studs wide** over the mudguards: 7902 Doctor's Car (2006) 6.0 x 12.8 studs, 155 LDU high;
  7731 Mail Van (2008) 6.0 x 10.9, 165 LDU; 4436 Patrol Car (2012) 6.0 x 13.6, 126 LDU; 60001 Fire Rescue
  (2013) 6.0 x 14.4, 137 LDU; 60054 Light Repair Truck (2014) 6.0 x 15.8, 142 LDU. Only the off-roader 7942
  Off Road Fire Rescue (2007) is 7.0. A 6-stud body with mudguards reaching 7 is the fans' City rule too
  ([Eurobricks](https://www.eurobricks.com/forum/forums/topic/202882-7-stud-cars-in-lego-city)); 8 wide is
  Speed Champions since 2020 ([Brick Fanatics](https://www.brickfanatics.com/lego-speed-champions-upgrading-the-scale)), not City.
- **4436 Patrol Car** (97 parts), the classic recipe: vehicle base 52036 (4 x 12; Dark_Bluish_Grey in .953 of
  its City uses, 2005-2023), two 6157 wheel holders 160 LDU (8 studs) apart, 6014 rims + 87697 tyres, four
  50745 mudguards on the base's outer studs (they make 4 into 6 wide), 52501 sills, 3710 + 30413 door tops,
  3829c01 steering, 57783 windscreen front and back, a 98281 roof 9 plates over the base top, 52038 brackets
  at both ends carrying lights sideways, 2412b grille. Open sides, no doors; tyre bottom to roof 126 LDU.
- Newer bases (`theme("City", part=...)`): 65202 (6 x 10, Black only, 2020-2025, e.g. 60242 Police Highway
  Arrest, 60256 Racing Cars), 28324 (6 x 12, 2017-2024). Newer wheels 11208 + 11209 (2013-2026).
- **Trucks** are 7.0-9.9 studs wide with mirrors, 17.6-26 long, 194-283 LDU high: 7638 Tow Truck (2009)
  7.7 x 20.0; 4432 Garbage Truck (2012) chassis 8.8 x 19.4, 206 LDU; 60018 Cement Mixer (2013) 8.8 x 23.9;
  3221 LEGO Truck (2010) 9.8 x 24.8; 60059 Logging Truck (2014) 9.3 x 25.8.
- **60216 Downtown Fire Brigade** (2019, 943 parts), its fire engine: 8.0 x 17.6 studs, 194 LDU. A 2 x 16
  plate spine (4282), pairs of 4488 at the front and 2926 at the rear tandem, 6014 + 87697, 50745 over the
  front axle, a cab of 1 x 2 bricks with 87552 Trans_Light_Blue panels as side windows, a 4176 windscreen, two
  52031 roof wedges, a light bar, 32028 door rails, a Bright_Light_Yellow 3460 stripe, a 19220 radio.

**Buildings**:
- 7641 City Corner (2009, 485 parts): pizza shop 16.2 x 14.6 studs, 512 LDU high; ground floor of 60596
  1x4x6 frames with 57895 glass and a door; 60594 1x4x3 windows upstairs; floor plates 160 LDU (20 plates)
  apart; open back. 60216's station: 28 x 14 studs, 767 LDU for three storeys. 7997 Train Station (2007):
  18 x 36.6 studs, 680 LDU. Every building I opened is open at the back.
- 60316 Police Station (2022): 668 pieces, three floors, 27 x 28 x 24 cm (LEGO's listing, via a search
  page). 60320 Fire Station (2022): a "very shallow" main building beside a far larger garage, floors "quite
  empty", roller doors ([Brickset review](https://brickset.com/reviews/set-60320-1)). City's designers hold canopies on two studs so
  they lift off to reach the figures ([New Elementary](https://www.newelementary.com/2025/12/new-lego-city-january-2026-moulds.html)).

**What City does not do**: cars wider than 6 (7 off-road); closed backs; plain-brick walls (bricks are .096
of parts since 2015); deep, full interiors; printed detail (.015) where a sticker does.

## 1. Rules

Do:
1. Car: a 4-wide body on a 52036 base; four 50745 mudguards make it 6.0 studs; wheelbase 8 studs; 12-16 long.
2. Truck or fire engine: `chassis(kit="wide")`, 6-wide body, 7-9 wide with mudguards, 17-26 long, ~194 LDU high.
3. Wheels: 6014b + 87697 (the rim in .33 of City sets; Rebrickable counts 6014 with it) on 6157 (car)
   or 4488 / 2926 (truck).
4. Glass in Trans_Clear, Trans_Light_Blue or Trans_Brown: 57783 on cars, 4176 on trucks, 87552 side panels.
5. Lights are 1x1 round tiles/plates (98138, 6141): Trans_Clear front, Trans_Red back, Trans_Orange sides,
   Trans_Dark_Blue + Trans_Red beacons on police and fire roofs; hang them sideways on 52038 / 99780.
6. A driver sits on 4079 or in the base's recess, reachable from the open side.
7. Buildings: open back; one submodel per storey and one for the roof, each lifting off (`lift_off`).
8. A shop storey is 20 plates; a fire-engine bay needs an opening 8 wide and up to level 27 for a 194-LDU truck.
9. Place door and window frames first (60596 + 60616b, 60594 + 60603), then `wall()` round them.
10. Break up every wall: a plate band every 2-3 courses, tile bands by `cladding()`, frames, a sill;
    keep bricks under 20 % of all parts (official City: 0.013-0.202).
11. Name the building: a 1 x 8 brick on the roof edge with `sticker(..., text=...)`.
12. Street: 69958 road plates with 87079 tiles in their cut-outs, Light_Bluish_Grey pavement, furniture on the
    studs before the paving, a lawn of Green plates with plants.
13. Fire = Red with Black, greys, White and a Bright_Light_Yellow stripe; Police = White, Black, Blue on greys.
14. Figures at work: firefighters in 3834 helmets, the chief in a Red one, an officer on an office chair.

Don't:
15. Don't build a car of bricks on a generic chassis with a studded roof (the red one in the §3a picture).
16. Don't stack plain bricks for a whole storey with no bands, sills or frames (left in the §3c picture).
17. Don't pave a floor once a storey stands over it: `paving` tiles the top free studs - the storey's roof.
18. Don't place 52036 with `place_on_grid` (it refuses); use `add_part(..., turn="y90")`.
19. Don't fill rooms: three or four props each is City.

## 2. Scale, frame and order

brickcad's frame: 1 stud = 20 LDU, plate 8, brick 24; levels count plates up from y = 0, up is -y; cell
[i, k] has its centre at x = 20i + 10, z = 20k + 10. Vehicles face -z (k = 0 is the front bumper).
`render_model` lon 0 looks from the -z side.

| Subject | Official (measured) | My rigs and showcase (measured) |
|---|---|---|
| Car | 6.0 x 10.9-15.8 studs, 106-165 LDU | 6.0 x 15.0 studs, 126 LDU |
| Fire engine | 8.0 x 17.6 studs, 194 LDU (60216) | 7.0 x 12.0 studs, 194 LDU |
| Shop storey | 20 plates (7641) | 20 plates; fire station ground 30, upper 18 |
| Building | 16 x 15 to 28 x 14 studs, 512-767 LDU | 16 x 12 on a 32 x 32 site, 528 LDU with antenna |

Order that works:
1. Vehicles first, each in its own submodel (`new_submodel("firetruck.ldr")`): chassis or base, cab, body,
   lights, glass, roof; then `check(model=...)`.
2. Site: 16 x 16 plates (91405) at level 0; door and window frames; `wall()`; pave the ground floor.
3. Upper storey: `new_submodel("floor1.ldr")`, `add_part("floor1.ldr", at=[0, 0, 0])`, then `slab`, frames,
   `wall(model="floor1.ldr")`, `cladding`, props; then the roof submodel the same way.
4. Street furniture on the bare studs, then `paving` round it; road plates; lawn, `tree`, `scatter`.
5. Vehicles in place: `add_part("firetruck.ldr", at=[x, -22 - 8*R, z])` (R = level of the surface's top).
6. Figures: `minifig(seat=...)` or standing; `loose_on_purpose` for vehicles, standing figures, road plates.
7. `check`, `drive_out`, `lift_off`, `sturdiness`, `describe_model(like="city")`, `review(like="city")`,
   `render_model`; `save_model` after every step worth keeping.

## 3. Techniques

### a) The City car: vehicle base, mudguards, lamps on side studs

![before and after](pictures/car_before_after.png)

Red: what an agent builds without this skill - `chassis(kit="classic")`, 2 x 4 bricks, a studded roof, no
lights. Blue: a pickup of our own on the running gear City cars share (52036 base, 6157 holders, 6014b + 87697,
50745 mudguards): 69 parts with its driver, 6.0 x 15.0 studs, 126 LDU; `check` clean, `sturdiness` "holds",
`physics` stands. Base on cells i 1..4, k 1..12; mudguards out to i 0 and 5; the ends hang over to k 0 and 13:

```python
BODY, TRIM, LAMPS = "Blue", "White", ("Trans_Orange", "Trans_Orange")  # §3f: "Red", "White", ("Trans_Red", "Trans_Dark_Blue")
base = J(m.add_part("52036", "Dark_Bluish_Grey", at=[60, 0, 140], turn="y90"))["id"]  # base top = level 0
for z in (60, 220):  # axles 8 studs apart
    h = J(m.attach("6157", "Black", onto=[base], prefer=[60, 0, z]))["id"]
    for x in (0, 120):
        rim = J(m.attach("6014b", "Light_Bluish_Grey", onto=[h], prefer=[x, 5, 0]))["id"]
        m.attach("87697", "Black", onto=[rim])
P = lambda part, col, cell, lv, **kw: J(m.place_on_grid(part, col, cell=cell, level=lv, **kw))["id"]
for i, k, t in ((2, 2, 90), (3, 2, 270), (2, 10, 90), (3, 10, 270)):
    P("50745", BODY, [i, k], 0, turn=t)  # mudguards: 6 wide
DG, LG = "Dark_Bluish_Grey", "Light_Bluish_Grey"
for part, col, cell, lv, to, face in (  # from cell to `to`, underside at level lv
        ("3031", BODY, [1, 0], 3, [4, 3], ""), ("2877", LG, [2, 0], 0, [3, 0], "-z"),  # bonnet plate, grille
        ("93606", BODY, [1, 0], 4, [2, 3], "+z"), ("93606", BODY, [3, 0], 4, [4, 3], "+z"),  # bonnet
        ("3004", DG, [2, 4], 0, [3, 4], ""), ("92593", BODY, [1, 4], 3, [4, 4], ""),  # dash
        ("3823", "Trans_Clear", [1, 4], 4, [4, 5], "-z"), ("3829c01", "Black", [2, 5], -2, None, ""),
        ("63864", DG, [1, 5], 0, [1, 7], ""), ("63864", DG, [4, 5], 0, [4, 7], ""),  # sills
        ("3010", DG, [1, 8], 0, [4, 8], ""), ("3032", BODY, [1, 8], 3, [4, 13], ""),  # cab back, bed floor
        ("4865b", BODY, [2, 13], 4, [3, 13], "+z"), ("3032", BODY, [1, 4], 10, [4, 9], ""),  # tailgate, roof
        ("87079", TRIM, [1, 4], 11, [4, 5], ""), ("87079", TRIM, [1, 7], 11, [4, 8], ""),
        ("2431", TRIM, [1, 9], 11, [4, 9], ""), ("3069b", "Black", [2, 6], 11, [3, 6], "")):
    P(part, col, cell, lv, to=to, face=face)
for k, lamp, up in ((0, "Trans_Clear", -1), (13, "Trans_Red", 1)):  # lamp blocks under the end rows
    for i in (1, 4):
        P("98138", lamp, [0, 0], 0, on=P("47905", "Black", [i, k], 0), up=[0, 0, up])  # on the outer stud
    P("3710", DG, [1, k], -1, to=[4, k])  # bumper
P("98138", LAMPS[0], [1, 6], 11); P("98138", LAMPS[1], [4, 6], 11)  # beacons
for i in (1, 3):  # rear window (at k 8 it hits the driver's hair)
    m.attach("60601", "Trans_Clear", onto=[P("60592", BODY, [i, 9], 4, to=[i + 1, 9], face="+z")])
for i, f in ((1, "-x"), (4, "+x")):  # bed sides, a stripe on their studs, rails
    P("2431", TRIM, [0, 0], 0, to=[3, 0], on=P("30414", BODY, [i, 10], 4, to=[i, 13], face=f))
    P("2431", TRIM, [i, 10], 7, to=[i, 13])
P("3069b", "White", [0, 0], 0, to=[1, 0], on=P("99781", DG, [2, 13], 2, to=[3, 13], face="+z"))  # number plate
m.attach("2585", LG, onto=[P("2584", "Black", [2, 10], 4)])  # hose reel
m.minifig(cell=[2, 6], level=-2, sitting=True, face=0, torso=TRIM, legs="Dark_Blue")
```
The driver sits on the recess's own studs (level -2) and joins the base; at level -1 he joins nothing. The
steering stand stands in the recess too; its wheel still reaches level 3.8, so no plate covers k 5 at level 3.
The tyre centre is 5 LDU under the base top and the tyre radius 25 LDU: on a surface whose top is y = S put the
car at `add_part(car, at=[x, S - 30, z])`.

![close view](pictures/car_close.png)

### b) The fire engine: wide chassis, brick cab, curved roof with beacons

```python
ch = J(m.chassis(cells=[[0, 0], [5, 11]], kit="wide", color="Dark_Bluish_Grey", guard_color="Red", model=FT))
T = ch["top_level"]      # 6; tyres' bottom at y = 22; "50745 32 LDU over the top of 4488 as in 102 official uses"
```
Cab k 0..4: 3009 Red front at T and T+3 (`sticker(..., draw=[{"rect": ...}, {"circle": ...}])` paints grille
and headlights); 3010 sides; 3829c01 at [2,1]-[3,1]; seat 4079 [2,3], `face="+z"` (`face=` is where its back
goes: the driver looks -z, at the wheel); 4176 Trans_Clear [0,0] at T+6; 87552 Trans_Light_Blue only at k 3..4
(at k 1..2 they hit the windscreen) with 3005 pillars at k 2; a 52031 Red roof at T+12, beacons on its four top
studs (found with `connectors(id, detail=True)`). Body k 5..11: 3009 lockers with a 3666 Bright_Light_Yellow
stripe at T+3, a 3958 deck at T+7, hose reel 3941 + 4032a, 2412b, 48336 grab handles,
54200 at the deck corners, 98138 Trans_Red tail lights. 77 parts, 7.0 x 12.0 studs, 194 LDU - shorter than
60216's 17.6 because the bay is 12 deep; a full-length engine wants a bay 18-20 deep. Place it with
`add_part(FT, at=[40, -22 - 8*2, 260])` on the tiled bay floor (top level 2); `drive_out(id, toward="-z")`
says "it drives 42 studs -z clear of everything".

### c) The open-backed building with lift-off floors

![before and after](pictures/shop_before_after.png)

Left: a box of plain red bricks with holes and a flat lid. Right: the City shop (rig: 26 studs hold each
storey; `lift_off` says "each comes off straight up, the top one first"). Ground: 1x4x6 frames placed first
(60596 White with a 60616b door, another with 57895 display glass), a Tan `wall()` round them on the front and
sides only, a counter and a baker. Upper storey in its own submodel, 20 plates up:
`slab(cells, "Dark_Bluish_Grey", level=19, model="floor1.ldr")`, 60594 + 60603 windows,
`wall(..., level=21, courses=5, model="floor1.ldr")`. Roof submodel: a slab and a 1 x 8 sign brick with
`sticker(sign, text="BAKERY", background="White", ink="Dark_Red", face="-z")`.

![open back](pictures/shop_open_back.png)

### d) Breaking up walls: bands, cladding, frames

`wall("Red", cells=[[0, 14], [15, 14]], level=1, courses=9, bands=[{"courses": [0, 0], "color":
"Dark_Bluish_Grey"}, {"plates": 1, "after": 2, "color": "Dark_Bluish_Grey"}, {"plates": 1, "after": 5,
"color": "Dark_Bluish_Grey"}, {"plates": 1, "after": 8, "color": "White"}], openings=[{"cells": [[1, 14],
[8, 14]], "levels": [1, 27]}])` gives a 30-plate storey: a plinth course, three plate bands, an 8-wide bay.
Then `cladding(cells=<the wall's line>, face="-z", levels=[21, 24], part="tile", color="White")` turns those
courses' bricks into 87087 / 11211 / 30414 and hangs tiles on them. The levels must span at least one course
(`[47, 50]`, not `[47, 47]`). Never clad the course over a wide opening: split into side-stud bricks it no
longer bridges. In the showcase the brick share went 0.434 -> 0.296 (bands) -> 0.192 (cladding, frames, details).

### e) The street (ground rules after lego-berkeley's CITY_STYLE.md)

Their rules in short: roads on 16 x 16 Dark_Bluish_Grey road plates (69958) with 2 x 4 (87079) or 1 x 4
(2431) tiles as markings; level changes by the road slope 71771 (or 93606 + 61678), never a raw step; lawns
of stud-up Green plates with plants; pavements of 2 x 2 Light_Bluish_Grey tiles, 1 x 8 kerb tiles (4162).
Measured on 69958 laid at cell [0, 0], level 0 (`connectors(id, detail=True)`): 2 plates thick, its 64 studs a
plate down (level 1) in twelve cut-outs - four of 2 x 4 across the middle (k 7..8 at i 2..5 and 10..13; i 7..8 at
k 2..5 and 10..13) and eight of 1 x 4 along the edges (k 0 and 15 at i 2..5 and 10..13; i 0 and 15 at k 2..5 and
10..13). An 87079 in a middle cut-out (`place_on_grid("87079", "White", cell=[2, 7], level=1, to=[5, 8])`, 8
studs) or a 2431 in an edge one (4 studs) sits flush: top level 2, as high as a tile on a 91405 plate; elsewhere a
tile at level 1 collides (depth 8). An 87079 across the edge cut-outs of two road plates side by side
(`cell=[15, 2], to=[16, 5]`) joins them, 4 studs each. `plan(level=1)` draws the twelve cut-outs as `o`
(free studs) and the rest of the plate as `#`; `paving([[0, 0], [15, 15]], colors="White", level=1, sizes=[[2, 4]])`
over one plate lays them as the sets do - an 87079 in each middle cut-out, a 2431 in each edge one (12 tiles,
no collisions, 1 piece). Or lay them one by one with `place_many`. Road plates, joined or not, are a
loose piece beside the site: mark the plates `loose_on_purpose`.
Furniture before paving: lamp 2039 Black + 4740 shade (`attach`); signal of 3062b x 4 and three 87087 Black with
`face="-z"`, a 6141 Trans_Red / Trans_Orange / Trans_Green `on=` each; bench of 3005 legs and a 6636 seat;
hydrant 3062b + 4589 Red; then `paving(cells, colors="Light_Bluish_Grey", style="fewest")`. A 2 x 4 tile across
the seam of two 91405 plates joins them; lawn plates (41539) across the other seam join the back half.

### f) Showcase: Riverside Fire Station (own design)

![showcase](pictures/showcase_views.png)
![open](pictures/showcase_open.png)

531 parts on 32 x 48 studs (a 32 x 32 site plus two road plates), 22 bricks high: a two-storey station with
one bay (ground storey 30 plates, upper 18, roof), an office, a crew room with bed and kitchen (92410 + 4533,
4599b tap), a roof with sign, siren, AC unit, solar slopes and rails; the fire engine (77 parts) in the bay; the
chief's car (59: §3a's in red, no driver) on the plaza; road, pavement, lamp, signal, bench, hydrant, lawn,
tree; four figures. `check`: no collisions, nothing isolated; `review(like="city")` ok once the vehicles,
standing figures and road plates are marked loose; the fire engine's `drive_out` clear; `lift_off`: roof, then
floor1 (38 studs each); `sturdiness`: no weak seam (`weakest` empty); the parked vehicles, marked loose, are
listed apart and tip at 0.28-0.42 N as any loose car does. What it took, against the official City models of
`describe_model(like="city")`:

| Version | Size | Outside every official model |
|---|---|---|
| first: plain walls, truck, street | 359 parts | shapes/100 17.4, sideways 0.011, plates 0.109, bricks 0.434, slopes 0.003, SNOT 0 |
| then plate bands, cladding, roof detail | 394 parts | shapes/100 18.1, sideways 0.026, bricks 0.296, slopes 0.003 |
| then chief's car, road, props | 492 parts | shapes/100 18.6, bricks 0.231 |
| then cladding on the sides, props | 513 parts | shapes/100 20.4 |
| last: one-off details (jumpers, clips, 3660, 2877, 4070, 99780); the chief's car since swapped for §3a's | 531 parts | none: shapes/100 23.4 (official 23.3-48.2), bricks 0.193 (0.013-0.202) |

## 4. Parts

| Part | Name | Colours | What for |
|---|---|---|---|
| 52036 | Car Base 4 x 12 x 0.667 | Dark_Bluish_Grey, White | the classic car's floor |
| 65202 | Car Base 6 x 10 with Recessed Centre | Black | the 2020s car floor |
| 6157 | Plate 2 x 2 with 2 Wheel Pins | Black, Light_Bluish_Grey, Dark_Bluish_Grey | car axles |
| 4488 | Plate 2 x 2 with 1 Wheel Pin | Black, Light_Bluish_Grey | truck axles |
| 2926 | Plate 1 x 4 with 2 Wheel Pins | Black | rear tandem |
| 6014b | Wheel Rim 12 x 11 with Notched Hole | Light_Bluish_Grey, White, Black | the City wheel |
| 6014 | Wheel Rim 12 x 11 | Light_Bluish_Grey, White, Black | the same rim, round hole |
| 87697 | Tyre 12/40 x 11 | Black | the City tyre |
| 50745 | Car Mudguard 4 x 2.5 x 2 | Dark_Bluish_Grey, White, Black, Red, Yellow, Blue | arches, 4 -> 6 wide |
| 52501 | Slope 45 6 x 1 Double Inverted | Dark_Bluish_Grey, White, Black, Red, Blue, Yellow | car sills |
| 30413 | Panel 1 x 4 x 1 | White, Light_Bluish_Grey, Black, Red, Yellow | car door tops |
| 52038 | Bracket 2 x 4 x 0.667 with Front Studs | Dark_Bluish_Grey, White, Red, Yellow, Black | bumpers with lamps |
| 3829c01 | Car Steering Stand and Wheel | White, Light_Bluish_Grey, Yellow, Red, Blue, Black | every cab |
| 57783 | Windscreen 3 x 4 x 1.333 | Trans_Clear, Trans_Light_Blue, Trans_Brown, Trans_Black | car glass |
| 4176 | Windscreen 2 x 6 x 2 | Trans_Clear, Trans_Light_Blue, Trans_Brown | truck glass |
| 87552 | Panel 1 x 2 x 2 | Trans_Clear, Trans_Light_Blue, Black, White | cab side windows |
| 98281 | Wedge 6 x 4 Quadruple Curved | White, Black, Yellow, Light_Bluish_Grey, Red, Blue | car roof |
| 52031 | Slope 45 4 x 6 Double Curved | White, Red, Black, Yellow, Blue, Orange | truck cab roof |
| 88930 | Slope Curved 2 x 4 | White, Black, Red, Yellow, Blue | bonnet |
| 85984 | Slope 31 1 x 2 x 0.667 | Black, White, Light_Bluish_Grey, Dark_Bluish_Grey, Red | car tails, a laptop |
| 54200 | Slope 31 1 x 1 x 0.667 | Black, White, Red, Trans_Clear | corners, lights |
| 44301 | Hinge Plate 1 x 2 Locking | Black, Dark_Bluish_Grey, Light_Bluish_Grey | mirrors |
| 2412b | Tile 1 x 2 Grille | Black, Light_Bluish_Grey, Dark_Bluish_Grey, White | grilles, vents |
| 98138 | Tile 1 x 1 Round | Trans_Red, Trans_Clear, Trans_Orange, Trans_Light_Blue, Light_Bluish_Grey | lamps, beacons |
| 6141 | Plate 1 x 1 Round | Trans_Red, Trans_Yellow, Trans_Clear, Black, White | lamps, signals |
| 3023 | Plate 1 x 2 | Black, White, Red, Light_Bluish_Grey, Dark_Bluish_Grey | dashboards |
| 3710 | Plate 1 x 4 | Black, White, Light_Bluish_Grey, Red | sills, a desk top |
| 3009 | Brick 1 x 6 | White, Black, Red, Blue, Yellow | truck cab, lockers |
| 4079 | Minifig Seat 2 x 2 | Black, Red, Yellow, Blue, White | seats, office chair |
| 3834 | Minifig Fire Helmet | White, Red, Black, Yellow | firefighters |
| 48336 | Plate 1 x 2 with Handle | Black, Light_Bluish_Grey, White, Dark_Bluish_Grey | grab handles |
| 60596 | Door 1 x 4 x 6 Frame | White, Black, Dark_Bluish_Grey, Light_Bluish_Grey, Red | doors, shop fronts |
| 60616b | Door 1 x 4 x 6 Smooth | Trans_Clear, Trans_Light_Blue, White | glass door |
| 57895 | Glass for Window 1 x 4 x 6 | Trans_Clear, Trans_Light_Blue | shop window |
| 60594 | Window 1 x 4 x 3 | White, Black, Dark_Bluish_Grey, Red, Tan | upper windows |
| 60603 | Glass for Window 1 x 4 x 3 | Trans_Clear, Trans_Light_Blue | their glass |
| 60592 | Window 1 x 2 x 2 | Black, White, Red, Tan | small windows |
| 87087 | Brick 1 x 1 with Stud on 1 Side | Light_Bluish_Grey, White, Black, Dark_Bluish_Grey, Red | cladding, signal head |
| 11211 | Brick 1 x 2 with Two Studs on One Side | Light_Bluish_Grey, White, Black, Red | cladding |
| 30414 | Brick 1 x 4 with Studs on Side | Light_Bluish_Grey, Black, Dark_Bluish_Grey, White, Red | cladding |
| 99780 | Bracket 1 x 2 - 1 x 2 Up | Black, Dark_Bluish_Grey, Light_Bluish_Grey, White, Red | signs, lamps |
| 3069b | Tile 1 x 2 | White, Black, Light_Bluish_Grey, Red, Yellow | bands, signs |
| 2431 | Tile 1 x 4 | Black, White, Light_Bluish_Grey, Dark_Bluish_Grey, Red | bands, markings |
| 6636 | Tile 1 x 6 | Black, Light_Bluish_Grey, White, Reddish_Brown | bench seat, sills |
| 4162 | Tile 1 x 8 | Black, White, Light_Bluish_Grey, Dark_Bluish_Grey | kerbs, bands |
| 87079 | Tile 2 x 4 | Light_Bluish_Grey, White, Dark_Bluish_Grey, Black | road marks, seams |
| 69958 | Plate 16 x 16 x 0.667 with Cutouts | Dark_Bluish_Grey | road plate |
| 91405 | Plate 16 x 16 | Dark_Bluish_Grey, Light_Bluish_Grey, Tan | site plates |
| 41539 | Plate 8 x 8 | Green, Dark_Bluish_Grey, Light_Bluish_Grey | lawn |
| 71771 | Slope Curved 5 x 8 x 0.667 | Dark_Bluish_Grey | road ramps |
| 3958 | Plate 6 x 6 | Dark_Bluish_Grey, Black, Light_Bluish_Grey | truck deck |
| 2039 | Support 2 x 2 x 7 Lamppost | Black, White, Dark_Bluish_Grey | street lamp |
| 4740 | Dish 2 x 2 Inverted | Black, Light_Bluish_Grey, Dark_Bluish_Grey | lamp shade |
| 3062b | Brick 1 x 1 Round | Black, White, Red, Light_Bluish_Grey | posts, hydrant |
| 3633 | Fence Lattice 1 x 4 x 1 | White, Black, Dark_Bluish_Grey, Red | roof rail |
| 92410 | Container Cupboard 2 x 3 x 2 | White, Red, Light_Bluish_Grey, Blue | kitchens |
| 4533 | Container Cupboard Door | White, Light_Bluish_Grey, Dark_Bluish_Grey | its door |
| 3008 | Brick 1 x 8 | White, Black, Red, Light_Bluish_Grey | sign board |

## 5. Check your model

- `describe_model(like="city")` measures 14 things against 37 official City models, but only from 150 parts:
  a lone car (4436 has 97) is "too small" - check it by the §2 sizes or inside its scene. Official whole range /
  middle half: bricks 0.013-0.202 / 0.045-0.111; shapes per 100 parts 23.3-48.2 / 28.6-37.7; sideways
  0.031-0.428 / 0.116-0.215; slopes 0.021-0.185 / 0.061-0.105; middle halves of tiles 0.081-0.14, parts per
  stud² 0.25-0.38, small parts 0.377-0.463. `style.their_parts_little_used_here` names what to add (6636, 3021,
  32028, 2432, 3032, 48336 for me).
- `theme("City", since=2015)` for the palette; `theme("City/Fire", since=2018)` or `"City/Police"` for a
  sub-theme; `theme("City", part="52036")` for a part's years and colours.
- `review(like="city")`: first mark parked vehicles, standing figures and road plates with
  `loose_on_purpose` in the same session.
- `drive_out(truck, toward="-z")` for every bay; `lift_off(["roof.ldr", "floor1.ldr"])` for every building.
- In the renders (`render_model(views=[[24, 32], [24, 212]])`, and `{"hide": ["roof.ldr"]}` in a view):
  an open, furnished back; no bare stud fields on cars; lights at both ends of every vehicle; bands on the
  walls; a sign; figures doing something.

## 6. Limits

- `place_on_grid` refuses 52036 on 4 x 12 cells (it reads its base as 3 x 1): use `add_part`, `turn="y90"`.
- `paving` under a standing storey tiles that storey's roof, not the floor: pave first.
- A figure in a 52036 recess joins it only at level -2, on its studs (at -1 it joins nothing); only 4079 and
  benches take `minifig(seat=...)`.
- `loose_on_purpose` counts a loose piece as meant when what is marked is the most of it: mark the vehicle,
  not its driver; the road plate, not the tiles in its cut-outs.
- `part_info("69958")` says "64 studs", not where: `plan(level=1)` or `connectors(id, detail=True)` map the
  cut-outs (§3e).
- A 3834 helmet on a shelf: its brim comes down 12 LDU under the stud it sits on (`hangs_below`) and reaches past
  its cell 18.2 LDU to +z, 10 to -z, 6 to each side (turn 0). One plate up - on a 6141 or 4073 - it still runs
  into the shelf (0.9 LDU; on a jumper's middle stud `attach` finds no seat clear of it), and tiles round it do
  not help (2-4 LDU). Two round plates stacked under it (the helmet two plates up) or a 3062b (three) clear it,
  as place_on_grid's `stands_on_one_stud` now says (worked out from how far the rim comes down). On a shelf 1 deep the brim runs into the wall behind (0.9-4
  LDU, either turn); on a 2-deep one (3795, helmets on its front row) it is clear.
- Decide by eye: props per room, sticker art, where beacons and mirrors go, colour accents.
