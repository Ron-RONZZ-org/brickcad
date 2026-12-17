---
name: lego-trains
description: How LEGO's official Trains sets (火车) are built, for brickcad - 6-wide vehicles on 6 x 28 train bases riding on turning two-axle bogies, couplings 3 studs apart (5 with LEGO's magnet couplers), loco noses and cabs, coach window bands, closed curved roofs, R40 track, platforms and level crossings, all run and checked with ride(). Read it whenever a brief names Trains or 火车, or asks for a locomotive, a wagon or coach, a passenger or freight train, a station platform or a level crossing.
---

# Trains the way LEGO builds it

A LEGO train is a row of 6-wide vehicles. Each is a body on a long train base that rides on two short bogies, on
LEGO's own track. Everything below was read from brickcad's `theme(` data, from official models opened in brickcad
(OMR files) and from Rebrickable's set list, then proved in brickcad rigs (`check(`, `ride(`, `travel(`, `drive(`,
`sturdiness(`). The pictures in `pictures/` are renders of those rigs and of the showcase built for this skill.

## 0. What the official sets do

**The theme in numbers** (`theme("Train + City / Trains")`):
- **All years:** 186 sets from 1966 to 2026, median 170 parts. By power: 4.5V 71 sets, 9V 62, 12V 29.
  - Colours: Black .296, Red .149, Light_Grey .097, Yellow .08, White .074, Blue .068.
- **With `since=2006`:** 26 sets, median 677 parts (middle half 365-839). The largest is 60198 Cargo Train
  (2018), 1226 parts.
  - Colours: Black .214, Dark_Bluish_Grey .164, Light_Bluish_Grey .144, Red .087, White .080, Yellow .062, then
    Green, Tan, Blue and Reddish_Brown at 2-3 % each.
  - Kinds of part: plate .196, tile .147, brick .131, curved .123, slope .083, bracket/SNOT .074, window/door .048.

**Parts most sets use since 2006** (share of the 26 sets):

| Share of sets | Part numbers |
|---|---|
| .81 | 3023, 3710, 3020, 3010 |
| .77 | 2412b grille tile, 3004, 2431, 3069b, 3795, 3009, 53401 straight track |
| .73 | 3666, 3021 |
| .69 | 6141 (Trans_Red first), 6636, 54200, 3068b, 3032 |
| .50 | 2877 grille brick, 2878 wheel holder, 57878 wheel, 53400 curve |
| .46 | 32028 door-rail plate |

- **Bases:** 92339 6 x 28 (27 % of sets; Dark_Bluish_Grey, Blue or Black), 92088 6 x 24 (15 %), 87058 6 x 34
  split-level (one set: 3677 Red Cargo Train, 2011).
- **Bogie plate:** 4025 (46 %), LDraw's 4092b with the short pin (`theme(` gives it as `ldraw`); 4092a has the long
  pin. It is the bogie to build (3.1).
- **Couplers:** the magnet couplers 91968c01 and 29085c01 (23 % each).
- **Motors:** 87574 Power Functions (23 %); 28740 Powered Up is not in LDraw.
- **Track:** 53401 and 53400, and 64022 flexible track (23 %). Switches 53403/53406 are not in LDraw.

**What I measured in official models (OMR, opened in brickcad):**
- **10233 Horizon Express (2013, 1351 parts).**
  - Vehicles: three, each on a 92339 base, 30.5-38.1 studs long and 6.5-6.9 studs wide. The coaches stand 31.1
    plates over the rail top; the loco about 36.
  - Bogie: a 4092b bogie plate pins up into the base. Under it are a 3795 2 x 6 plate and two 2878 holders with
    steel axles 57877 and wheels 57878.
  - Spacing: axles 3 studs apart. Each bogie's centre is 4 studs in from its base end, so the pivots are 20 studs
    apart. Bases stand 3 studs (60 LDU) apart, with the buffer flush with the base end.
  - Front: a 32084 wedge, 4070 and 54200 Trans_Clear lights, 61409 grilles and White 6636/61678 stripes.
- **10001 Metroliner (2001).** Coach 31.1 studs long and 28.9 plates high. Base top 73-75 LDU (9.1-9.4 plates)
  over the rail top. Bogies 19 studs apart. Buffer 4022 and coupling 2920 with the magnet on the bogie. Bases 39-54
  LDU apart.
- **10194 Emerald Night (2009).** Its bogie submodel is a 4092a, a 64422 magnet buffer, two 2878c01 3 studs apart,
  and a 3022.
- **Other lengths and heights:**

  | Set | Vehicle | Length (studs) | Height over the rail top (plates) |
  |---|---|---|---|
  | 10020 Santa Fe Super Chief (2002) | loco, 2-axle bogies with axles 5 studs apart | 34.1 | 30.9 |
  | 10133 Burlington Northern Santa Fe Locomotive (2004) | loco | 35.3 | 32.7 |
  | 10205 Locomotive (2002) | loco on a 6584 base | 27.4 | 29.9 |
  | 10170 TTX Intermodal Double-Stack Car (2005) | articulated car | 65.2 | - |

  The magnets sit 33-35 LDU over the rail top.
- **7997 Train Station (2007).** The platform's fascia of 18° slopes 30363 begins 3 studs from the track middle.
  The deck of 6 x 16 plates 3027 begins 5 studs out, its top 5.5 plates over the rail top.
- **7936 Level Crossing (2010).**
  - Between the rails: 1 x 8 tiles 4162, flush with the rail tops (0.0 plates).
  - Road ramps: 10° 6 x 8 slopes 4515 in Light_Bluish_Grey, from 3 studs out.
  - Barriers and signals: 5 or more studs from the middle, posts about 20 plates high.
- **60337 Express Passenger Train (2022)** has 764 parts.

**What the theme does not do** (read from the numbers above):
- No coach or diesel/electric loco I opened (10001, 10020, 10233) has its wheels fixed along its base: each rides
  on two bogies.
- Bodies are not wider than the base plus side detail: 10233 measures 6.5-6.9 studs.
- Surfaces are not studded: since 2006, tiles and curves (.147 + .123) outweigh bricks (.131).
- Vehicles are not to scale in length: 27.4-38.1 studs for a full loco or coach.

## 1. Rules

Do:
1. Build every vehicle as its own submodel on a 92339 base: cells [0,0]-[27,5], level 0, Dark_Bluish_Grey or Black.
2. Hang two of LEGO's bogies under the base, pivots 4 studs from each end (20 studs apart). Each is a 4092b bogie
   plate pinned up into the base's round hole and two 2878c01 holders under it, 3 studs apart (3.1).
3. Leave 3 studs between bare bases of coupled vehicles, 100 LDU (5 studs) between bases with magnet couplers
   91968c01 or 29085c01 at their ends (3.2).
4. Keep the body 6 studs wide with the roof 19 plates above the base top. On LEGO's bogies that puts the roof
   28.3 plates over the rail top (the coach's end curves 29.4); the official ones measured here stand 28.9 (10001's
   coach) to about 36 (10233's loco).
5. Close the roof: 6 x 12 plates, 88930 curves on both long edges, tiles and 2412b grilles between, 15068 curves
   at the ends.
6. Give a loco a face: the 50950 curved hood, the 64453 windscreen, 4070 and 6141 headlights, 2877 grilles and a
   White stripe (3.4).
7. Break long walls with plate bands (Red/White/Red plates instead of a brick course), and add tiles on side studs
   along the base line with `cladding(` (3.5).
8. Lay track by computed poses with `add_part(` (3.3): 53401 straights 16 studs long, 53400 curves of radius 40
   studs.
9. Stand a platform 4 studs or more from the track middle; measure the gap with ride's `closest_beside` (3.7).
10. Fill a level crossing with a 1 x 8 plate plus a 1 x 8 tile between the rails, flush with the rail tops (3.8).
11. Seat the train with `ride(` studs=0, apply=True. Mark it with `loose_on_purpose(`, then run it round with
    `ride(` toward=.
12. Measure each vehicle (150+ parts) and the whole train with `describe_model(` like="train". Fix anything outside
    the official range.

Don't:
1. Don't fix four axles straight under a 28-stud base: on R40 `ride(` pulls them 8 LDU off the middle against the
   flanges' 1 LDU, and the wagon rides up.
2. Don't leave studs on a roof or a flat brick wall as a nose (picture in 3.4).
3. Don't couple bases 1 stud apart: on the R40 oval they touched after 10 studs. Nor set magnet couplers face to
   face: their beams met after 14.5 studs.
4. Don't lay 53400 curves on baseplate studs: in a loop each curve is turned (k + 0.5) x 22.5 degrees, so its
   sleepers stand 11.25 degrees or more off the stud grid and collide with the studs.
5. Don't seat a minifig beside the side wall of a 6-wide coach: its arm goes 0.9 LDU into the wall.
6. Don't lay a whole loop one `attach(` at a time when its poses can be computed (3.3): seconds a piece.
7. Don't repeat one window module down a whole coach with nothing else: the first coach scored 14.6 lots per 100
   parts, below every official train.

## 2. Scale, frame and order

**Units:** 1 stud = 20 LDU, a plate is 8 LDU and a brick 24; up is -Y.

**Track** (`part_info(`, then rigs):
- The 53401 straight is 320 LDU (16 studs) between its ends. Its inner sleepers take 10 x 8 cells, but the whole
  part covers 18 x 8.
- The 53400 curve turns 22.5° on a radius of 800 LDU (40 studs), 16 to a circle.
- On a baseplate placed at level 0, a straight's origin is at y = -8, which is the sleeper top. The rail heads lie
  47.4-53.6 LDU either side of the middle, and the rail tops are 16 LDU over the origin. So the rail top is 24 LDU,
  exactly one brick, over the baseplate top.

**A vehicle**, measured in the rigs:
- The wheel holder 2878c01's origin is 54.7 LDU over the rail top.
- On LEGO's bogie the base top is 74.7 LDU (9.3 plates) over the rail top; 10001 measures 73-75.
- In its submodel a vehicle runs along +x from x = 0 to 560, with its centre line at z = 60. In the scene, put it at
  z = (line) - 60 and any height (y = -200), and let `ride(` set it down.

**Levels** in a vehicle submodel (plates over the base bottom):

| Level | Loco (showcase) | Coach (showcase) |
|---|---|---|
| 0 | 92339 base, bogies under it | same |
| 1-3 | nose: 4070 lights, 2877 grilles; sides 3008/3622 | sides 3008/3010, ends 3010, seats 4079, tables |
| 4 | White nose floor 3032, White stripe 3460 | White stripe 3023/3460/3623 |
| 5-7 | hood: six 50950 facing -x; sides with 2877 grilles | window band: 60592 windows, 1 x 1 columns 3005 |
| 8-13 | 64453 windscreen (to 16), 60592 cab windows, sides | band to 10, 60593 door windows to 13, bricks over |
| 14-16 | Red / White / Red plates | same |
| 17 | 3028 roof plates | same |
| 18 | 88930 both edges, 3034/3795 between, 15068 at the cab | 88930, 3034, 3020 |
| 19 (top at 20) | 87079 tiles, 2412b grilles, 6636 | 87079, 2412b vents, 3068b and 15068 at both ends |

**Order:** `new_submodel(`, base and bogies; body course by course with `place_many(`; glass, lenses and
`cladding(`; roof; driver (`minifig(`); `check(` each vehicle. Then the scene: baseplates, track, platform, and the
vehicles set down by `ride(`. `save_model(` after each stage. Keep one build script and re-run it: brickcad answers
unchanged calls from the last run.

## 3. Techniques

### 3.1 Bogies that turn

![running gear](pictures/running_gear.png)

Before: four 2878c01 fixed under the base. `ride(` on R40 says the axles are "pulled 8 LDU off the middle of the
track ... it would ride up on the rail".

After: two of LEGO's bogies, as 10194 and 10001 have them: a 4092b bogie plate whose pin goes up into the base's
round hole (the 92339 has six on its middle line, 8, 9 and 10 studs from its middle; the 92088 6 x 24 six, 6, 7
and 8 studs from its middle; `connectors(` calls them pin holes), and two 2878c01 wheel holders
on the plate's underside.
- `check(` gives 1 piece.
- `travel(` on a bogie plate, ground=the base, swings ±17°; R40 needs asin(200/800) = 14.5° for pivots 20 studs
  apart.
- `ride(` turns each bogie along the curve under its middle: it says the wagon is `carried_by` "two bogies that
  turn" and reads every axle 0.5-0.6 LDU off the middle round the R40 oval.

```python
import json
from brickcad import mcp_server as m
J = json.loads
UP = [[0, -1, 0], [0, -1, 0]]                       # own -y onto world -y: its top stays up

def bogie(base, x, model, z=60.0):                  # a pivot on the base's middle line (z=60 in the submodel)
    hole = J(m.connectors(base, near=[x, 4, z], model=model))["connectors"][0]     # the round hole there
    pl = J(m.attach("4092b", "Black", to=[hole["id"]], align=UP, model=model))["id"]
    y = J(m.list_parts(part=pl, model=model))["parts"][0]["at"][1]
    for dx in (-30, 30):                            # axles 3 studs apart, across the track
        m.attach("2878c01", "Black", onto=[pl], prefer=[x + dx, y + 8, z],
                 align=[UP, [[0, 0, 1], [1, 0, 0]]], model=model)
    return pl

V = "coach.ldr"; m.new_submodel(V)
base = J(m.place_on_grid("92339", "Dark_Bluish_Grey", cell=[0, 0], to=[27, 5], level=0, model=V))["id"]
front, rear = bogie(base, 80, V), bogie(base, 480, V)
print(J(m.travel(front, model=V, ground=base))["range"])          # [-17.0, 17.0]
```

Name the round hole with `to=` (0.1 s), or give `onto=` the base and `prefer=` a point under it (about 9 s).
With `onto=` and no `prefer=`, the bogie plate lies on top of the base on 24 studs.
The pin's end stands 2 LDU out of the base's top; under a part laid over the hole `check(` calls that "tight", as
in 10001 and 10194, which lay plates there. The Power Functions train motor 87574 goes in the same hole the same
way. LDraw draws it with its two axle tubes and no wheels. As the motor comes (88002) and as 10233 lays them, push
an axle 6 (3706) through each tube (`connectors(` calls the tubes axle holes, `to=` one) and put a wheel 55423 on
each end, 50 LDU from the axle's middle, flange in: align=[[0, 0, 1], (toward the motor's middle)]. With a flange
out, the wheel rests on it and `ride(` lifts the whole loco about 7 LDU. A motor with no wheels counts its two
axles and `ride(` says it "has no wheels on an axle tube". Its rubber treads stand 1.9 LDU proud of a 2878c01's,
so the motor's end rides that much higher.

### 3.2 Couplings: 3 studs between bare bases, 5 with magnet couplers

![coupling gap](pictures/coupling_gap.png)

Bare ends: two bogie wagons 1 stud apart touched after 10 studs on the R40 oval, first the 6583 end fences, then
the bases. 3 studs apart they ran 110 studs clear (`ride(` reports `vehicles_touch`). 10233 uses 3 studs.

LEGO's magnet coupler 91968c01 is a buffer beam 6.5 studs wide, 5 LDU past each side of a 6-wide base (29085c01 and
64424c01 are the same size). Its 2 x 2 middle goes on the base's two end studs of the middle rows: `attach(`
onto= the base, prefer= over them, align=[UP, [[0, 0, -1], (out of the end)]]. Its beam then hangs in front of
the end, and its magnet stands 35 LDU past it. Two magnets meet with the bases 70 LDU apart; closer, the beams
stand into each other and `ride(` says so (`vehicles_stand_into_each_other`). brickcad holds no magnet, so each
vehicle stays its own model. Two of these 28-stud wagons (bogies 4 studs in) round R40:

| bases apart | round the R40 oval |
|---|---|
| 70 LDU, magnets touching | the beams meet on the inside of the curve, 48 LDU off the middle, after 14.5 studs |
| 80 LDU | they meet after 40.5 studs |
| 90 LDU | they meet after 45 studs |
| 100 or 110 LDU | clear once round |

Set them 100 LDU apart (660 between the middles of 28-stud bases). On the straight, the magnets then stand 30 LDU
apart.

### 3.3 Laying the track

`place_on_grid(` cannot follow a curve. `attach(` joins one piece to the end of another, end to end by the
track's own joint (a curve: `prefer=` a point past that end), a few seconds a piece; for a whole loop compute each
pose and use `add_part(`:

```python
import math
R, I = 800.0, [1, 0, 0, 0, 1, 0, 0, 0, 1]
def oval(n=4, y=-8.0):                    # n straights a side; y=-8 on baseplates placed at level 0
    S = 320.0 * n
    def curve(cx, cz, a):
        c, s = math.cos(a), math.sin(a)
        return ("53400", [cx + R * s, y, cz + R * c], [c, 0, s, 0, 1, 0, -s, 0, c])
    out = [("53401", [160.0 + 320 * i, y, 0.0], I) for i in range(n)]
    out += [curve(S, -R, math.radians((k + 0.5) * 22.5)) for k in range(8)]
    out += [("53401", [S - 160.0 - 320 * i, y, -2 * R], I) for i in range(n)]
    out += [curve(0.0, -R, math.radians(180 + (k + 0.5) * 22.5)) for k in range(8)]
    return out
for part, at, rot in oval():
    m.add_part(part, "Dark_Bluish_Grey", at=at, rot=rot)
```

The showcase lays 24 pieces this way: a 379-stud loop with 64-stud straights, 0 loose and 0 colliding. Put
baseplates (3811) under the straights only; the curves hang past them (section 6).

### 3.4 The loco: hood, windscreen, lights, grilles

![loco before and after](pictures/loco_cab.png)

**Before:** a brick box with studs on top and a flat face. **After**, cell by cell (front at i = 0, facing -x):
- **Level 1:** 4070 Trans_Clear headlight bricks at [0,0] and [0,5] with face="-x", and 2877 grilles between them.
  Put a 6141 Trans_Clear lens on each light's side stud with `attach(` "6141", onto=[light],
  align=[[0,-1,0],[-1,0,0]].
- **Level 4:** a White 3032 nose floor at [0,0]-[3,5].
- **Level 5:** six 50950 curves, cell [0,k] to [2,k] with face="-x". The 50950 has no stud on top; cheese slopes
  laid there joined nothing.
- **Level 8:** the 64453 windscreen at [3,0]-[3,5] with face="-x". Cab side windows 60592 at [4,0] (face -z) and
  [4,5] (face +z), each glazed by `attach(` "60601".
- **The rest:** 2877 grilles in the Red side course, the bands of 3.5, the roof of 3.6, a 3039 desk and a driver.

### 3.5 Walls: plate bands and cladding

The sets' bodies are about one part in four plates, so build only the lower course and the window band as bricks.
The other bands are plates:
- a White plate stripe at level 4;
- Red/White/Red plates at levels 14-16 under the roof.

Then tile the lower course from the side:

```python
m.cladding(cells=[[1, 0], [27, 0]], face="-z", levels=[1, 4], part="tile", color="Dark_Bluish_Grey", model=L)
```

This swaps bricks for side-stud bricks 30414, 11211 and 87087 and lays 4162/2431/63864 tiles on them.
- The loco's sideways share went from 0.013 to 0.06 (the official middle half is 0.021-0.061).
- levels=[1, 3] is refused: there must be one whole brick course between from and to.

### 3.6 The coach: window band, interior, roof

Window band at levels 5-10, along each side:
- 1 x 1 brick columns 3005 at i = 1, 4, 7 ... 25, with 60592 windows (2 wide) in the gaps at i = 5, 8 ... 20;
- 60593 door windows (1 x 2 x 3) at i = 2 and 23, with 3023 plates under them in the White stripe.

Glaze each window with `attach(` "60601"/"60602" onto the frame's id; the `ids` from `place_many(` come in item
order.

Inside: 4079 seats in pairs across the full inside width (k 1-4), and between the pairs tables of a 3062b round
brick under a 3068b tile. Roof: 3028 plates; 88930 on both edges (7 a side) with 3034 between; 87079 tiles, four
2412b vents, and 15068 with 3068b at both ends.

Keep the passengers on the platform: a seated figure in a 6-wide coach hits the wall.

### 3.7 Platform beside the line

![showcase from the platform side](pictures/showcase_close.png)

The showcase platform is Light_Bluish_Grey: walls of 3008/3010 from 4 studs out of the track middle, a deck of
3027/3028/4282/3832/3022 plates, a Yellow 4162/2431 edge line, and the rest paved by `paving(` style="fewest".

Its deck top is 5 plates over the rail top. `ride(` reports `closest_beside`: 5.9 LDU from a coach's 2878c01 wheel
holder to the deck plate. 7997 sets its deck 5 studs out with a sloped fascia from 3 studs.

Place figures standing on the platform before `paving(`. A figure added on the finished tiles was left loose.

### 3.8 Level crossing

![level crossing](pictures/level_crossing.png)

The crossing rig:
- Between the rails: a 3460 plate on the sleepers and a 4162 tile on it, four rows at z = -30, -10, 10 and 30, each
  20 LDU wide. Place them with `attach(` onto the track, prefer=[x, -16 then -24, z]. The tile tops are 0.0 LDU
  from the rail tops, as in 7936.
- The road: 4515 10° slopes in Light_Bluish_Grey by `place_on_grid(` at level 0 from 4 studs out, face away from
  the track. Their high edge is 0.0 LDU from the rail tops.
- The brickcad track's sleepers fill ±4 studs, so the ramps start one stud further out than 7936's.
- A bogie wagon ran 16 studs across it "clear of everything", and `check(` gives 1 piece with no collisions.

### 3.9 Seat and run the train

```python
lo = J(m.add_part("loco.ldr", at=[140, -200, -60]))["id"]       # centre line z = 60 in the submodel
co = J(m.add_part("coach.ldr", at=[760, -200, -60]))["id"]      # 620 LDU on: a 3-stud gap (660 with couplers)
m.ride([lo, co], studs=0, apply=True)                            # sets them on the rails
m.loose_on_purpose([lo, co], why="a train stands loose on its rails")
run = J(m.ride([lo, co], toward="-x"))                            # once round the loop
print(run.get("says"), run.get("vehicles_touch"), run.get("runs_into"), run.get("closest_beside"))
```

![the showcase train](pictures/showcase_train.png)

## 4. Parts

| Part | Name | Colours | What for |
|---|---|---|---|
| 92339 | Train base 6 x 28 | Dark_Bluish_Grey, Black, Blue | every vehicle's floor |
| 4092b | Train bogie plate with short pin | Black (Yellow, Red in a few sets) | the bogie: its pin up in the base's round hole |
| 3032 | Plate 4 x 6 | White, Light_Bluish_Grey | loco nose floor; roof end |
| 2878c01 | Train wheel holder with wheels | Black | two per bogie, 3 studs apart |
| 53401 | Track straight | Dark_Bluish_Grey | 16 studs |
| 53400 | Track curve R40 | Dark_Bluish_Grey | 22.5°, 16 to a circle |
| 3811 | Baseplate 32 x 32 | Green | under straights and stations |
| 4070 | Brick 1 x 1 with headlight | Trans_Clear, Red | lights at the nose and the coach tail |
| 6141 | Plate 1 x 1 round | Trans_Clear, Trans_Red | lenses on the 4070's side stud |
| 2877 | Brick 1 x 2 with grille | Dark_Bluish_Grey, Red | nose and side grilles |
| 50950 | Slope curved 3 x 1 | Red | the loco's hood |
| 64453 | Windscreen 1 x 6 x 3 | Trans_Clear | the loco's windscreen |
| 60592 | Window 1 x 2 x 2 | Red | cab and coach windows |
| 60601 | Glass for window 1 x 2 x 2 | Trans_Clear | its glass |
| 60593 | Window 1 x 2 x 3 | Red | coach door windows |
| 60602 | Glass for window 1 x 2 x 3 | Trans_Clear | its glass |
| 3005 | Brick 1 x 1 | Red | columns between coach windows |
| 3004, 3622, 3010, 3009, 3008 | Bricks 1 x 2 to 1 x 8 | Red, Light_Bluish_Grey | body walls; platform walls |
| 3023, 3623, 3460 | Plates 1 x 2, 1 x 3, 1 x 8 | Red, White | stripes and plate bands |
| 3666, 3710 | Plates 1 x 6, 1 x 4 | Red, White | stripes, end plates |
| 30414 | Brick 1 x 4 with studs on side | Red | cladding: the side studs |
| 11211 | Brick 1 x 2 with studs on side | Red | cladding |
| 87087 | Brick 1 x 1 with stud on side | Red | cladding |
| 4162 | Tile 1 x 8 | Dark_Bluish_Grey, Yellow, Light_Bluish_Grey | cladding; platform edge; crossing |
| 2431 | Tile 1 x 4 | Dark_Bluish_Grey, Yellow | cladding; platform edge |
| 63864 | Tile 1 x 3 | Dark_Bluish_Grey | cladding |
| 3028 | Plate 6 x 12 | Light_Bluish_Grey | roof plate; platform deck |
| 3034, 3795, 3020 | Plates 2 x 8, 2 x 6, 2 x 4 | Light_Bluish_Grey | roof middle |
| 88930 | Slope curved 2 x 4 x 2/3 | Light_Bluish_Grey | roof edges |
| 15068 | Slope curved 2 x 2 x 2/3 | Light_Bluish_Grey | roof ends |
| 87079 | Tile 2 x 4 | Light_Bluish_Grey | roof top |
| 6636 | Tile 1 x 6 | Light_Bluish_Grey | roof end |
| 2412b | Tile 1 x 2 grille | Dark_Bluish_Grey, Light_Bluish_Grey | roof fans and vents |
| 3068b | Tile 2 x 2 | White, Light_Bluish_Grey | tables; roof ends |
| 3062b | Brick 1 x 1 round | Light_Bluish_Grey | table legs |
| 4079 | Seat 2 x 2 | Black | coach seats |
| 3039 | Slope 45 2 x 2 | Dark_Bluish_Grey | cab desk |
| 3027, 4282, 3832, 3022 | Plates 6 x 16, 2 x 16, 2 x 10, 2 x 2 | Light_Bluish_Grey | platform deck |
| 3460 | Plate 1 x 8 | Dark_Bluish_Grey | crossing: under the tiles |
| 4515 | Slope 10 6 x 8 | Light_Bluish_Grey | crossing road ramps |
| 91968c01 | Magnet coupler | Black | LEGO's coupler; on studs by the 2 x 2 under its middle |
| 87574 | Power Functions train motor | Black | in place of a bogie: its pin in the base's round hole, as 3.1 |
| 3706, 55423 | Technic axle 6, RC train wheel | Black | the motor's: an axle through each tube, a wheel on each end, flange in |

## 5. Check your model

1. Run `check(` on each vehicle submodel: 1 piece, no collisions, nothing isolated.
2. Run `ride(` studs=0 with apply=True, then `ride(` toward=:
   - it should run once round "clear of everything";
   - `vehicles_touch` null and `runs_into` empty;
   - read `closest_beside` for platforms;
   - each vehicle `carried_by` "two bogies that turn". A "rides up" note means axles held rigidly in a long
     wheelbase.
3. Run `describe_model(model=..., like="train")` on each vehicle and on a submodel that holds the whole train. It
   compares with 46 official trains of 150+ parts and says nothing about a model under 150 parts. Fix everything in
   `style.outside_what_any_of_them_does`.
4. Run `review(like="train")`: `must_fix` empty. Run `sturdiness(`: "holds".

Official ranges against the showcase train (loco + coach, 390 parts):

| Measure | Official min | Middle half | Max | Showcase train |
|---|---|---|---|---|
| lots per 100 parts | 16.4 | 22.1-33.3 | 50.0 | 16.4 (coach alone 17.3) |
| shapes per 100 parts | 11.1 | 15.9-27.1 | 42.5 | 13.6 |
| colours over 2 % | 3 | 5-7 | 9 | 6 |
| top colour share | 0.213 | 0.332-0.449 | 0.836 | 0.505 Red |
| sideways (SNOT) share | 0.0 | 0.021-0.061 | 0.209 | 0.051 |
| parts per stud² | 0.05 | 0.19-0.92 | 1.64 | 0.83 |
| tile / plate / brick | .007 / .074 / .043 | .042-.103 / .177-.243 / .154-.275 | .177 / .304 / .645 | .113 / .251 / .264 |

**The showcase** is a regional train of our own: a single-cab electric loco (165 parts, 47 lots) and a coach
(225 parts, 39 lots), each 28 x 6 studs on LEGO's bogies, on a 379-stud R40 loop with a platform. The whole scene,
with track, platform, figures and the before-loco, is 542 parts.

It measured nothing outside the official range for the loco, the coach or the train (lots per 100 at the
minimum; Red, tiles and plates high). `review(` must_fix is empty, `sturdiness(` "holds", and `ride(` runs once round
clear. Four fixes got it there: the first coach scored 14.6 lots per 100 (tables, a mixed stripe, roof-end curves
and vents raised it, and on LEGO's bogies 3009 sides and a 3795 with a 3022 in the roof); a seated passenger's arm
hit the wall; a 2456 box attached under the base landed on top.

## 6. Limits

- **`ride(` turns the bogies of a vehicle placed as a submodel.** A vehicle built of loose parts in the scene is
  carried as one rigid body with its bogies straight: on R40 its axles read 7-8 LDU off. Build each vehicle as a
  submodel.
- **Couplers and motors:** the magnet couplers 91968c01 and 29085c01 go on studs by the 2 x 2 under their
  middle, as official models lay them among plates (10277); their magnets join nothing in brickcad, so set the
  vehicles 100 LDU apart (3.2). The 28740 Powered Up motor and the 53403/53406 switches are not in LDraw.
- **Curves on baseplates:** a 53400 curve's sleepers stand off the stud grid in any loop and collide with
  baseplate studs. Only the straight goes on them.
- **Track tools:** there is no track-laying tool. `attach(` joins one piece to the end of another (seconds
  each), and `place_on_grid(` takes a straight only by its 10 x 8 inner cells.
- **`describe_model(` like="train" needs 150 parts or more:** measure a small wagon inside a train submodel.
- **Not verified here:** steam locos with large drivers, freight loads, motor wiring and signals.
