---
name: lego-technic
description: Building in the style of LEGO's official studless Technic sets (机械组) with brickcad - beam-and-pin frames made rigid, braced gear trains, differentials, steering with Ackermann, a front that steers on double wishbones and shocks, engines with moving pistons, and panel bodywork laid over a working chassis. Use it when a brief names Technic or 机械组, or asks for its typical subjects (supercars, rally cars, off-roaders, trucks, machines with working functions).
---
# Technic the way LEGO builds it

Studless Technic (2005 on) is a machine first and a model second: a frame of beams and pins, the
functions inside it (drive, steering, engine, suspension), and a skin of panels last. Everything
below was read from brickcad's catalogue (`theme()`, `describe_model()`), measured in official
model files opened in brickcad, or read on a named web page; every technique was built and tested
in brickcad, in rigs and a showcase made for this skill (the pictures are renders of them).

## 0. What the official sets do

**Size and palette** - `theme("Technic", since=2015)`: 224 sets, 2015-2026, median 608 parts
(middle half 178-1166, largest 4108). All years: 578 sets since 1977, median 315.
Colours by share of parts: Black .376, Light_Bluish_Grey .148, Blue .135 (pins), Red .091
(2L axles, long axle pins), Dark_Bluish_Grey .082, Yellow .046, White .034, Tan .018
(frictionless pins, bevel gears), Orange .014. The frame is black and grey; colour lives on the panels.
Kinds of part: technic .876, curved .057, tile .019, plate .012, slope .006, bracket .006,
printed .002. Bricks and plates are almost absent.

**In nearly every set** (share of 2015+ sets): 4519 axle 3 .96, 43093 axle pin .92, 32062 2L axle
.92, 32140 L-liftarm .91, 32123b half bush .88, 3713 bush .87, 32073 axle 5 .87, 60483 .86,
6536 .85, 32316 5L .83, 42003 .83, 32524 7L .83, 32523 3L .82, 11214 .82, 32526 .78, 18651 .78,
18654 .77, 32184 .77, 3705 .76, 41677 .73, 40490 9L .72, 87083 .71. Frames: 64179 .36,
64178 .25, 39794 .18 (2019 on). Gears: 32270 .63, 6589 .57, 18575 .44, 94925 .41, 10928 .38,
87761 rack .30, 62821 differential .24, 3648b .22. Panels: 11947 .67, 11946 .65, 24116 .46,
15458 .37, 71682 .35, 64683/64391 .35, 87080/87086 .34, 24119 .34. Shock 76537 .11, mini linear
actuator 92693 .10. Parts that mark the theme most against all LEGO: 18944 3x13 curved panel,
71682, 24116, 24119, 71709.

**Pins carry a code.** Friction pins hold the frame, frictionless pins sit only where something
turns. Counted in the official files (2780+6558+43093+11214+18651 against 3673+32556+3749):
42093 Chevrolet Corvette ZR1 170 : 4, 42077 Rally Car 356 : 4, 42056 Porsche 911 GT3 RS 971 : 3,
42083 Bugatti Chiron 1380 : 15. Black 2780 and blue 6558/43093 have friction; light bluish grey
3673 and tan 32556/3749 do not (brickset.com/article/42193/a-history-of-technic-pins). Axles by length: odd
lengths grey (4519, 32073), even lengths black (3705, 3706), 2L red (32062) - `theme()` colours agree.

**Proportions** - measured in the official files (studs; D = tyre diameter, wb = wheelbase):

| Set (year) | Length x width x height | D | wb | track | L/D |
|---|---|---|---|---|---|
| 42101 Buggy (2020) | 16.9 long | 3.8 | 11.2 | 7 | 4.4 |
| 42048 Race Kart (2016) | 29.9 long | 4.6 | 19 | 13 | 6.5 |
| 42093 Chevrolet Corvette ZR1 (2019) | 36.5 x 16.8 x 11 | 5.5 | 19 | 13.1 | 6.6 |
| 42123 McLaren Senna GTR (2021) | 39.9 long | 5.5 | 21.1 | 13 | 7.3 |
| 42111 Dom's Dodge Charger (2020) | 49.8 long | 7.0 | 29 | 15 | 7.1 |
| 42077 Rally Car (2018) | 52.2 x 28.5 x 18.3 | 8.6 | 32.4 | 22.4 | 6.1 |
| 42096 Porsche 911 RSR (2019) | 63 long | 8.6 | 32 | 21.2 | 7.3 |
| 42110 Land Rover Defender (2019) | 53.9 long | 10.2 | 39.9 | - | 5.3 |
| 42056 Porsche 911 GT3 RS (2016) | 71.2 x 33.3 x 20.6 | 10.2 | 39 | 25.9 | 7.0 |
| 42083 Bugatti Chiron (2018) | 70.3 long | 10.2 | 41 | 26.3 | 6.9 |
| 42115 Lamborghini Sian FKP 37 (2020) | 75.3 long | 10.2 | 39 | 26.1 | 7.4 |

Cars: length 6-7.4 D, wheelbase 3.5-4.3 D, width about 3-3.3 D, height about 2 D, track
2.4-2.6 D. Buggies and off-roaders run bigger wheels: length 3.2-5.1 D. The supercars are one
collectible line at one scale: at the 42083 launch LEGO's Andrew Woodman said the cars share a scale
so that they can be collected (newelementary.com/2018/06/press-conference-lego-bugatti-chiron.html).
42115 measures 75.3 studs = 60 cm.

**How they are designed** - the 42083 Chiron, as its designer Aurélien Rouffiange tells it on the
same page: six months on the outside, six on the inside, then six putting the two together; and,
Bugatti's design director adds, no new moulds. In brickcad, fix the outline numbers first, then
build the chassis with its functions, the body last.

**Mechanisms in the files** - 42093: open differential 62821 with three 6589 bevels, driven by an
18575 20-tooth (28:20: the engine shaft turns 7/5 per wheel turn), pistons as plain parts sliding
between stops; `mechanism()` also finds a four-bar that racks like a parallelogram in it.
42077: a V of 2850b cylinders 40 LDU apart on a 2853/2854 crankshaft. 42048: 48989 hubs on 6628
towball pins, a 64178 frame, an 18946/18948 gearbox.

**What they never do**: hold structure with studs (42093: 13 bricks, plates, tiles and slopes in 576
parts); use bricks or
plates for a frame; leave a gear on a cantilevered axle; put frictionless pins in the frame;
leave a rectangle of beams on single pins (it racks); print much (.002 of parts).

## 1. Rules

Do:
1. Start from the tyre: wheelbase 3.5-4.3 D, track 2.4-2.6 D, length 6-7.4 D, height about 2 D.
2. Build the frame as rails (9L-15L beams on edge) tied by frames 64179/64178/39794 or cross beams.
3. Give every rectangle of beams a diagonal (3-4-5: `beam_between`) or a frame; `mechanism()` must show no motion you did not mean.
4. Friction pins in the frame: 2780 Black (2L), 6558 Blue (3L), 43093 Blue (axle pin).
5. Frictionless pins only where a part turns: 3673 Light_Bluish_Grey, 32556 Tan.
6. Where parts sit on both sides of a beam, one long pin through all of them (6558 / 32556).
7. Carry every gear shaft in two holes a stud or more apart, the gear between them; collars 32123b.
8. Place gears, then `mesh_teeth()`, then `gear_ratios()` and `drive()`.
9. Pass `ground=` (a frame beam id) to `mechanism`, `travel` and `drive`.
10. Steering: knuckles on vertical kingpins held top and bottom, arms angled in for Ackermann, a lever or rack in the middle, test with `travel(knob, ground=)`.
11. Body last: `room(keep=True)` on the chassis, then `cover(..., place=)` pins each panel to free holes.
12. Colour code: frame Black/Light_Bluish_Grey/Dark_Bluish_Grey, one body colour on the panels, axles and pins by the code above.

Don't:
13. Don't use bricks, plates or studs for structure (tile+plate+brick under .05 of parts).
14. Don't push two short pins into one hole from both sides: brickcad reports the pin ridge inside the hole.
15. Don't use the rack 87761 as a sideways rack: its teeth face up (-y), pitch line 5.5 LDU above its centre; turn the whole rack to face its pinion (3.8).
16. Don't call `chassis()` (System town cars) or `attach()` a crank to a rod: see section 6.
17. Don't leave a gear beyond its last bearing: `mechanism()` names it `shafts_in_one_hole`.

## 2. Scale, frame and order

brickcad units: 1 stud = 1 hole pitch = 20 LDU; a beam is 20 LDU thick, a thin liftarm 10; plate 8,
brick 24 (rare here). -Y is up. Build a vehicle facing -z: its own left side is then +x.

Part frames as drawn: beams (32524...) lie along z with their holes along y (flat) - `turn="y90"`
lays one flat across x, `turn="z90"` stands it on edge along z with holes along x (a rail).
Pins and axles lie along x. Gears, rims, tyres and bushes turn about z: `turn="y90"` for an axle
along x. 64179/64178/39794 lie flat; 64179 and 64178 have vertical holes only at (+-40, +-20) and
(+-40, +-60) from their centre - probe with `hole_map()` or `connectors(id, detail=True)`.

Scale from the tyre (all four of one size):
- 44309 tyre on 56145 rim: 108 LDU = 5.4 studs, the 42093/42123 class: wb 19-21, track 13-14.5, length 36-40.
- 8.6-stud tyres: 42077 class, wb 32-37, length 52-63; 10.2-stud tyres: supercars, wb 39-41, length 70-75.

Order (each step tested before the next):
1. Numbers: tyre, wheelbase, track, length, height (section 0 ratios).
2. Frame: rails, frames, cross members; `check()` one piece, `mechanism(ground=)` no stray motion.
3. Steering module (3.4, or sprung 3.8); `travel(knob, ground=frame)`, each shock `travel(shock, ground=frame, slide=True)`.
4. Drivetrain: differential, half shafts, drive shaft; `mesh_teeth()`, `gear_ratios()`, `drive(tyre, by=360, rolling=True)`.
5. Engine on the drive shaft; `drive()` shows the pistons moving.
6. `review()` (must_fix empty), `sturdiness()`, `physics()` (stands on four tyres).
7. `room(keep=True)`, then the body with `cover()` / `panels()` / `strut_places()`.
8. `describe_model(like="technic")` and `like="car"`, renders from both sides.

## 3. Techniques

### 3.1 A rigid studless frame
Beams on edge as rails, held by friction pins; a rectangle of four beams on single pins is a
four-bar. Make it rigid with a 3-4-5 diagonal or a frame. Rig A (left to right): four beams on
pins - `mechanism()`: "a four-bar on 4 pin joints ... racks like a parallelogram"; the same with a
diagonal 32525 laid by `beam_between()` from one corner hole to the far one (6 x 8 studs, 10 apart):
rigid; two rails tied by a 64179 frame on four pins: rigid.

![frame](pictures/frame_triangles.png)

```
a = add_part("40490", "Black", at=[0,0,80], turn="z90")      # 9L rail on edge along z
c = add_part("32524", "Light_Bluish_Grey", at=[60,-20,0], turn="y90")   # 7L cross beam on top
beam_between("p3:c0", "p5:c6", color="Dark_Bluish_Grey")     # corner holes of the two cross beams: an 11L 32525
mechanism(ground=a)                                         # no motions left
```

### 3.2 Pins and spacers
2780 (2L, Black) joins two beams; 6558 (3L, Blue) joins three layers or crosses a beam with parts
on both sides; 43093 (Blue) puts an axle hole on a pin hole; 3673/32556 make a turning joint.
A beam 18654 (1 hole) between two layers with a 3L pin through all three is the spacer the sets
use. `check()` reports two pins entering one hole from both sides as a collision ("pin ridge is
inside ... round hole") - replace them by one 3L pin.

### 3.3 Braced gear trains
Each shaft runs through two beams 2 studs apart (or more) with the gear between them; a half bush
32123b on each outside face keeps the axle from sliding. Rig B: left, an 8-tooth 10928 driving a
24-tooth 3648b on stub axles 4519 in one beam - `mechanism()` gives `can_slide_out` and
`shafts_in_one_hole` ("held over 20 LDU, gear 20 beyond its bearing"); right, the same pair
between two 40490 beams tied by 18654 spacers and 6558 pins: clean, `drive()` reaches, ratio
24:8 = 1/3. `mesh_teeth()` turned both pairs by 21.6 deg so the teeth interleave.

![gears](pictures/gear_bracing.png)

Gear sizes on the 20 LDU grid (pitch radius 1.25 LDU per tooth): 8+24 and 12+20 and 16+16 mesh
40 LDU apart; 12+12 and 8+16 mesh 30 LDU apart (a stud and a half: needs a half-stud offset or a
diagonal); 20+20 mesh 50 apart, 24+24 60. Bevels 12+12 (6589), 12+20 and 20+20 (32270/18575 double
bevel) mesh at right angles; the differential 62821 has a 28-tooth bevel ring. `gear_train(ratio)`
plans a train before anything is placed; `gear_places(gear, partner)` lists where a gear meshes with
one placed. On a rack 87761 with no hole on the pinion's line yet it lists none, and its `needs`
gives that line (`pinion_on_the_rack`: a point, the axle's direction, the rack's run): a 12-tooth
32270 meshes with its axle 20.5 LDU over the rack's middle, so a beam one stud up carries it.

### 3.4 Steering with Ackermann
The module that tested best in brickcad, built like the sets' central-lever steering:
- Two 11L beams 32525 flat, 40 LDU apart (above and below the knuckles), across the front.
- Knuckles 6536 Black, axle hole vertical as kingpin, on a 3705 axle through both 11L beams, 10 studs apart.
- Wheel stub 4519 through the knuckle's pin hole, 32123b collars; rim 56145 + tyre 44309 by `attach()`.
- Steering arms 32140 Black on top of the kingpins, their pin holes 1 stud inward of the kingpin and 3 behind (Ackermann).
- Central lever 11478 (5 x 0.5, axle holes at both ends) on a column 32073 through both 11L beams, tie rods 32316 to the arms on 3673 / 32556 frictionless pins, knob 32072 Yellow on the column (hand of god).

![steering](pictures/steering.png)

```
travel("p27", ground="p1")   # p27 the knob, p1 the lower 11L beam (steering rig)
-> range [-35.2, 35.2] deg; steering: "the wheels follow the hand", wheels 30.8 / 51.5 deg at full lock
drive("p27", by=20, ground="p1")   # inner wheel 21.9 deg, outer 18.6: Ackermann
```
The inner wheel turns more, as ideal Ackermann for a 19-21 stud wheelbase asks. In the chassis the
central lever meets the frame's 5L tie beams at +-16 deg of the knob (wheels 15-17 deg): an end stop.
`travel()` names the pair that stops it (`[["-", -16.0, null, [{"a": "p16", "b": "p38"}]]`); an
L-shaped lever 32140 stopped at -2/+21 deg, the straight 11478 gives a symmetric range.

### 3.5 Differential, drive shaft and engine
Laid out as in 42093 and tested (D = the differential's centre, axle line along x):
```
add_part("62821", "Dark_Bluish_Grey", at=D,       rot=[0,0,1, 1,0,0, 0,1,0])
add_part("6589",  "Tan", at=D-[17,0,0],  rot=[0,0,1, 1,0,0, 0,1,0])     # left sun
add_part("6589",  "Tan", at=D+[17,0,0],  rot=[0,0,-1, 1,0,0, 0,-1,0])   # right sun
add_part("6589",  "Tan", at=D-[0,0,17],  rot=[0,-1,0, 1,0,0, 0,0,1])    # planet on the carrier's bar
add_part("18575", "Tan", at=D-[0,0,40],  rot=[0,1,0, 1,0,0, 0,0,-1])    # pinion on the shaft along z
```
Half shafts 3706 Black through the suns into the rims, 32123b collars; the carrier sits in a
64179 frame whose edge hole carries the drive shaft 3705.
Engine (one cylinder, crank throw 10, stroke 20 LDU) on the drive shaft at height Y, cylinder at z=C:
```
add_part("2850b", "Light_Bluish_Grey", at=[0, Y-66, C])            # cylinder: shaft 66 LDU below it
add_part("2853",  "Yellow", at=[0, Y, C+10], rot=[-1,0,0, 0,1,0, 0,0,-1])   # crank on the shaft
add_part("2852",  "Light_Bluish_Grey", at=[10, Y, C],
         rot=[0.968246,0.25,0, -0.25,0.968246,0, 0,0,1])          # rod tilted 14.48 deg (asin 10/40)
add_part("2851",  "Yellow", at=[0, Y-38.73, C])                    # piston: 40*cos(14.48 deg) up
```
The cylinder is held by 6536 blocks on a 60485 axle across two standing 32140 L-beams.
`drive(rear_tyre, by=360, rolling=True)`: shaft and crank turn 504 deg (7/5), the piston slides
-8.7 .. +11.3 LDU. `gear_ratios(tyre, crank, rolling=True)` = 7/5.

![drivetrain](pictures/drivetrain.png)

### 3.6 The rolling chassis
Front module (3.4) on two 9L rails 40490 Black, a 64178 splice frame, two 15L rails 32278 Black, the
64179 differential carrier, the engine between two standing 32140 pairs. 105 parts, 17.2 x 27.1 x
7.2 studs, wheelbase 19, track 14.5 / 13.5, tyres 5.4 studs. `mechanism(ground=)`: three motions
(steering; rear wheels with the differential, 7/5 to the crank; the differential's own), stands on
four tyres, `review()` must_fix empty, sturdiness "holds".

![chassis](pictures/chassis.png)

### 3.7 Panels over the frame - the showcase
**Desert buggy** (own design): the chassis of 3.6 with a body sub-frame and red
panels. 154 parts, 17.2 x 27.1 x 11.2 studs, 170 g, tyres 5.4 studs, wheelbase 19, length 5.0 D
(the buggy range 3.2-5.1 D).
- The chassis alone had no free holes where a skin goes: `cover()` on its flanks offered only panels
  that ran into the frame or held by one pin. A pin through a beam (2780 spanning two beams) closes
  the hole on both faces, so count free hole faces before planning panels. Build a body sub-frame first:
  - side pods: two 9L 40490 per side on edge (`turn="z90"`) at x = +-100, y = -74 and -94, centre
    z = 240, pinned by 2780 to the free holes of the engine-mount L-beams (z = 220, 280): a 2 x 9 grid
    of free holes facing out.
  - roll posts: 9L 40490 Red standing, holes along x (`rot=[0,1,0, 0,0,1, 1,0,0]`), at x = +-80, z = 180:
    one pin into the rail, two into the pods; a 9L axle 60485 across the tops, collars 32123b.
  - seat base: two 7L 32524 flat on the 64178 splice's free vertical holes (2780 `turn="z90"`).
- Then for each area `cover(corners, outward="+x", color="Red")`, take the first row with
  `pins_ready` >= 2, empty `runs_into` and no `in_the_room_of`, and lay it with `place=<row>`:
  71709 (3x7 panel) on each pod, 2 pins; fairings 64392 / 64682 on the roll posts, 5 pins each.
- Read each row's `beyond_the_area` (the share of the panel off the area) before `place=`: rows come
  pins first, and on a 12 x 1 area of Rig C's (3.8) top beam the first, 11954 with 4 pins, had .67.
- A rear wing on 32526 struts beside the rear wheels collided: the 44309 tyre on 56145 reaches 2 LDU
  into a beam at x = 90..110 when the wheel centre is at x = 135. Keep a full stud from a tyre's
  inner face or use a thin liftarm there.

Measured: `check()` one piece, no collisions; `review()` must_fix empty; sturdiness "holds" (least push
1.29 N); stands on four tyres, tip margin 163.6 LDU; `mechanism(ground=)`: steering +-16 deg, rear
drive 7/5 to the crank with the piston moving, the differential.
`describe_model(like="technic")`: 12 of 14 measures in the official range. Black was .617 (above every
set) until 21 beams went Dark_Bluish_Grey and 5 parts Light_Bluish_Grey: .448. Still low: sideways
.338 (theirs .403-.552), parts_per_stud2 .43 (.64-1.04: an open buggy is sparse), curved .013;
no tiles or slopes. `like="car"`: 5 of 9 - an open buggy is lower and emptier than the 12 cars
(as_high_as_the_roof .115 against .263-.671, side_filled .807, panels .026 against .028-.038).

![showcase front](pictures/showcase_front.png)

![showcase rear](pictures/showcase_rear.png)

### 3.8 A front that steers and springs; linear actuators
Rig C: double wishbones 57515 on 15460 knuckles, a rack with 32005 tie rods, a 76537 per side
(59 parts, tyre centres 19.9 studs apart). The left side:
```
add_part("57515", "Dark_Bluish_Grey", at=[60,20,0], rot=[0,-0.125,-0.9922, 0,0.9922,-0.125, 1,0,0])  # lower arm
add_part("57515", "Dark_Bluish_Grey", at=[60,-20,0], rot=[0,0.125,-0.9922, 0,-0.9922,-0.125, -1,0,0])  # upper arm, cup down
add_part("15460", "Dark_Bluish_Grey", at=[159.2,12.5,0])               # knuckle, as drawn on both sides
add_part("87761", "Black", at=[0,0,0], rot=[1,0,0, 0,0,1, 0,-1,0])     # rack, teeth to +z
add_part("6628", "Black", at=[60,0,-10], rot=[0,0,-1, 0,1,0, 1,0,0])   # towball in its end hole, ball at z = -20
add_part("32270", "Black", at=[0,0,20], rot=[1,0,0, 0,0,1, 0,-1,0])    # 12-tooth pinion behind the rack
attach("32005", "Black", onto=[towball, knuckle], to_all=True)         # tie rod
add_part("76537", "Yellow", at=[140,-120,20], rot=[1,-0.0057,0, 0.0057,1,0, 0,0,1])  # shock, at its top eye
```
- Frame (ground): two 7L 32524 on edge along x at y = -20 and 20, holes along z, the rack loose
  between them (`racks_on_faces`). The arms pivot in their end holes on a 3L axle 4519, a 32123b on
  each outer face: a 3L pin's collar ends inside the arm's 10 LDU prong (`review()` must_fix). Two
  9L posts behind and a 15L 32278 at y = -120 carry the shocks; two 32140 in front keep the rack
  in; the pinion's 9L column runs up through two 32184 to a knob 32072.
- Right side: x negated; the arms' rot with its first and third rows negated, the shock's 0.0057
  signs swapped, the rest as on the left.
- 76537 is drawn at full length: eyes 110 LDU apart (c1 at its origin, c0 along its own +y, holes
  along z), stroke 20 LDU, it only compresses. So pose the arms for it: bottom eye on the upper
  arm's hole 80 LDU out, straight below the top eye; level that hole is 100 down, drooped
  asin(10/80) = 7.18 deg it is 110. Its own +y runs eye to eye; upright it is 0.63 off and
  `review()` must_fix says "2 joints a little off". 3673 in both eyes.
- Tie rod: 100 LDU ball to ball like the arms, parallel to them halfway between: no bump steer.
  `attach()` finds 4 equal seats (`tied`); the rot's second column (own +y, the cups' open side)
  must point where the ball stems leave, +z, on both sides. One side turned over lost 3-4 deg of
  lock and `mirrored()` still said 0.0; `align=` does not pick a two-ball seat, `seat=k` does.
- Wheel: 87083 through the knuckle, stop inboard, a 32123b on its outer face, 56145 and 44309 by
  `attach()`. Without that bush the rim touched the lower arm and `mechanism()` lost both springs.
```
travel("p43", ground="p1")               # p43 the knob, p1 the upper 7L
-> range [-37, 37]; wheels 28.9 / 29.1 deg; each end: a knuckle meets its own tie rod
drive("p43", by=20, ground="p1")         # wheels 15.2 / 15.2: parallel steering, no Ackermann
travel("p54", ground="p1", slide=True)   # p54 the left shock
-> range [0, 20] LDU; arms turn 14.4 deg, wheel and knuckle rise 25 LDU without turning
```
`check()` one piece, nothing misaligned; `mechanism(ground=)` three motions, steering and a spring
a side; after `room(keep=True)`, `room()` finds each two at once free; `review()` must_fix empty.
`drive(shock, by=20, slide=True, apply=True)` moves the one-part 76537 whole: its top eye ends 20
LDU above its pin, a collision in `check()`. Show the stroke with `travel(..., picture=True)`.

![suspension](pictures/suspension.png)

Mini linear actuator 92693c01-f1 (.10 of sets), not built here: `actuator_plan(actuator="92693c01-f1",
want_deg=45)`, `actuator_places(swings=boom)`, then `travel(..., ground=)` and `room(keep=True)`.

## 4. Parts

| Part | Name | Colours | What for |
|---|---|---|---|
| 40490 | Technic Beam 9 | Black, Light_Bluish_Grey, Dark_Bluish_Grey | rails, on edge |
| 32278 | Technic Beam 15 | Black, Light_Bluish_Grey, Dark_Bluish_Grey | long rails |
| 32525 | Technic Beam 11 | Black, Light_Bluish_Grey, Dark_Bluish_Grey | axle beams, diagonals |
| 32524 | Technic Beam 7 | Black, Light_Bluish_Grey, Dark_Bluish_Grey | cross members |
| 32316 | Technic Beam 5 | Black, Light_Bluish_Grey, Dark_Bluish_Grey | tie rods, braces |
| 32523 | Technic Beam 3 | Black, Light_Bluish_Grey, Dark_Bluish_Grey | short braces |
| 18654 | Technic Beam 1 | Black, Dark_Bluish_Grey, Light_Bluish_Grey | spacer between layers |
| 11478 | Technic Beam 5 x 0.5 Liftarm with Axle Holes at Both Ends | Black, Light_Bluish_Grey | steering lever |
| 32140 | Technic Beam 2 x 4 Liftarm Bent 90 | Black, Light_Bluish_Grey, Dark_Bluish_Grey | steering arms, standing mounts |
| 64179 | Technic Beam 7 x 5 with Open Center 5 x 3 | Light_Bluish_Grey, Black | frame, differential carrier |
| 64178 | Technic Beam 11 x 5 with Open Center 5 x 3 | Light_Bluish_Grey | frame splice |
| 39794 | Technic Beam 11 x 7 with Open Center 9 x 5 | Black, White | large frame (2019 on) |
| 2780 | Technic Pin with Friction and Slots | Black | frame joints |
| 6558 | Technic Pin Long with Friction and Slot | Blue | three layers, through-pins |
| 43093 | Technic Axle Pin with Friction | Blue | axle to pin hole |
| 11214 | Technic Axle Pin Long with Friction with 2L Pin | Red, Light_Bluish_Grey | long axle pin |
| 3673 | Technic Pin | Light_Bluish_Grey | turning joints |
| 32556 | Technic Pin Long without Friction with Single Slot | Tan | turning joints, 3 layers |
| 4519 | Technic Axle 3 | Light_Bluish_Grey | wheel stubs |
| 3705 | Technic Axle 4 | Black | kingpins, drive shaft |
| 32073 | Technic Axle 5 | Light_Bluish_Grey | steering column |
| 3706 | Technic Axle 6 | Black | half shafts |
| 60485 | Technic Axle 9 | Light_Bluish_Grey | cross shafts |
| 32062 | Technic Axle 2 Notched | Red | short joins |
| 87083 | Technic Axle 4 with Stop | Dark_Bluish_Grey | wheel axles |
| 6536 | Technic Cross Block 1 x 2 (Axle/Pin) | Black, Light_Bluish_Grey | knuckles, mounts |
| 15100 | Technic Pin with Friction with Perpendicular Pin Hole Type 1 | Black | turn a joint 90 deg |
| 32123b | Technic Bush 1/2 Smooth with Axle Hole Semi-Reduced | Light_Bluish_Grey, Yellow | collars |
| 10928 | Technic Gear 8 Tooth Reinforced | Dark_Bluish_Grey | small spur |
| 3648b | Technic Gear 24 Tooth with Single Axle Hole | Dark_Bluish_Grey, Light_Bluish_Grey | large spur |
| 94925 | Technic Gear 16 Tooth Reinforced | Light_Bluish_Grey, Black | middle spur |
| 32270 | Technic Gear 12 Tooth Double Bevel | Black | right angles |
| 18575 | Technic Gear 20 Tooth Double Bevel Reinforced | Tan, Black | pinion to the differential |
| 6589 | Technic Gear 12 Tooth Bevel | Tan | differential suns and planet |
| 62821 | Technic Differential with One Gear 28 Tooth Bevel | Dark_Bluish_Grey | differential |
| 87761 | Technic Gear Rack 1 x 7 with Pegholes and Axleholes | Black | rack (teeth up) |
| 32072 | Technic Gear 4 Knob | Yellow, Black | hand-of-god steering |
| 2850b | Technic Engine Cylinder Head with Bottom Slots | Light_Bluish_Grey, Dark_Bluish_Grey | engine |
| 2851 | Technic Engine Piston Round | Yellow | engine |
| 2852 | Technic Engine Connecting Rod | Light_Bluish_Grey | engine |
| 2853 | Technic Engine Crankshaft with Slot | Yellow, Light_Bluish_Grey | engine |
| 56145 | Wheel Rim 20 x 30 with 6 Dual Spokes and External Ribs | Light_Bluish_Grey, Black | rim |
| 44309 | Tyre 22/ 30 x 30 ZR | Black | tyre, 108 LDU |
| 76537 | Technic Shock Absorber 6.5L Extra Stiff (Complete) | Yellow, Red | suspension, 110 LDU eye to eye |
| 57515 | Technic Suspension Arm 2 x 6 | Dark_Bluish_Grey | wishbones |
| 15460 | Technic Steering Arm with 3 Ball Joints with 1L Arm Side Connection | Dark_Bluish_Grey | knuckle on wishbones |
| 32005 | Technic Steering Link 6L Type 2 | Black, Dark_Bluish_Grey | tie rods on balls |
| 6628 | Technic Pin Towball with Friction | Black, Red | towballs |
| 11946 | Technic Panel Fairing Smooth #21 (Thin Short) | Red, Black, White, Blue | body |
| 11947 | Technic Panel Fairing Smooth #22 (Thin Short) | Red, Black, White, Blue | body |
| 87080 | Technic Panel Fairing Smooth #1 (Short) | Red, Black, White, Blue | body |
| 87086 | Technic Panel Fairing Smooth #2 (Short) | Red, Black, White, Blue | body |
| 64683 | Technic Panel Fairing Smooth #3 (Medium) | Red, Black, White | body |
| 64391 | Technic Panel Fairing Smooth #4 (Medium) | Red, Black, White | body |
| 15458 | Technic Panel 3 x 11 | Red, Black, White | floors, flat sides |
| 24116 | Technic Panel Bent 4 x 5 x 3 | Black, Red, Blue | nose, wings |
| 24119 | Technic Panel Smooth 7 x 2 x 3 | Black, Red, White | sides |
| 71709 | Technic Panel 3 x 7 | Black, Red, White | flat sides |
| 64392 | Technic Panel Fairing Smooth #17 (Wide Long) | Red | body, roll hoop |
| 64682 | Technic Panel Fairing Smooth #18 (Wide Long) | Red | body, roll hoop |

## 5. Check your model

`describe_model(like="technic")` sets the model against 102 official models since 2005 (middle half):

| Measure | Official middle half |
|---|---|
| lots_per_100 | 12.2-23.6 |
| shapes_per_100 | 9.5-21.1 |
| colours_2pct | 6-8 |
| top_colour_share | .302-.409 (Black) |
| sideways | .403-.552 |
| small_share | .182-.271 |
| parts_per_stud2 | .64-1.04 |
| tile / plate / brick | .007-.022 / .005-.016 / .001-.010 |
| slope / curved | .004-.013 / .016-.034 |

It says nothing under 150 parts ("under 150 parts the shares say nothing yet"). Black is the
trap: 2780 comes only in Black, so a pin-rich model runs over .5 black - make frame beams
Dark_Bluish_Grey / Light_Bluish_Grey (`recolour(ids, "Dark_Bluish_Grey")`) until black is near .30-.41.
For a car body, `describe_model(like="car")` (12 Technic cars): as_high_as_the_roof .369-.506,
at_an_angle .238-.311, panels .028-.038 of parts, side_filled .865-.907, plan_filled .84-.927,
over_the_wheels .78-1.21, roof_in_wheels 1.77-1.99. `theme("Technic", part="6558")` says whether
a part and colour belong. In the renders look for: bare beam ends at the nose and tail of a car
(cover them), gears seen tooth on tooth (`mesh_teeth()`), a frame visible through gaps only where
the sets show it (engine bay, underside), one body colour plus black.

## 6. Limits

- No Technic `chassis()` and no steering helper: build the module by hand (3.4, 3.8).
- The rack 87761 meshes on its top face only (3.3).
- `attach()` cannot close a crank-rod-piston loop: compute the poses (3.5).
- `mechanism`, `travel` and `drive` choose the most-joined body as fixed: always pass `ground=`.
- `theme()` gives the differential as 62821b, Rebrickable's number; place LDraw's 62821 (the reply's `ldraw`).
- Pneumatics are mostly missing from the library; linear actuators are not proven here. Suspension
  is (3.8): the 76537 is drawn at full length and only compresses, so the arms are posed for it.
- Body shape: `cover()` finds panels for an area, but the line of a car (nose, roof) is decided by eye in the renders.
- `cover()` only mounts on free hole faces; on a bare chassis it offers panels that run into the frame. Add a sub-frame (3.7).
- `mesh_teeth()` turns a gear's whole shaft "with everything on it", the crank, rod and piston included: run `check()` after it.
- `describe_model()` compares nothing under 150 parts; a small set (100-150 parts) is judged by eye and by `review()`.
- The front of a steered axle has no mounting room: a knuckle sweeps about 14 LDU round its kingpin, so a bumper beside it must stand a stud clear.
