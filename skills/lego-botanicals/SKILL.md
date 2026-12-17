---
name: lego-botanicals
description: Building in the style of LEGO's official Botanicals sets (植物) with brickcad - life-size flowers, bouquets, potted plants and bonsai: Technic stems, flower heads built round a centre, petals and leaves made of parts of other kinds held by clips, bars and single studs at angles, the pot, the soil and the balance. Use it when a brief names Botanicals or 植物, or asks for a LEGO flower, bouquet, house plant, succulent, orchid or bonsai.
---
# Botanicals the way LEGO builds it

*For an agent that builds with brickcad and has never built this theme. The pictures are renders of rigs and
a showcase built for this skill.*

The problem it fixes: an agent asked for "a LEGO flower" stacks round bricks for a stem and lays a square plate
with studs on top for the head. It tips over at a touch and reads as a lollipop. The official sets build a
plant like a sculptor: a **Technic stem**, a **head built round a centre on the stem's axle**, and **petals
and leaves that are other things** - mudguards, steering wheels, shoulder armour, surfboards, 1 x 2 plates -
held by a clip or one stud and **turned to an angle**, at life size.

## 0. What the official sets do

Sources: `theme("Botanicals")` (Rebrickable's tables of 52 sets, 2021-2026), the three OMR models opened in
brickcad (10280 Flower Bouquet 2021, 10281 Bonsai Tree 2021, 10349 Happy Plants 2025), Brickset's interviews
(articles 57482 with 10280's designer Anderson Grubb; 90209 with Milan Madge and Chris McVeigh), Rambling Brick's
interview with Theo Bonner (11501 Tulip Bouquet), Brickset's set list.

**Size and kind of set**
- 52 sets, median 373 parts (middle half 191-749, most 1,173). The modern years (since 2024): 41 sets, median
  325 (154-576). Model sizes on Brickset: Orchid 10311 608 parts, 39 x 30 x 24 cm; Chrysanthemum 10368
  278 parts, 26 x 10 x 9 cm; Bonsai Tree 10281 878 parts, 18 x 21 x 20 cm.
- Three kinds of subject: **loose stems** (bouquets 10280, 10313, 10328, 10342, 11501 - no vase in the box: a
  vase was thought of and dropped to focus on the flowers, Grubb); **a plant in its pot** (Orchid, Succulents 10309, Chrysanthemum, Lucky
  Bamboo 10344, Happy Plants 10349); **a tree on a stand** (Bonsai 10281, Mini Bonsai Trees 10373).
- **Life size.** The designer works at one to one (Grubb). Measured in 10280: heads 7.9
  studs (aster), 8.5 (poppy), 9.1 (rose, 19 plates deep), 12.5 (snapdragon spike) across; stems 736-1,170 LDU
  (29-47 cm) from the cut end to the top of the head. 10281: 27 x 27 studs, 459 LDU (18 cm) tall. 10349: two pots
  18 x 13 studs, 300 LDU (12 cm) tall.

**What it is made of** (theme(), share of all pieces)
- Curved parts 29.7%, Technic 13.9%, plant parts 13.0%, plates 8.3%, brackets/SNOT 7.3%, tiles 6.7%,
  windows and windscreens 6.1%, slopes 3.1%, **bricks 1.5%**, printed parts 0.1%.
- Palette: Black 8.9%, Reddish Brown 7.7, Dark Green 7.4, White 6.9, Green 6.5, Red 6.2, Bright Green 3.9,
  Yellow 3.7, Tan 3.6, Sand Green 3.2, Medium Nougat 2.8, Bright Pink 2.8, Lime 2.3, Dark Tan 2.3.
- Most-used parts (share of sets): axle 2 notched 32062 83% (Red: hidden joiners), round 1 x 1 plate with open
  stud 85861 79%, round 2 x 2 plate with axle hole 4032a 75%, axle 3 4519 64%, 5-petal flower 24866 54%, cone
  59900 54%, round brick 2 x 2 3941 50%, stem sleeve 42195 48% (Dark Green 77%), rounded 1 x 2 plate 35480 48%,
  round jumper 18674 48%, 157.5° connector 32016 46% (Dark Green 72%), clip plate 61252 37%, bar-frame plate
  75937 35%.
- Parts that mark it (`lift` = times more often than in LEGO at large): steering wheel 67811 x92 (29% of sets,
  Dark Green 89%), hair tuft 68212 x64, large-figure shoulder armour 1686 x56, palm leaf 3565 x55, 4-clip round
  connector 90202 x47, leafy 2 x 2 round with axle hole 15469 x41, 4-bar hub 68888 x40, mudguard 49097 x38,
  crown / egg-shell 39262 x36, axle 32 50450 x31. Newer parts in fewer sets mark it more: round 1 x 1 stud
  with a 3 x 3 ring 7610 x130, 28-spoke hub cap 37195 x127 (Bright Light Yellow), 60° triple axle connector
  7329 x86, round 1 x 1 elbow 7324 x56, long crown with bar 25516 x53. Frogs 33320 (Bright Pink) are 10281's
  blossoms: 101 in its inventory (its model file draws the green version).

**How a model is built** (measured in the OMR files)
- **Stems.** 10280: a column of 3L sleeves (42195; the OMR file draws them as 26287) on 2L axles 32062 Red,
  60 LDU a sleeve, with a 32L axle 50450 Sand Green plugged into the top sleeve - sleeves added or taken out set
  the length (Grubb wanted a stem that could be made longer or shorter). The rose stem: 9 sleeves (540 LDU), then 4519 + a 90202
  4-clip node for its leaf, two 32016 bends, and cow horns 13564 Reddish Brown on 85861 as thorns.
- **Heads round a centre on the axle.** Rose: two 67811 steering wheels 24 LDU apart on a 4032a, each petal on
  an 11476 clip plate **clipped to a wheel's rim**: outer 98835 mudguards under lower-rim clips whose studs
  point out and 60° down, inner 93604 curved slopes on upper-rim clips whose studs point straight out, a 3069b
  tile on each; brackets 99207 with 47458 inside; a bud of 4733 + four 49668 tooth plates. Aster: 67811, two half
  cylinders 68013, a 75937 bar frame, 32607 leaf plates on 61252 clips round its 8 bars. Daisy: 8 x 35480 on a
  palm top's bars, two layers turned 45°, 14769 centre.
- **Leaves** are big parts of other kinds: a 4 x 16 wedge 45301 with a surfboard 90397 tip (10280, Sand Green -
  big green parts are few, Grubb says); palm leaves 3565 and a windscreen 27262 (10349 dracaena);
  round shields 75902 and clip-on road signs 30261 on bars (10349 pilea); 2417 pads with 32607, 35480, 24866,
  26047 (10281 foliage).
- **Pots and stands.** 10281: a Black pot of 15068 curved slopes on bricks with side studs 30414, 200 loose 1 x 1
  round tiles 98138 (Dark Tan, Light Nougat, Medium Nougat, Olive Green) as soil and pebbles, a stand of 30
  Reddish Brown 1 x 6 tiles. 10349: pots of curved-top bricks 5842 / 5841 / 5846, soil of Reddish Brown plates.
- **Colours per flower** (OMR and theme): rose Light Nougat / Tan / White (10280), Red or Bright Pink (10328,
  10374); daisy White + Yellow; aster Medium Lavender + Medium Lilac; poppy Orange + Yellow + Pearl Gold;
  snapdragon Magenta + Bright Pink; lavender Lavender on Reddish Brown. Stems and calyces Dark Green or Sand Green.
- **Never** (in the data and the three models): printed parts, bricks as surface, studs-up plates as petals, a
  stem of stacked bricks, figures. The designers avoid colours of one occasion (10280: no red roses, which
  would tie it to Valentine's Day) and new moulds where they can (Bonner); they hunt for unusual pieces (Grubb) -
  epaulettes for cosmos, mudguards for roses (McVeigh), Technic gears for millet (Madge).
- The hard part, as they tell it: a plant has no front or back (Madge), and a bouquet is top-heavy (Grubb):
  leaves are placed so the head stays above a vase's rim.

## 1. Rules

**Do**
1. Build life size: a head 6-10 studs (5-8 cm) across, a bouquet stem 30-45 cm (750-1,100 LDU), a pot plant
   12-40 cm tall. Check with `describe_model()["size_ldu"]` (1 LDU = 0.4 mm).
2. Make stems of Technic: a long axle (50450 Green / Dark Green / Sand Green; 3708, 3737, 3705 Green) or a column
   of 42195 Dark Green sleeves on 32062 Red joiners. Bend with 32016 (157.5°: 22.5° a bend).
3. Build each head round the stem's axle: calyx (67811 Dark Green), a round part with an axle hole (3941, 4032a,
   18674), a ring to clip petals to (75937's 8 bars, or the 67811 rim itself), a centre on top.
4. Make petals and leaves of parts of other kinds, held by a clip, a bar or one stud - never by a grid of studs.
5. Turn them: an open flower's petals 20-30° up, a cup's 55-70°; leaves 10-35° up from level.
6. Keep greens for stems, calyces and leaves (Dark Green, Sand Green, Green, Bright Green) and one or two
   colours a flower; colour hidden joiners as the sets do (32062 Red).
7. Give a plant in a pot a pot of rounded parts (quarter-round bricks 48092, curved slopes, curved-top bricks),
   crossed fill bricks inside, a soil plate with 98138 round tiles a plate or two under the rim, a 3941 holder
   in the soil, and tiles on the rim's studs.
8. Check that it stands (`physics()`: `stability.tip_margin_ldu`) and holds (`sturdiness()`), and look at it from
   two sides.

**Don't**
1. Don't stack bricks for a stem or lay a flat studded plate as a head (picture 1: tips at 0.03 N).
2. Don't place petals with `place_on_grid`: its turns are 0/90/180/270. Use `attach` with `angle=`.
3. Don't put plates over an axle that runs on through: a node in mid-stem is a 90202 between sleeves.
4. Don't put a 75937 frame straight on a 67811: seats put it under the wheel. A 3941 spacer goes between.
5. Don't use a colour a part was never made in (60478 is not made in Green: Dark Green is).
6. Don't print, don't sticker, don't fill with bricks where it shows (bricks 1.5% of the theme).
7. Don't lay a square plate across a round rim: `check()` passes while its corners stick out ((e)).

## 2. Scale, frame and order

- 1 stud = 20 LDU = 8 mm, a plate 8 LDU, a brick 24. -Y is up: a level L is y = -8 L.
- A sleeve 42195 is 60 LDU (3 studs); a 2L joiner 32062 goes 20 into each sleeve, hidden. A 4L axle 3705 in the
  top sleeve leaves 60 LDU for a head. 32016 turns the stem 22.5°, and on a cross axle only toward ±x or ±z.
  It also has a round pin hole across its middle: a joiner seated there lays both arms flat (a 90° turn).
- Head stack on its axle, measured in rig 1 (T = the axle's top): calyx 67811 origin at T + 32 LDU down, spacer
  3941 at T + 8, frame 75937 at T - the axle ends flush with the frame's top, the centre sits on its 4 studs.
  The petals' tips stand 80 LDU from the axis: 8 studs across.
- **Tools.** `place_on_grid`: pot, base, soil. `attach(..., onto=[...], slide_to=[x, y, z])`: all on a stem
  (the part's origin goes there along the axle). `seats` then `attach(..., seat=k, angle=a)`: clips, single
  studs. `connectors(id, detail=True)`: where a placed axle or stud is and which way it points.
- **Order.** Pot → holders → each stem bottom up (the next sleeve 30 LDU past the joiner's centre read from
  `connectors`) → nodes, bends → head (calyx, spacer, frame, clips, petals, centre) → leaves → checks, renders.
  `save_model` after each stem.
- **Angles cost time.** A head's 8 clips and 8 petals, found by dry runs, take 1-3 minutes. A 10° sweep over
  every seat of a rose took over ten: sweep in 15-20° steps over the first two seat rows. Better, name the
  pose: `align=` for a clip's stud, `to=` + `using=` for a petal's hold. The rose of (c) and the sunflower of
  (b2) are built that way, with no dry runs, in 2-4 seconds.

## 3. Techniques

### (a) Stem: sleeves on hidden axles, a bend, an axle tip

**Parts.** 42195 Dark Green sleeves, 32062 Red joiners, 32016 Dark Green bend, 3705 Green tip, 3941 holder.
Long stems: 50450 (32L, 640 LDU) in Green, Dark Green or Sand Green plugged into the top sleeve.

```python
j0 = attach("32062", "Red", onto=[holder], prefer=[cx, holder_top_y - 6, cz])    # into the 3941's axle hole
c  = next(x for x in json.loads(connectors(j0, detail=True))["connectors"] if x["what"] == "axle")
at, d = np.array(c["at"]), np.array(c["axis"]) * (-1 if c["axis"][1] > 0 else 1)  # d points up the stem
s  = attach("42195", "Dark_Green", onto=[j0], slide_to=list(at + 30 * d))         # sleeve over the joiner's top
j  = attach("32062", "Red", onto=[s], slide_to=list(at + 30 * d + 30 * d))        # next joiner, and so on
# bend: try every seats("32016", onto=[j]) row x angle 0/90/180/270, read its two "axle hole" rows, undo();
# keep a pose whose LOWER hole is vertical (|axis y| > 0.95) and whose upper hole (axis y about -0.92)
# leans most toward where you want the head (dot = 0.383 at best)
b  = attach("32016", "Dark_Green", onto=[j], seat=s, angle=a)
ja = attach("32062", "Red", to=[upper_hole["id"]], prefer=upper_hole_at + 10 * upper_axis)   # into that hole
tip = attach("3705", "Green", onto=[last_sleeve], slide_to=list(s_centre + 50 * d))
```

- Picture `stem_sleeves_leaf_node.png` (rig 3): 4 sleeves, a node, a bend, a 59900 bud: 19 parts, one piece.
- `prefer` cannot choose a bend's pose (its four turns share one origin). Scored on "lean toward +x" alone,
  the showcase's first bends sat on the **centre pin hole**: arms flat, heads sideways, `check()` clean.
- Give neighbouring stems different leans and keep 90 LDU between a head's axis and any other stem: a petal
  reaches 73 LDU out.

### (b) A head round a centre: a ring of clips on a bar frame (daisy, aster, anemone)

**Parts.** 67811 Dark Green calyx, 3941 spacer, 75937 frame (Black, White or Sand Green - hidden), 8 x 61252
clip plates and 8 petals (35480 rounded 1 x 2 plates, or 32607 leaf plates), a centre (14769 round tile, or
18674 + 85861).

```python
cal = attach("67811", "Dark_Green", onto=[tip], align=[[0, -1, 0], up], slide_to=top - 32 * up)
sp  = attach("3941", "Green", onto=[cal, tip], to_all=True, prefer=top - 8 * up)
fr  = attach("75937", "Black", onto=[sp, tip], to_all=True, prefer=top)
# for each of the frame's 8 bars (connectors(fr, detail=True): two "bar" rows at each position)
for row in seats("61252", "White", to=[bar_a, bar_b])["seats"]:
    for ang in (155, 205):                       # 180 is level, stud up: +-25 raises the outer edge
        clip = attach("61252", "White", to=[bar_a, bar_b], seat=row["seat"], angle=ang)
        # keep it if the stud's axis . up > 0.5 and . outward < -0.2, else undo()
# petal: of seats("35480", onto=[clip]) x angles 0..345 by 15 (dry_run), the pose whose centre is furthest out
attach("35480", "White", onto=[clip], seat=s, angle=a)
```

- Pictures `daisy_before_after.png` (left: the head and stem as an agent without this skill builds them, right
  of it the sets' way; both sides) and `daisy_clip_ring_close.png`.
- Numbers (rig 1): the head is 20 parts, 8 studs across, petals 25° up; the stem and head stand as one piece.
  The "before" (10 round bricks, a 6 x 6 plate, flowers on studs: 17 parts) tips over at **0.03 N**, a 14°
  tilt (`sturdiness()`).

### (b2) A big head: two rings of clips and a dish (sunflower)

**Parts.** As (b), with 16 x 61252 Yellow (8 on the frame's bars, 8 on the calyx rim between them), 16 x 11153
curved slopes 4 x 1 Yellow as petals (or 35480), a centre of 4032a + 18674 + 3960 dish 4 x 4, Reddish Brown.

```python
cal = attach("67811", "Dark_Green", onto=[tip], align=[[0, -1, 0], [0, -1, 0]], slide_to=[x, T + 32, z])
sp  = attach("3941", "Green", onto=[cal, tip], to_all=True, prefer=[x, T + 8, z])
fr  = attach("75937", "Black", onto=[sp, tip], to_all=True, prefer=[x, T, z])   # T: y of the tip's top end
level = [[0, -1, 0], [0, -1, 0]]                                                # clip studs straight up
c = attach("61252", "Yellow", to=[bar_a, bar_b], to_all=True, align=level)      # each of the 8 bar pairs
c = attach("61252", "Yellow", onto=[cal], near=[x + 40 * cos(t), cal_y - 6, z + 40 * sin(t)], within=6,
           align=level)                                                         # t: a bar's angle + 22.5°
attach("11153", "Yellow", to=[c_stud], align=[[[0, 0, 1], inward], [[0, -1, 0], [0, -1, 0]]],
       prefer=c_stud_at + 30 * outward)        # inward, outward: level unit vectors along the clip's radius
q = attach("4032a", "Reddish_Brown", onto=[fr], prefer=[x, T - 8, z])
q = attach("18674", "Reddish_Brown", onto=[q], prefer=[x, T - 60, z])
attach("3960", "Reddish_Brown", onto=[q], prefer=[x, T - 60, z])
```

- Picture `sunflower_head.png` (rig 5): 16 petals, 41 parts with its stand, one piece, no collisions, nothing
  misaligned, 248 LDU (12.4 studs) across. With 35480 petals in place of 11153: 168 LDU across.
- The dish is 4 x 4 and needs room over the petals. The lowest centre that fits, and how high the dish's
  underside comes over the frame's top, measured on all 16 petals:

| Petals | 25° up | 10° up | level |
|---|---|---|---|
| 35480 | 3941 + 18674 (32 LDU) | 4032a + 18674 (16) | 18674 (8) |
| 11153 | none fits | none fits | 4032a + 18674 (16) |

- So an 18674 straight on the frame under 35480 petals 25° up refuses the dish: its seats collide with a petal.
  A 60474 round 4 x 4 plate did not go on the frame: its 48 candidate seats collide, most often with the 75937.

### (c) Cupped petals clipped to a steering wheel's rim (rose, peony)

**Parts.** Two 67811 Dark Green on a 4032a (24 LDU apart), 8 x 11476 clip plates on the rims, 4 x 98835
mudguards outside (Red; Light Nougat in 10280), 4 x 93604 curved slopes inside with a 3069b tile each, a 3941 +
15068 bud.

```python
w1 = attach("67811", "Dark_Green", onto=[axle], align=[[0, -1, 0], [0, -1, 0]], slide_to=[x, y, z])
rp = attach("4032a", "Dark_Green", onto=[w1, axle], to_all=True, prefer=[x, y - 20, z])
w2 = attach("67811", "Dark_Green", onto=[rp, axle], to_all=True, prefer=[x, y - 40, z])
# a clip at angle t on wheel w (wy: the wheel's `at` y); its stud axis s points out and dn° down (+y is down)
s = [cos(t) * cos(dn), sin(dn), sin(t) * cos(dn)]
c = attach("11476", "Red", onto=[w], near=[x + 40 * cos(t), wy - 6, z + 40 * sin(t)], within=4,
           align=[[0, -1, 0], s], prefer=[x + 40 * cos(t), wy - 26, z + 40 * sin(t)])   # plate over the rim
attach("98835", "Red", to=[c + ":c0", c + ":c1"], to_all=True, using=[6, 7])     # outer: on w1, dn = 60
p = attach("93604", "Red", to=[c + ":c4", c + ":c5"], to_all=True, using=[5, 8])  # inner: on w2, dn = 0
attach("3069b", "Red", onto=[p])
```

- Picture `rose_on_wheel_rims.png` (rig 2): outer clips at t = 0, 90, 180, 270°, inner at 42.9, 132.1, 222.9,
  312.1°. `check()`: one piece, no collisions, nothing misaligned; 28 parts with the bud and stand, 181 LDU
  (9.1 studs) across, as 10280's rose; `sturdiness()` "holds". These are 10280's holds: 98835's studs c6, c7 up
  into the clip's square sockets c0, c1; 93604's stud holes c5, c8 on the clip's studs c4, c5.
- **Name the hold.** "The seat with the highest centre" is not one: of 94 poses of a 98835 on a 60° clip (every
  seat, 10° steps and each `angles` interval's ends), 10 came back misaligned, all at an end of a narrow
  interval. Skip any dry run that lists `misaligned`.
- **Clip points come every 5°**, not anywhere: at 2.9 + 5k° in 0-90° and 180-270°, 2.1 + 5k° in the other two
  quarters (t from +x toward +z, wheel as attached here). Asked for 45, 135, 225, 315°, inner clips landed on
  42.9, 137.1, 222.9, 317.1 and only 2 of 4 petals fit (they ran into each other); 89-91° apart, all 4 fit.
- **Inner clips stay level.** With the outer petals on, inner clips 15° down took 3 of 4 petals and 35° down 2
  (the others ran into the lower wheel); 57° down, none.
- The first try had the clip studs outward and **up**: the mudguards stood inside out. 49097 mudguards (the 2024
  rose sets' part) clipped the same way read as horns: they need another hold, not found here.

### (d) Leaves on a 4-clip node, at an angle

**Parts.** 4519 axle between two sleeves, 90202 Black (4 clips) on it, 60478 Dark Green (plate with a handle on
its end) in a clip, a 3565 palm leaf Dark Green (or 90397 surfboard Sand Green) on its two studs.

```python
jn = attach("4519", "Light_Bluish_Grey", onto=[sleeve], slide_to=list(s_centre + 40 * d))
nd = attach("90202", "Black", onto=[jn], slide_to=<jn's centre>)      # rests on the sleeve's end
h  = attach("60478", "Dark_Green", onto=[nd], near=[nx + 24 * side, ny, nz], within=14, seat=s, angle=a)
leaf = attach("3565", "Dark_Green", onto=[h], seat=<the seat furthest out>)
```

- Choose (s, a) by a dry-run sweep: score = how far out + 0.7 x how far up. Two leaves, 10-20° up, curve on up.
- Thorns as in 10280: a cow horn 13564 Reddish Brown on an 85861 open stud on the stem.

**A spray of small flowers** (19119, a stem with six bars, a 24866 on each), rig 6:
- Not straight in a node's clip. On a bare 90202 each clip takes the 19119's bar in 24 clean poses, but its six
  stems lie sideways in every one; with two leaves on the node, its 2 seats in each free clip collide, most
  often with a leaf's 60478.
- In a free clip put a 60478 level (studs up: a 15° dry-run sweep), an open stud on its far stud, the spray on
  that:

```python
o  = attach("85861", "Dark_Green", to=[far_stud], align=[[0, -1, 0], up])  # no align: seat 0, under the plate
sp = attach("19119", "Dark_Green", onto=[o], seat=s, angle=a)  # (s, a): its stems most along `up`, 30° sweep
for bar in <sp's "bar" connectors except c0>:
    attach("24866", "Lavender", to=[bar])
```

- On a stem's end, first `attach("4032a", "Dark_Green", onto=[tip], slide_to=<the tip's top end>)`. Left where
  it first landed, the axle stood 18 LDU over it and the open stud hit the axle.
- Rig 6: two sprays on handles in a node's clips, one on the stem's top, two leaves: 43 parts, one piece, no
  collisions. On rig 7's leaning stems the same calls, `up` = the stem's direction, put the spray along it.

### (e) The pot, the soil and the balance

**Parts.** 74611 8 x 8 round plate (base), 48092 quarter-round bricks (Dark Orange: terracotta), 3001 fill,
3031 4 x 4 plate under the soil, 3941 holders, 98138 tiles Reddish Brown / Medium Nougat / Dark Tan.

```python
place_on_grid("74611", "Reddish_Brown", cell=[0, 0], level=0)
for L in (1, 4, 7):                                  # three courses: the rim's top is level 10
    for (i, k), t in {(0, 0): 90, (4, 0): 0, (4, 4): 270, (0, 4): 180}.items():
        place_on_grid("48092", "Dark_Orange", cell=[i, k], level=L, turn=t)
# fill the 4 x 4 inside with 3001 at levels 1 and 4 (crossed), then:
place_on_grid("3031", "Reddish_Brown", cell=[2, 2], level=7)          # soil bed
place_on_grid("3941", "Reddish_Brown", cell=[3, 3], level=8)          # the stem's holder, in the soil
scatter(["98138:Reddish_Brown:2", "98138:Medium_Nougat", "98138:Dark_Tan"], [[2, 2], [5, 5]], share=1.0)
```

- `plan(7)` shows the ring's inside: 4 x 4 studs free. The soil's tiles stand 1.3 plates under the rim.
- 74611 takes studs under all 44 of its places, as its tubes do (`connectors("74611")`), besides the snap stud
  under its middle.
- Anchor a tall stem deep. On its 3941 holder's 4 studs the showcase's 22 cm stem opened at a 0.36 N push
  (`sturdiness()`). A 4L axle 3705 Black down through the holder and a Technic plate 3709b (holes on its
  centre line) into a 3941 in the fill raised that to 0.83 N:
  `attach("3705", "Black", onto=[holder, plate, low_3941], to_all=True, prefer=[x, holder_top_y + 16, z])`.
- Picture `pot_vs_bare_plate.png` (rig 4): the same stem in the pot and on a 4 x 4 plate. Tip margin
  (`physics()`): **79.3 LDU in the pot, 38.5 on the plate**. Pot model: 48 parts, one piece, `sturdiness()`
  "holds" (it tips at 0.1 N, 49°).
- **Keep plates inside the round outline.** `place_on_grid("3738", cell=[0, 2], to=[7, 3], level=<rim>)`
  across a ring of 48092 is accepted and `check()` is clean (it takes 4 studs of each of two holders and one of
  each of two ring bricks), but its corners stand 89.4 LDU from the vase's axis and the ring's round side 80.0:
  9.4 LDU out. Neither call looks at the outline; a render from above (`views=[[89, 0]]`) shows it. A 3709b
  inside the rim reaches 56.6.

**Stems standing in a vase** (rig 7, picture `bouquet_in_vase.png`): the 74611 and 48092 rings above, 6
courses (the rim's top is level 19), two 3001 at level 1, a column of five 3941 on each 2 x 2 cell inside, two
3709b inside the rim, an axle down each column.

```python
place_on_grid("3001", "White", cell=[2, 2], to=[5, 3], level=1)
place_on_grid("3001", "White", cell=[2, 4], to=[5, 5], level=1)
for L in range(4, 19, 3):
    for (i, k) in ((2, 2), (4, 2), (2, 4), (4, 4)):
        place_on_grid("3941", "White", cell=[i, k], level=L)
place_on_grid("3709b", "White", cell=[2, 2], to=[5, 3], level=19)       # its holes over two columns' axles
place_on_grid("3709b", "White", cell=[2, 4], to=[5, 5], level=19)
ax = attach("3708", "Green", onto=[top_3941, next_3941, plate], to_all=True)    # goes down to the 3001
b  = attach("32016", "Dark_Green", onto=[ax], using=[0], align=[[[0, 0, 1], [0, -1, 0]], [[0, -1, 0], lean]],
            slide_to=<ax's top end, 10 LDU higher>)      # lean: [1, 0, 0], [-1, 0, 0], [0, 0, 1] or [0, 0, -1]
h  = next(c for c in json.loads(connectors(b, detail=True))["connectors"] if c["id"].endswith(":c1"))
out = np.array(h["axis"]) * (-1 if h["axis"][1] > 0 else 1)                   # up the bend's free arm
st = attach("3708", "Green", to=[h["id"]], prefer=list(np.array(h["at"]) + 110 * out))   # 20 LDU in the hole
```

- The axle went down all five holders to the fill (`joined`: 5 x 3941 and the plate). A higher `slide_to`
  came back there too (one seat, 20 LDU of slide); `prefer=` a higher centre gives a shallower seat.
- `align` names the bend: its free arm leans 22.5° toward `lean` (axis [0.383, -0.924, 0]), no sweep.
- Rig 7: a sunflower of (b2) on a 50450 Green straight up, three sprays on stems leaning -z, -x and +x: 124
  parts, one piece, no collisions, 307 x 708 x 265 LDU (28.3 cm tall). `physics()`: stands, tip margin 73.2
  LDU. `sturdiness()` "fragile": its seams hold, but it tips over on the table at a 0.14 N push (18.6°).

### (f) Trees and bonsai (read from 10281, not rigged here)

- Trunk of Reddish Brown bricks, arches (30099, 88292), log bricks 30137, panels 15207, turned on hinges 2429 /
  2430; roots a flexible cable 27965k01 and an animal tail 43892 Dark Brown.
- Foliage pads: a 2417 Bright Green leaf plate under 32607, 35480, 24866 and 26047 in Green; swap in Bright Pink
  frogs 33320 for blossom.

## 4. Parts

| Part | Name | Colours | What for |
|---|---|---|---|
| 50450 | Technic Axle 32 | Green, Dark_Green, Sand_Green | long stem (640 LDU) |
| 3708 | Technic Axle 12 | Green | stem in a rig, a short plant, a stem in a vase |
| 3705 | Technic Axle 4 | Green, Black | stem tip carrying a head; anchor (Black) |
| 3709b | Technic Plate 2 x 4 with Holes | Reddish_Brown, Black, White | soil or vase-rim plate a stem's axle passes through |
| 32062 | Technic Axle 2 Notched | Red, Black | hidden joiner between sleeves |
| 4519 | Technic Axle 3 | Light_Bluish_Grey | under a 90202 node |
| 42195 | Technic Axle Joiner 3L with Two Flat Sides | Dark_Green, Green, Sand_Green | stem sleeve |
| 32016 | Technic Angle Connector #3 (157.5°) | Dark_Green | stem bend 22.5° |
| 90202 | Technic Pin Connector Round with 4 Clips | Black, Reddish_Brown | leaf node (a spray only on a 60478 in it) |
| 67811 | Car Steering Wheel 5 x 5 | Dark_Green, White, Yellow | calyx; rim takes clips |
| 75937 | Plate 2 x 2 with Rod Frame Octagonal | Black, White, Sand_Green | ring of 8 bars for clips |
| 3941 | Brick 2 x 2 Round (axle hole) | Reddish_Brown, Green, Red, White | spacer, holder, bud |
| 4032a | Plate 2 x 2 Round with Axlehole | Green, Dark_Green, Reddish_Brown | spacer between wheels, lift under a dish, base on an axle's end |
| 18674 | Plate 2 x 2 Round with 1 Centre Stud | Black, White, Reddish_Brown | flower centre |
| 85861 | Plate 1 x 1 Round with Open Stud | Black, Dark_Green, Reddish_Brown | boss, bar holder |
| 14769 | Tile 2 x 2 Round with Round Underside Stud | Yellow, White | daisy centre |
| 61252 | Plate 1 x 1 with Clip Horizontal | White, Red, Yellow, Bright_Pink, Medium_Lilac, Dark_Green | petal on a bar |
| 11476 | Plate 1 x 2 with Clip Horizontal on Side | Red, Dark_Pink, Light_Nougat, Yellow | petal on a rim |
| 35480 | Plate 1 x 2 with Round Ends and 2 Open Studs | White, Red, Bright_Pink | petal |
| 32607 | Plate 1 x 1 Round with 3 Leaves | Medium_Lavender, Green, Bright_Green, Magenta | petal, foliage |
| 24866 | Plate 1 x 1 with 5 Petals | White, Lavender, Yellow, Magenta, Dark_Pink | small flowers |
| 19119 | Plant Flower Stem with Bar and 6 Stems | Dark_Green, Green | spray of six small flowers |
| 98835 | Car Mudguard 3 x 4 x 1.667 with Curved Front | Red, Light_Nougat, Orange | rose outer petal |
| 93604 | Slope Brick Curved 3 x 4 x 0.667 Rounded | Red, Light_Nougat, White | rose inner petal |
| 3069b | Tile 1 x 2 with Groove | Red, White, Yellow | on a rose's inner petal |
| 11153 | Slope Brick Curved 4 x 1 | Yellow, White, Orange | long petal (sunflower) |
| 3960 | Dish 4 x 4 Inverted | Reddish_Brown, Black | sunflower centre |
| 49097 | Car Mudguard 3 x 2.5 x 1 | Red, Bright_Pink, Dark_Pink | rose petal (2024 sets) |
| 1686 | Shoulder Pad with Bar | Bright_Pink, Red, Dark_Red, Yellow | large petal on its bars |
| 39262 | Minifig Crown with 5 Points | White, Bright_Pink, Pearl_Gold | blossom, calyx |
| 15068 | Slope Brick Curved 2 x 2 x 0.667 | Red, Black | bud cap; pot side (10281) |
| 59900 | Cone 1 x 1 with Stop | Bright_Pink, Green, Reddish_Brown | bud on an axle end |
| 60478 | Plate 1 x 2 with Handle on End | Dark_Green, Bright_Green | leaf hinge in a clip |
| 3565 | Plant Palm Leaf 2 x 6 | Dark_Green, Sand_Green, Green | leaf |
| 90397 | Minifig Surf Board 2 x 6.5 | Sand_Green | long leaf, leaf tip |
| 2417 | Plant Leaves 6 x 5 | Bright_Green, Green | foliage pad |
| 13564 | Animal Cow Horn | Reddish_Brown | thorn |
| 48092 | Brick 4 x 4 Corner Round | Dark_Orange, Reddish_Brown, White, Medium_Nougat | round pot |
| 74611 | Plate 8 x 8 Round with Hole | Reddish_Brown, Black, Tan, Dark_Brown | pot base |
| 3031 | Plate 4 x 4 | Reddish_Brown, Black | soil bed inside the pot |
| 98138 | Tile 1 x 1 Round | Reddish_Brown, Medium_Nougat, Dark_Tan, Tan | soil, pebbles, rim |

## 5. Check your model

- `describe_model(like="botanicals")["style"]`: 14 measures against 10280, 10281 and 10349; under 150 parts it
  holds only `style.too_small`. Read `style.within` (of `style.of`), then each row of
  `style.outside_what_any_of_them_does` (`measure`, `here`, `theirs`, `where`, on some rows `what_sets_do`).
  Two of the three sets are outside on one measure each (10280 has no bricks, 10349 no slopes): decide by
  `what_sets_do`. Ranges: **on their side 9-45%**, **curved 15-28%**, plates 15-27%, tiles 8-39%,
  bricks 1.9-2.8% (10280 none), colours over 2% 7-18, parts per square stud 0.69-0.96.
- `review(like="botanicals")`: clear `must_fix`; read `look_at`.
- `theme("Botanicals", part="...")`: does the theme use the part, in what colour, in which sets.
- `physics()["stability"]`: `stands`, `tip_margin_ldu`; `sturdiness()`: grade and `least_push_n`.
- Renders: `render_model(views=[[20, 30], [20, 210]])` and a close `frame=[head ids]`. Look for petals
  evenly round and pointing out, a head that faces up or out (never a flat square), stems that lean on purpose,
  leaves that rise and curve, no stud field on any surface the eye meets first.

**Showcase: Anemone pot** (pictures `showcase_anemone_pot.png`, `showcase_from_above.png`). My own design: three anemones in a terracotta pot. White is straight and tallest,
with a node of three leaves. Red leans 22.5° to -x and has two leaves. Bright Pink leans to the front and is
the lowest. Heads are built as in (b) with an 18674 + 85861 Black centre, stems as in (a), and the pot as in
(e) with 12 Dark Orange rim tiles.
- 156 parts in 31 lots (42195 x13, 48092 x12, 98138 x24, 35480 and 61252 x8 a flower). 16 x 17 studs,
  551 LDU (22 cm) tall. `bom()`: every part comes in its colour.
- `describe_model(like="botanicals")`: within 7 of 14. Outside: curved 33% (15-28%) and brackets 19% (9-11%)
  come from the round pot and the 24 clips; plates 2.6% (15-27%), slopes 0, windows 0, bricks 3.2% (2-3%),
  1.04 parts a square stud (0.69-0.96). The sets use more plates and slopes in leaves and pots.
- `physics()`: stands, one piece, tip margin 67.7 LDU. `review()`: no `must_fix`. Its `look_at` is "50 parts
  reach past the base": petals and leaves, as meant.
- `sturdiness()`: "fragile". The pot tips over at a 0.13 N push at its top: it is top-heavy. The tall stem's
  seam opens at 0.83 N (0.36 N before its axle went down into the fill), the short stems' soil plate at
  1.63 N. The next step, not taken here: one plate across both halves of the fill.
- It took five runs. They fixed in turn the floating tie, the flat bends, a bare node whose leaves hit their
  neighbours, and the weak holder. Each run was about 1,900 brickcad calls, most of them dry runs for clip and
  petal angles.

## 6. Limits

1. **Angles are found, not given.** `attach(angle=)` is clamped to the seat's free intervals, and a listed
   pose may be upside down (a clip's seat 0 at angle 0 had its stud down): test the stud's axis. An interval
   may run through 0: [[350.78, 188.44]] is 350.78° on past 360° to 188.44°; a sweep that steps from 350.78 up
   to 188.44 tries nothing. Where you can, name the pose with `align=` and need no angle at all.
2. **A 157.5° bend on a cross axle leans only toward ±x or ±z**: a diagonal lean needs the bend's axle turned
   45° (a round pin hole), not tried here.
3. **Not in brickcad's library**: the theme's top marking part 7096 (leaf/petal 4 x 6), 6331, 6901 (sunflower),
   7613, 7905, 7033, 1941. Use 3565, 2417, 45301 + 90397 for leaves.
4. **Not proven here:** the 2024 roses' hold of 49097 and 1686 (shoulder armour on its bars); the bonsai trunk.
   Stems laid loose in a vase, as the sets' bouquets are, are loose pieces (mark them `loose_on_purpose`); (e)
   holds them in the vase instead.
5. A 15469 leafy round brick would not sit on a 67811's studs (it ran into the wheel): put a 3941 between.
6. `describe_model` counts parts; it cannot see an organic line. The renders decide.
