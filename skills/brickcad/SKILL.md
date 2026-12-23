---
name: brickcad
description: Design or rebuild LEGO models with the brickcad MCP tools (LDraw-based CAD for agents) - placing parts by their connectors, checking collisions and joints, simulating mechanisms (gears, linkages, pistons, steering), reviewing a design, rendering, instructions and parts lists.
---

# Building LEGO models with brickcad

brickcad is a CAD kernel made for agents. Every part is placed by joining real connectors (studs, pin
holes, axles, clips, hinges, ball joints); every change is checked for collisions and joints at once.

## Units and frame

LDraw units (LDU): 1 stud = 20 LDU, a plate is 8 high, a brick 24, a Technic hole pitch 20. **-Y is up.**
Rotations are 3x3 matrices, row-major, 9 numbers.
Left and right (with -Y up the axes are not the ones a map has): a figure or a vehicle that faces -z has its
own LEFT at +x and its own right at -x; one that faces +x has its left at +z, its right at -z. Seen from above
with -z at the top of the page, +x is on the page's left.

## Workflow

1. `parts_search("technic beam 7")` → part numbers; `part_info("32524")` → size and connectors (`c0 pin hole ...`).
2. First part of a model: `add_part(part, color)` (at the origin, or `at=[x,y,z]`). (`new_model(name)` starts
   an empty one, `open_model(path)` reads an .ldr / .mpd file, `save_model(path)` writes it.
   `bring_in(path, cell=[i, k], level=0, turn=90)` brings the model of another file into this one at a plot,
   with its submodels and stickers - a block a fellow designer built in their own file; names used here
   already are renamed, ids given anew, and `collisions` says if the plot is not clear. What the block marks as
   meant to lie loose (a fire engine parked in its bay) stays so in the scene, by its dotted id there
   ("p5970.p5932"); `list_parts(part=[the blocks' ids])` says where each stands and how many parts are inside
   (`list_parts(inside=id)` lists those). `reserve(cells=[[i0, k0],
   [i1, k1]], name="A")` keeps a plot for such a block: whatever is put into it later is said first, `into_reserved`.
   Building a block on a plot of your own: `reserve(cells=[[0, 0], [31, 31]], mine=True)` first - every call
   that puts parts in, in the model or a storey's submodel, then says first what reaches out of the plot
   (`past_the_plot`: a hand, leaves, a ledge, by how many studs on which side; a dry run by the cells it would
   take). A rule of the plan within your plot - the pavement row kept bare up to the canopies - is kept with
   `reserve(cells=[[64, 96], [95, 96]], name="pavement", levels=[1, 24])`: what reaches into it between those
   levels (a tree's crown, a figure's hand, a sill), in the model or a storey, is said by the call
   (`into_reserved`); the tiles under it and a canopy over it are not. A plan's rules for its builders: the
   planner keeps each in the site with its words - `reserve([[0, 96], [191, 96]], name="kerb_row",
   levels=[0, 24], why="row k 96 bare up to the canopies")`, a height limit `levels=[64]` (from level 64 up) -
   and each builder starts with `reserve(plan="site.mpd", name="A")`: the plot the plan keeps for block A
   and the rules over it, said by every call that breaks one and listed by `review()`; at the merge,
   `bring_in` says again what of a block breaks one. With no plot kept, they are held
   to the base the scene stands on (`past_the_base`), and what reaches down past its underside is said too
   (`below_the_base`: a held rod through the table and the board). A part of the main model that a storey lifted straight up
   would run into - a plant under a balcony, a figure on an upper floor put in the main model - is said the same
   way (`in_a_storeys_way_up`: the storey, its part, after how many LDU - a storey under the one the part is
   in, a roof's under its own storeys, is not said).)
3. Every further part: `seats(part, onto=[ids])` to see the ways it can join, then `attach(part, color, onto=[ids], seat=k)`
   (`dry_run=True`: the same reply, nothing placed). On a chosen stud or hole by its place: `cell=[i, k]` and
   `level=L` - `attach("4073", "Black", onto=[slab], cell=[13, 8], level=15)` hangs a lamp under the hole of a
   slab laid at level 15 - the slab's own level, its underside - over that cell (level 16, its top: on its stud). Seats come clear of every part around them; only where none is
   are they judged as `check()` judges, less than 0.9 LDU into a neighbour being tight - the reply says so (`tight`).
   - Narrow the choice instead of reading long lists: `using=[connector numbers of the new part]`,
     `to=["p3:c2"]` (connector 2 of part p3; several = any of them, add `to_all=True` to require all,
     e.g. the three root studs a wing must sit on; `onto=[a, b]` likewise takes a seat on any of the parts
     named - `to_all=True` keeps the seats that join every one, and without it attach says when the seat
     taken leaves one out), `near=[x,y,z]` + `within=` (a connector position as
     `connectors` lists it, not where the new part's origin will be).
   - `attach` takes the arguments of `seats` plus `seat=k` (call it with the same arguments to place the k-th
     seat of that list) and the placement choices `offset=`, `angle=`, `slide_to=` (attach only; seats lists).
     A slide with two free intervals: `slide_to=[x,y,z]` (where the part's own origin should be, as `at` in a seat row) picks the right one
     where `offset` may be clamped into the other - `attach` says when it clamped.
   - A seat that can slide along an axle or pin shows `offset` (where it is: the part's connector centre
     relative to the target connector's centre, LDU, measured along the seat's `axis` - positive is the way
     `axis` points) and `slide` = the collision-free intervals; their ends
     are where the part meets a neighbour (flush against a face). A seat that can turn shows `angles`
     ("any", free intervals in degrees, or a list), measured counter-clockwise about the seat's `axis`
     from the listed pose. Choose with `attach(..., offset=, angle=)`; values are clamped into the free
     intervals. `angle_points` says where the part's far connector (a cross block's pin hole, a beam's other end)
     lands at each listed angle, in world coordinates - pick the angle the book shows from that. A hinged
     part's seat (a door, a lid, a hinge plate) says `folds`: how far it turns each way from the pose shown and
     which way its far end goes (`its_far_end_goes`: up, down, +x ...) - a ladder that lifts 5 degrees one way
     and folds 95 the other is seated the other way round. To set a direction in world terms use `align` (works in `attach` too).
   - `align=[[0,-1,0],[0,-1,0]]` keeps only seats that turn a direction of the part onto a world direction
     (here: the part's top stays up); free-turning seats are turned to match. `part_info` gives the part's
     own directions to use here: `orientation.slope_faces` (where a slope faces, e.g. [0,0,-1]) and
     `studs_point`; so `align=[[0,0,-1],[1,0,0]]` makes a slope face +X. Two pairs fix a pose fully:
     `align=[[[0,0,1],[0,1,0]], [[1,0,0],[0,0,1]]]` (or the four in turn; a direction may be a word - up, down, +x
     ... -z) (a triangle on an axle: its tip down and its base running
     along +Z) - a seat's `angles` and its flipped twin cover all eight ways a flat part sits on an axle, and the
     listed `rot` shows only angle 0.
   - `holes=True` also lines holes up with holes, for parts that a later pin or axle will join (book order).
     A part with holes only against parts with holes only - a panel onto a beam - is seated so without
     asking (`holes_with_holes` in the reply): `seats("62531", onto=[beam])` lists where the panel's holes
     meet the beam's, `attach` puts it there, a pin through both then holds it.
   - If `seats` finds nothing, `why` says what failed (no fitting connector, everything collides with p7, ...).
     `attach` that finds no seat says the same in its `error` ("only 0 seats: p2:c2 is an axle hole ..."):
     print the whole reply of a failed call, not a word of it.
   - `seats(..., preview=True)` draws the candidates, numbered, on the model - compare with the picture you
     are following and pick the matching number.
4. Read the verdict that `attach`/`add_part`/`move_part` return, under the reply's `verdict` key
   (`reply["verdict"]["collisions"]`, not `reply["collisions"]`): `joined` (which parts, by which joint
   kinds), `collisions` (must be empty), `misaligned` (a joint a little off: fix it), `joined_to_main`;
   `joined_inside` names the placed submodel a joined part like "p24822.p21531.p21535" is in.
5. `check()` after each step: `collisions` and `misaligned` must be empty; `pieces` should be 1 unless the
   model really has loose items; `isolated` lists parts joined to nothing.
6. `render_model(lat=, lon=, highlight=[ids])` and look at the picture; `step=N` shows a building step.

## Designing a model from a request

Nobody hands you a picture: decide what it is, how big, in which colours, and - for anything that moves - how
the motion gets from the hand (a knob, a crank) to the part that should move. Then:

1. **Parts you can really get.** `parts_search("slope 2 x 2", color="Dark_Red")` lists only parts made in
   that colour; `colours(part="6003")` and `part_info` (`colours.most_common`) say which colours a part came
   in and in how many sets. A colour a part never came in makes the model unbuyable. When nothing of the
   kind was made in that colour the reply says so instead of coming back empty: `in_other_colours` has the
   parts that fit your words with the colours each was made in, and `note` says whether any part at all
   exists in that colour (a shade no set ever had: choose another). A row with `words_not_matched` lacks
   some of the words you asked for - read it before taking the part for what you wanted.
2. **Structure first, looks second.** Lay out the frame and the mechanism, bare; make it work; then dress it.
   Bricks, plates, slopes and tiles: `place_on_grid(part, color, cell=[i, k], level=h, turn=0|90|180|270)`
   (or `cell=[i, k], to=[i1, k1]`: the rectangle of cells its base is to take - the turn is found; a part
   that holds on by fewer cells than it covers - a curved slope with a nose, a plate with a lug - may be
   given the cells the WHOLE part covers instead: `taken_as` says which was meant, `other_ways` the other
   way round it could lie, and `turn=` or `face=` picks)
   puts the corner of the part's base on stud cell [i, k] with its underside h plates up, and answers with the
   cells its base `occupies`, the cells it `covers` when it reaches further (an inverted slope's overhang),
   `hangs_below` when part of it comes down under the studs it sits on (a plate with a pin hole beneath:
   how far and over which cells - what it stands on has to leave that room), and its `top_level` - no
   origins to work out. Mixing it with add_part: `part_info(part)["levels"]` says where level L puts the
   part's origin (3001: y = -24 - 8 L) and its top (level L + 3). `base_is` comes with a part that reaches
   BACK past its cell (the cell named is its
   base's corner, not the whole part's). `dry_run=True` shows these without placing (do it for any
   part with an overhang or a turn you are not sure of). `plan(level)` draws one layer as a map: `o` a free
   stud to build on at that level, `#` filled, `_` a smooth top (a tile's), `.` empty with nothing under it
   either (an opening: a stairwell, a hole) - instead of keeping count of cells by hand. The
   reply's `faces` says which way the part looks after the turn - a dict with whichever of these apply, each a
   world direction such as "+x" or "-z": `slope_looks_toward` (where the slanted face looks: its low edge is
   on that side), `tall_side` (the high end: the opposite side for a slope), `closed_sides`, `flat_sides`
   (the straight side of a half cylinder, a half cone, a quarter round: the round side is opposite),
   `glass_or_door_side` (the side a window's glass or a frame's door sits toward). `face="-z"` turns the part
   so that its side - side studs, a clip, a slope's face, glass, its tall side, its flat side - points that
   way, and says when the part has no side to face. A baseplate goes with its top
   at `level`, so what stands on it uses the same level.
   A part that would rest on another part's smooth top with no stud under it (a joint is made nowhere) is
   refused with an `error` and nothing is placed: seat it on a stud with `seats()`/`attach()`, or lay a studded
   part under it; for a part meant to lie loose pass `allow_unjoined=True` (on the table beside the model, with
   its holes in line for a later pin, or floating/off the studs, it is placed with a note or warning, and
   `check()` reports it loose). `add_part` likewise refuses a part resting on another's smooth top without a
   joint (`allow_unjoined=True` for a deliberate loose part).
   The same call builds on any part's own studs: `place_on_grid(part, color, cell=[i, k], level=0,
   on="p12")` counts cells and levels on p12's stud face whichever way it points (the side of a wall, a
   turned plate, a brick with studs on its side) - no world coordinates to work out for upright work. On an
   upright face cell [0, 0] is p12's first stud, i runs to the right as you face its studs and k up (the reply's
   `grid`); a part on fewer than half the studs its base takes is said (`on_few_studs`, with the cells the other
   way from `cell` when they hold it better). Side studs of bricks stacked stand 24 LDU apart, a part's rows
   of holes 20: a part two rows deep holds on one row of them;
   `origin=[10, 10]` shifts the world's grid half a stud for a model whose centre sits between studs.
   **Walls:** put the door frame and the window frames first, then
   `wall("Tan", cells=[[2, 2], [13, 9]], level=0, courses=7)` lays the four walls round that rectangle (two
   cells in one line: one straight wall) in 1 x N bricks, joints staggered, corners interlocked, leaving
   room for what already stands in the wall's line and bridging over it; `openings=` leaves further holes,
   `dry_run=True` shows the plan; `ids_by_course` has each course's bricks (`[{"level": L, "ids": [...]}, ...]`, for a step each: `set_step`). **Roofs:** `roof("Dark_Red", cells=[[2, 2], [13, 9]], level=18, eaves=1,
   gables=1, gable_color="Tan")` lays a gable roof of 45-degree slopes over that rectangle from the walls'
   top to the ridge - courses stepping in, joints staggered, the ridge closed with what the colour really
   has, the two gable triangles filled - and says where its top is. `pitch=33` (or 18) lays a lower roof,
   65 or 75 a steep one, and a list from the eaves up mixes them: `[18, 33, 45]` steepens toward the ridge
   as an East Asian roof does, `[75, 33]` is a mansard. `hip=True` slopes all four sides (a corner piece at
   each corner, the ridge capped with triple slopes; on a square, a pyramid) at 45 degrees, 33, 65 or 75 -
   `pitch=[75, 45]` is a hip mansard. `gables` in the reply lists each gable
   brick by course; `gable_leave=[{"cells": [[i0, k0], [i1, k1]], "levels": [15, 18]}]` leaves a hole in a
   gable for a clock's Technic brick or a round window. `longest=2` lays the roof in short slopes (the look of
   tiles), `gable_bricks="masonry"` the gables with a masonry face. What comes through a roof goes in with it:
   `chimneys=[{"cells": [[15, 8], [16, 9]], "color": "Reddish_Brown", "from": 0}]` builds the stack from
   `from` up through the slopes (or the ridge, or a gable's overhang) with a cap and pots; `dormers=[{"cells":
   [[5, 2], [8, 5]], "color": "White"}]` builds a dormer whose front stands on the course of studs nearest the
   eaves (or the walls' top), its window, cheeks and own small roof - the main roof is left open round it and
   goes on behind it; `openings=[{"cells": ...}]` leaves a hole for something of your own. A chimney or
   dormer that stands on nothing says so (`joined_to_nothing`). A door or a window's glass then goes in with `attach(part, onto=[frame])`:
   it seats shut, and `open=90` opens it 90 degrees the way it has room (`angle=` counts in the seat's own
   angles: a leaf on the far jamb of a pair stands shut at 180). The second leaf of a pair is the next seat on
   the frame once the first is on - list the seats again.
   Technic: `add_part(at=, turn="y90")` on the
   20 LDU hole grid is fine when you plan the grid yourself (-Y up; `turn` names quarter turns about the
   world's axes instead of a 3x3 matrix: "y90" lays an axle drawn along x along z, "x90" stands a part's +z
   up, several go in the order written - "y90 x90"); a beam laid before its pins answers
   `not_joined_yet` ("its holes are in line with those of p3": the pin will join it). `seats`/`attach` find
   the pose for you when the geometry is awkward (angles, axles, clips, balls). Read every reply's `verdict`.
3. **Make it move before it is hidden.** `mechanism()` after the bare mechanism stands: is there exactly the
   motion you meant, and nothing else loose? `drive(part, by)` turns it and reports every body's travel,
   the gear ratios, and where it stops and against what. Fix clearances now - bodywork added later hides
   them. Then `room(keep=True)`: the travel of every motion is noted in the model, and from there each
   part you place says in its verdict when it stands where a moving part comes (`in_the_room_of`) - the
   bodywork is told while it goes on, not after. `room()` takes all of them through their travel again.
   A linkage is easiest built open and then closed: place the links on their first joints, and
   `close_loop("p5:c2", "p9:c0")` or `swing_to(...)` turns them until the last holes line up (see below).
   System bricks on a Technic frame: Technic bricks (3700, 3701 ... holes between the studs, 10 LDU below
   the top) are both; a half pin (4274) in a beam's hole gives a stud on the hole's axis, so plates sit on
   the hole grid - and a beam with a hole at its middle carries an odd-width body centred, one without, an
   even one.
4. **`review()` before you say it is done** - one call for the whole list: loose pieces, collisions, does it
   stand, gears jammed or nearly meshing, shafts that slide out, things hanging on one pin or one stud,
   colours parts never came in, part count, size in studs and centimetres. Clear `must_fix`; read every
   `look_at` and decide. One of them is never a matter of taste in a vehicle: "two large rigid parts of the
   model are joined on ONE line" - a chassis in two halves on a pin or on two pins in a row, a cab on one
   pin. It folds there when it is picked up: tie the two with a pin or a beam off that line (the mechanism
   lists the same under `large_bodies_on_one_line`, and such a body shows up as a motion nobody asked for -
   "the whole chassis turns" when a knob is driven).
   **`sturdiness()` says whether it holds together** - say it when you report on a model, a big one above all:
   its `grade` (sturdy / holds / fragile / falls apart) and its weakest places in numbers, never "it should be
   sturdy". Every place held by studs alone is weighed - each course of a wall or tower with all that stands
   on it, an overhang, what hangs below, what is fixed on its side, each piece on its feet: `safety` (how many
   times its own weight the studs there hold), `push_n` (the newtons at its top that open the seam; a light
   touch is 0.5 N) and `tilt_deg`, each place with where it is (`unit`, `held`, `on`, `at`, `seam_height_cm`)
   and its `fix`; `grade_set_by` names the places that set the grade and why (the summary says the worst). A
   model that stands on the table on its feet may tip over there though its seams hold - "tips over", not
   "opens", and `seams` grades the seams apart (a bouquet in a vase, a slim tower: widen its foot, or fix it
   to its baseplate or to what is beside it).
   **What slides** though no seam opens is `slides`, in the same reply: a shaft nothing stops in its round
   holes (an axle, a long smooth pin, a stem), followed until it is off what holds it - its weight against
   friction (0.4): out as it stands (`tilt_deg` 0: it falls apart), out at a bump's tilt (under 5 degrees:
   fragile, for 100 g and more) or when the model is carried tilted (under 15: it gives first), or only turned
   over; or it slides a way and stops (`travel_ldu`). The table stops what slides down. And a piece
   joined to nothing that rests on another (a car on a street, a figure on a floor, a roof laid on its walls):
   flat on it, a tilt of 22 degrees or a push of 0.4 times its weight slides it away; on wheels that turn
   (tyres, a train's wheel sets, a bicycle) a few degrees roll it away - stand it among studs or against a
   stop, join it, or, a parked car, a train on its rails, mark it `loose_on_purpose` (said, not graded).
   What stands on the table by itself - a baseplate, a length of track - is a piece of the scene, not loose.
   review() carries the grade (`facts.sturdiness`, `slides` in a line) and puts what falls apart in `must_fix`
   - "slide out of the model under their own weight" for a shaft - and in `look_at` what a 15 degree tilt
   slides or rolls away, and a shaft that slides more than a stud before it stops (a bush either side). Mend
   `falls_apart` always; a `structure` that is fragile gets more studs across its seam further out, a plate
   tying it to its neighbours, or a support under its far end; a light `detail` a touch knocks off (a chimney
   on 4 studs, a tree on 2) is said in the report, and fixed where it matters. A scene of 375,000 parts is
   weighed in about twelve seconds after its check(). A scene of more than 60,000 parts opens without its
   check (`health` says so) - in seconds; check(), review() or sturdiness() check it: at 375,000 parts check()
   takes about a hundred seconds, review() about seven minutes (give such a script the time), and a change -
   a part moved, put in or taken out - half a minute to a minute. plan(cells=...) of a few cells and
   list_parts(box=...) read only the parts there (seconds); inspect_part works out a verdict for each new
   state of the model (ten seconds on such a scene, then a second for each question until the next change).
   The check is kept for as long as the session lives - through the MCP server, from one call to the next;
   a script started afresh pays it again, so mend such a scene in one script, not in many short ones.
   `assembly_check()` asks what a builder asks: can every part be put in - in the order you built it, or in
   any? A part shut in by what was built before it comes back with what is in its way and the part it has to
   go in before; review() lists these too. Two things it knows that are easy to forget: **a pin's collar
   goes through no hole** - a pin goes into one of the two parts it joins and the other is put on over it,
   never after both (so "beam, beam, then the pins" is out of order) - and **some parts only go in as one
   piece**: two bricks pinned to each other cannot come down on a plate one after the other, a beam held by
   pins two ways cannot be pushed on either way. Those come back under `put_in_as_one` ("built apart": put
   together on the table in the order given, then pushed in whole), and the order that works has them as a
   list within the list. `in_that_order` is the answer for the order as you built it;
   `can_be_put_together` only says that some order exists. A part behind something that opens (a pilot
   under a canopy, cargo behind a hatch) is tried with that swung open: it comes back under
   `goes_in_with_something_turned_aside` with what to open and how far - not as an error.
   **Nothing is built in the air**: `built_in_the_air` lists groups your steps put in place two steps or
   more before anything holds them (an actuator drawn where it will hang, three steps ahead of the shaft
   it hangs on) - plan_steps() moves them up to what ties them in (`moved_later`). Give a sub-assembly the
   step just before the part that ties it in, not an early one. A large module built over several steps of
   its own and joined to the rest later (half a chassis) keeps its steps: `built_on_the_side` names it, its
   `ids` every part of it - `make_submodel(ids=...)` gives it pages of its own.
   `take_out(part)` asks the same of one part in the finished model: can the battery be taken out from behind
   its hatch, the figure lifted out of the cockpit, the crate off the truck - and which way (one straight
   push, or two moves: "up by 8.5 LDU, then -z"), or with what swung open first, or what bars it. Any part
   of a minifig's body asks it of the whole figure, with what it wears and holds (`figure`), not its seat.
   `plan_steps()` then gives the model steps it can really be built in (your steps kept where they can be
   built, only the parts that must come earlier moved, a piece that goes in whole in a step of its own; a
   model without steps cut into steps of a few parts - and with keep_steps=False, cut anew from below:
   nothing before what it stands on, whatever order the file has), and `make_instructions()` draws them: a design is
   not finished until someone can build it. plan_steps() also brings forward the parts the booklet would
   draw hidden on their page - put in under a canopy, inside a room, beneath an overhang after what hides
   them - to a step right after what holds them (`brought_forward`; `still_hidden`: those no step shows).
   `make_instructions(dry_run=True)` says in seconds which pages hide new parts, drawing nothing: look
   after each change of the steps, draw the booklet once. A submodel placed whole on a page (a building set
   down in a scene) counts as seen when any of it shows - its insides are on its own pages; a second
   plan_steps() changes nothing that the first left (`changed: 0`). Run assembly_check() again after plan_steps(): it should say
   `in_that_order: true`. Within one step the file's order is the order found too (`file_order`), so a
   check of the same steps reads them the way they were planned; `steps` in the reply is the model as it
   stands after the moves, `moved_later` what went where. A step still too big splits by hand without
   renumbering: `set_step(ids, n, insert=True)` gives those parts step n of their own and moves the rest of n
   and every later step one on (`n + 1` to put them after the rest).
5. **Look at it.** `render_model(views=[[25, 35], [25, 215], [10, 90], [75, 0]])` shows several sides in one
   picture (transparent parts are drawn see-through; each panel `width` x `height`, the picture's `size` in the
   reply); compare with
   what was asked, not with what you intended. A clean review says nothing about looks or about whether the
   model does what the request wanted.
6. **A display model - a building, a street, a scene - is set against the sets.**
   `describe_model(like="modular")` (or "architecture", "landmark", "ideas") measures it against the official
   sets of that family in fourteen numbers taken from the parts: different shapes and lots per 100 parts,
   colours that carry weight, the shares of tiles, plates, bricks, slopes, round parts, windows, parts that
   turn the studs, parts lying on their side, small parts, parts per square stud. A model can pass every check
   of its brief and be nothing a designer of sets would make - flat walls of plain bricks, nothing built
   sideways, studs showing: the first modular building made here had 4 of the 14 within what the 14 official
   ones do. Under `style`: `outside_what_any_of_them_does` names each such measure with what the sets do there
   and part numbers to start from; `their_parts_little_used_here` the parts at least half of those sets use that this
   model hardly does (1 x 2 plates, 1 x 1 round plates, headlight bricks, cheese slopes ...) - where a set's
   detail comes from - with how much of each lies on its side in theirs. It takes a second: ask after the first storey, not after the roof - a facade is
   cheaper to re-think than to re-clad - and again with `review(like=...)` at the end. It counts parts and
   does not look: a number inside the range is no praise, and the renders decide.
7. **A body - a car's, a cab's - is shaped before it is clad.** `describe_model(like="car")` (and
   `review(like="car")`) sets the body against 12 official Technic cars with the wheel as the unit: how much
   of the length is as high as the roof, how high each end and the roof stand in wheel diameters, the share
   of parts at an angle to the grid, panels and the ways they face, how much of the side view and of the plan
   is filled - and `top_line`: the height of the top at 16 places from nose to tail, beside the lines of four
   of theirs. A body can pass every check and be a box: the first super car made here had a bonnet as high
   as its roof. Decide the line first - which stations are bonnet, screen, roof, tail - then fill it.
   On a chassis that is given, FIRST `room(keep=True)`: every motion it has - the steering, each spring, a
   lever - is taken to its two ends and noted in the model with that travel, and with it the line of the
   chassis' top (`floor`). What moves needs room that a model standing still does not show, and from then
   on it is shown: a placing call's verdict says `in_the_room_of` when the part stands where a wheel comes
   at full lock or bump (not a collision as the model stands - one a turn later); `cover()` says it of its
   panels and lists them last; `room()` takes every noted motion through its travel again in a few seconds
   and names what stands in its way (`in_its_room`), and gives each tyre's way up (`wheels`:
   `comes_up_studs`, lock and bump together); `review()` does the same and will not pass a motion that
   lost its travel. A door, a bonnet, a bed built later: `room(keep=True)` again once it turns - and what
   you then put on it goes with it (`goes_with`), with the standing parts it meets on the way said at once
   (`on_its_way_meets`).
   Then the profile, BEFORE the first panel: its `top_line` is the floor under your body
   (`above_the_floor_studs`: how far your top stands above it, place by place), and every stud you stand
   above it at the nose and the tail counts against the car's line. `a_stud_above_the_floor` is what that
   floor lets a body's line be - the two measures of the line for a top lying a stud above it from end to
   end, beside yours and the sets': what you stand above it is yours to bring down, what it stands above
   the sets is the chassis'. `wheels` sets the air over each tyre
   against how far it comes up (`more_than_it_needs`). The third body made here was told at the start that
   its chassis stood 1.3 to 1.5 wheels high at the nose, where the sets stand 1.0 to 1.2 - and laid its
   bonnet and fender tops two to five studs above the floor there: 86 per cent of its length came out as
   high as the roof, where no set has more than 67. A bonnet lies between the towers, flush with them, not
   on them. A wheel arch clears the tyre by how far the tyre comes up and a stud - on that chassis 2.5
   studs at the front and 1.9 at the back; the arches of the sets stand 0.1 to 2.6 studs over their tyres.
   - `cover(corners=[the four corners of an area], outward="+x")` lists the panels that fill it, each
     already moved so that its holes meet free holes of the frame (`pins_ready`, `pin_pairs`, `meets`);
     `runs_into` and `in_the_room_of` say what a panel laid there would be in, now or when something moves.
     `cover(..., place=0)` lays the first with a pin through each pair - one step, one `undo`.
     `panels(long=11, wide=5)` or `panels(kind="curved")` is the catalogue: by size, kind, which side is the
     skin, how many holes run through it and into its edges.
   - `hole_map(<part number or id>)`: where a part's holes are and which way each runs, in words and as
     maps face by face. A panel has holes in five directions; a guess costs a rebuild.
   - `join_holes(a, b)`: the connector that takes two holes at an angle, or whose lines pass each other
     (a panel's edge hole and a hole of the frame at right angles to it); `place=0` puts the first in.
   - `strut_places(parts=[the leaf], about=<a hole on its hinge line>, want=30)`: a panel that stands at
     a slope is a triangle - hinge, leaf, strut. Which beam goes between which hole of the leaf and which
     of the body; `place=0` turns the leaf there and builds it, pins and all (one `undo` takes it back).
   - `sweep(parts=[the door], about=<a hole on the line>, toward="up", want=70)` before the hinge exists:
     how far the leaf opens either way, every part in its way with the angle it is met at, the box it goes
     through (what you build there later is in its way). `slab=[[x0, y0, z0], [x1, y1, z1]]` stands for a
     door not built yet. `hinge_places(parts=[...])` lists the lines that have a hole of both sides, each
     with how far it opens and what ends it.
   Render from the side and from three quarters after each stage: the numbers say where the body differs
   from what the designers of those sets do, not that it looks right.

## Static scenes: streets, gardens, buildings

A display model - a modular building, a garden, a street corner - is a thousand parts and more, most of them
laid in patterns. Lay them in bulk and spend the calls on what makes it good: the facade's relief, the
details, the colours.

Working from scripts: every Python process is a new session, empty. End a script with `save_model(path)`
and start the next with `open_model(path)` - the ids are kept - instead of laying the thousand parts again
for each change (a garden's designer laid its 1,000 parts again for every fix). What a check worked out is
kept in BRICKCAD_OUT/.brickcad-cache for the next script: opening a model checked before takes about two
seconds, not the six its first opening took at 8,000 parts. A script that builds the whole scene from
`new_model` may be run again after each fix: the calls it makes as it made them last time are answered from
that run (a 5,000-part street's build script: 68 seconds the first time, 4 the second; mending its last roof,
33) - the answers are what working them out again gives, and from the first call that differs all is worked
out as usual. So keep the build in that order - what changes least first - and a fix late in the script is
cheap. When few of a run's calls come from the runs before, its closing line says which call first went another
way (`call 212 (wall) was the first that was not`). The calls after it are worked out again until the model
stands as it stood in a run before - after probes put in that change nothing (`list_parts`, `describe_model`,
`review`, `check`, a picture), or another edit that comes to the same model: from there that run's answers are
taken again (`it stood so again 2 times`; a restaurant's 366 calls with three probes put in after its second
stage: 10.6 s, not 95). A dry run moves the revision on and an edit that changes the model changes it for every
call after: those are worked out to the end. Scripts run meanwhile in the same folder (a probe, a render) take
nothing away, and nor does saving along the way (`save_model` after each stage into the file the last run ended
with). `plan_steps`, `assembly_check` and
`make_instructions(dry_run=True)` go again only through the submodels that changed since they last went through
them. A part laid in a colour no set had it in is said on stderr at the call that laid it (and again at the
end), not only in bom(). `new_model("block_E")` keeps the name as given in the reply; `in_the_file` is the
name the saved file holds it under (LDraw's names are lowercase there).

A scene of several thousand parts - a block of three buildings, a castle, a station - is built as the sets
build theirs: each building, each storey and each roof its own submodel (placed in the scene with
`add_part("bakery.ldr", at=[...])`, a storey in its building the same way), and what repeats - a lamp, a
bench, a window with its frame and shutters, a carriage - one submodel placed as often as it stands. Every
call works in the model `model=` names and checks that model: a part put in a storey takes about a fifth
of a second, in the whole of an 8,000-part street half a second. Where that model is placed in the
main model, its reply says too what the new parts do there (`in_the_scene`: `joined_outside` - the walls of
the storey below they stand on -, and `collisions` with what is outside it, named as the main model names
them; such a collision is the reply's first key, `collides_in_the_scene`): place the storey in the scene
first, then build it. Look at the whole with `check()` and
`review()` when a building is done and at the end (an 8,000-part review takes about twenty seconds, its
booklet of a thousand pages under a minute), not after every change.

- **Many parts in one call:** `place_many([[part, color, [i, k], level], {"part": ..., "cell": ..., "level":
  ..., "turn" or "face" or "to" or "on": ...}, ...])` - the furniture of a room, a row of lamps, a facade's
  details. One change (one undo), one check after the last part instead of one a part (on a 1,000-part model
  a single placement is mostly that check). `errors` names the items that went wrong, by index; the rest are
  placed - `not_placed` and `errors` then come first, and stderr says it at the call (a 2 x 4 tile asked over
  2 x 2 cells). `joined_to_nothing` and `collisions` cover the whole batch - a part laid where the one under it has
  no stud hears where that one's studs are (`under_them`: a spindled fence 30055 has them at its two ends only),
  a curved slope 11477 laid with its tall end on an edge and its low end out over nothing the 1 x 1 plate under
  its tall end that holds it (`a_plate_under`; place_on_grid says the same). A part resting on another part's
  smooth top with no stud under it is **refused** - the item goes into `errors` and is not placed; a part meant
  to lie loose (a tipper's bed, a load) takes `"allow_unjoined": true` on its item. A part floating in the air
  or off the studs keeps its note/warning (and `check()` reports it loose); parts on the table beside the rest
  and parts whose holes line up for a later pin are allowed too (with a note);
  `reach` names the parts that reach
  past their cells (a chair's back, leaves), and of those that run into something `other_turns_here` gives the
  turns at which each goes in clear where it is (leaf plates 32607 side by side: one turned 90). `dry_run=True` places nothing and says what it would give,
  with the cells each item would take (`occupies_by_item` - kerb tiles turned the wrong way show as cells two
  rows further than meant); `leave_out_colliding=True` places only the items that collide with nothing
  (`left_out`: the first 40 with what each runs into, `left_out_items`: every one by its index).
- **Where something fits:** `where_it_fits("4079", cells=[[i0, k0], [i1, k1]])` - or `"minifig"` - lists the
  places in an area where it stands clear and held, its reach counted, each as the cell and turn (face) to
  place it with: one call instead of placing, looking and undoing. `figure={"arms": [120, 0], "headgear":
  "3878"}` tries the figure in its pose. Paved already: the studs under the tiles are tried too, and such a
  place says the cells to `unpave` first and `then` the two calls - no paving left out by guess. place_on_grid's dry run says
  `reaches_past_its_base` in LDU, and `minifig(dry_run=True)` looks before a figure is placed.
- **Paving:** `paving([[i0, k0], [i1, k1]], colors={"Light_Bluish_Grey": 4, "Dark_Bluish_Grey": 1},
  style="random", border="Dark_Bluish_Grey")` tiles every free stud of the area (what stands there - a lamp,
  a wall - stays; `leave=` keeps rectangles open, and `unpave([[i0, k0], [i1, k1]])` takes the tiles off an
  area paved already - a tile reaching out of it is tiled again outside - so a stall, a figure or a tree put
  later finds free studs). Styles: random, slabs, running (brick pavers), planks
  (a wooden floor), basket, checker (two colours), cobbles, stones (stepping stones with studs between),
  fewest (the largest tile made in the colour wherever it fits, up to 8 x 16: a hall's floor round its
  exhibits in 53 tiles where 1 x 2s took 530; `sizes=` limits them). colors= may be one comma list,
  "Tan,Dark_Tan" (equal shares). On a site with plots kept for blocks its tile share is the site's alone
  (`site_only`): hold the scene to the modulars' share once the blocks are in.
  `dry_run=True` returns a `map` of the pattern (one letter a colour, upper and lower case tile by tile).
  Official modulars mix tiles with plates and studs: pave the pavement and the floors, not every surface -
  past 22% of the model's parts in tiles (the most any of them has) paving's reply starts with a `warning`.
  Water is `Trans_Light_Blue` (with some `Trans_Dark_Blue`); a colour no tile is made in is said at once,
  with the nearest colours that have tiles (`no_tile_in`).
- **Ground:** `terrain(heights, cell=[i, k], color="Dark_Tan", top_color="Green")` raises it from a map of
  heights in plates (rows = k, columns = i): bricks inside, the top plate in the top colour, 45-degree and
  cheese slopes where it drops (`slope_color="Dark_Bluish_Grey"` for rock). A bank, a rockery, a terrace, a
  lawn a plate up - then paving, scatter and trees go on its top (level + height). The map's outer edge is
  not a drop (no trench along the base's border): give the map a rim of 0s for a hill that falls away on
  every side, or `edges="slope"`.
- **Plants and small things:** `scatter(["24866:Yellow:2", "33291:Magenta", "32607:Bright_Green"],
  [[i0, k0], [i1, k1]], share=0.3, seed=1)` puts them on free studs at random, turned any way (a part on one
  stud takes any turn), none in another or in what is there - flower beds, grass, leaves, fruit on a stall.
  Only what a stud holds is scattered: a stem or a flower head that goes on a bar is `left_out`, said first.
  `tree([i, k], "round" | "small" | "layered" | "pine" | "cone" | "bush" | "bamboo")` ("layered": flat pads
  of leaves in tiers up a bare trunk - a garden pine; a tall round tree grows its crown down the trunk) stacks a tree on one stud and
  turns its leaves clear of what stands round it; where its crown has no room, it stands on the nearest free
  stud within `near=2` studs that has (`moved_from`; `near=0`: there or nowhere - refused, with `in_the_way`).
  One that runs into something once placed (a crown into leaves turned between the cells) is taken out again
  and stood on the next cell with room, in the same change (`ran_into`).
  `takes` says the room it takes, crown and all (cells, levels, how far past its stud's cell); a dry run is
  held to the plot and the areas kept by that room - try a tree by a row kept bare before planting it.
  Leaves spread past their stud: the reply of every scene tool says what it laid past the base
  (`reaches_past_the_base`), and `review()` lists every part that reaches past it. A part that reaches out
  to one side of its stud (bamboo leaves 30176, a lamp's arm) faces that way with `face=` (`reaches_out`).
  A dish turned dome up (4740) goes on one stud by its middle hole - on a 1 x 1 round plate. A 1 x 1 round
  part (plate 6141, brick 3062b, cone 4589) sunk among four studs - in the middle of a 2 x 2 - is held by the
  tube under it: the sets centre a dish on a round 2 x 2 brick 3941 so - a 6141 in the middle of its four studs
  (add_part at the brick's own `at`, 8 LDU up), then attach("4740", onto=[that 6141]); the dish never goes
  straight onto the 3941's studs (set 5571).
- **Decks and platforms:** `slab([[i0, k0], [i1, k1]], "Reddish_Brown", level=12)` fills an area with plates
  two layers thick, the seams of one across the other's, so it holds as one piece over posts or a gap
  (`holds_together`); `leave=` keeps openings, what stands up through it is gone round (`gone_round`).
- **Stairs:** `stairs([i, k], "+x", to_level=19, model="floor1.ldr")` - from the floor at their foot up to
  the next, steps a brick high (`rise=`) and a stud deep (`tread=`), tiles on the treads, the top tread level
  with the upper floor; the floor plates over them - in the upper floor's own submodel too - are cut where a
  figure going up would hit its head (`headroom=14` plates) and the rest laid again (`opening`, each part's
  cells; `opening_cells` the whole opening as one span, for the railing round it) - and what lies on a cut
  plate (tiles) is cut with it; what else is in the way is named (`in_the_way`). `dry_run=True` first:
  `run_studs` says how long they come out.
- **Facades:** `wall(...)` takes `thick=2` (a wall two studs deep), `bricks="masonry"` (bricks with embossed
  stones) or `bricks="logs"` (log-textured bricks), `mix=[{"color": "Reddish_Brown", "share": 3}, {"color": "Dark_Orange", "share": 1}]` (weathered
  colours brick by brick), `quoins="Light_Bluish_Grey"` (corner stones), `bands=[{"courses": [6, 6],
  "color": "Tan"}, {"plates": 1, "after": 5, "color": "Tan"}]` (string courses, a cornice of plates; courses
  are counted from 0, the wall's first being 0), `longest=2` (no brick longer than 2: more parts and a finer
  look in a colour with no masonry face - red; `bricks="masonry"` in such a colour lays plain bricks and says
  so, with the colours that have the face), corner stones that keep their ends off the studs of jumpers
  under a window frame, `wall(model=<a storey>)` laid on what stands under the storey in the scene,
  `openings=[{"cells": ..., "levels": ..., "arch": "auto"}]` (an arch over a door: holes 1, 2, 4, 6 or 10
  wide), and
  `snot=[{"courses": [6, 6], "cells": [[3, 2], [14, 2]], "face": "-z"}]` (bricks with side studs facing
  the street - one cell or a run, in a wall one or two thick: `snot_ids`, one list - build window surrounds
  and relief on them with `place_on_grid(..., on=id)`). Arches put in the wall's line first keep their whole
  box open (two inverted arches and an arch: a moon gate); a window frame standing a plate off the courses
  gets plates round it - over a frame whose one stud stands between two cells (the 30044 arched window) a
  jumper, 15573 (`jumpers_on_a_stud_between_cells`; a brick course laid straight on such a stud joins nothing
  there: `laid_over_a_stud_between_cells` says where). `"arch": "auto"` picks an arch that stays under the
  wall's top; one named that would stand over it is laid and named (`arch_over_the_wall_top`). Masonry lays the embossed face wherever the colour has it (`masonry_face` says when
  it could not: White and Dark_Red have it only as 1 x 2). Official modular facades are never one flat
  plane: bands, sills, pilasters, a cornice that steps out.
- **Cladding (SNOT on a facade):** the official modulars turn 4-20% of their parts on their side - tiles,
  plates and round plates on bricks with side studs: sills, string courses, friezes, a smooth rendered storey.
  Build the wall plain, then `cladding(cells=<the wall's line>, face="-z", levels=[3, 6], part="tile",
  color="White")` lays a band on each brick course between the levels (the course's bricks become 87087 /
  11211 / 30414 looking out, split where they must be), `every=2` every other course, `depth=2` a plate under
  it (16 LDU out), `part="round"` a frieze of 1 x 1 round plates, `colors={...}` a mix. `rows=0` (or N) makes
  a panel instead: plates and tiles lapped in two layers, 20 LDU rows up from the lowest course in the levels,
  hung on that course and every course whose row is one of the panel's, open wherever the wall behind is open -
  one call clads a storey round its windows (`left_open`). A band covers the top 20 LDU of its course; a panel's
  rows do not meet the courses' 24 LDU, so an opening shows a few LDU of brick inside the panel's. The reply's
  `sideways_now` is the model's share of parts on their side (the modulars' 0.036-0.195).
- **Figures:** `minifig(seat=<chair id>)` sits a figure on a chair (4079: its seat is a plate above what
  it stands on) or a bench, looking away from its back; called again on a bench, the next figure takes the next
  place with a stud clear of the first - a bench 6 studs long seats two clear, 8 three; on one 4 long the
  second sits shoulder to shoulder, its arms 1-2 LDU into the first's (`seat.shoulder_to_shoulder`).
  At a table, the café tables of the modular buildings (10243, 10246, 10261, 10270) stand the underside of
  their top 4 plates over a 4079 chair's foot - 3 over the seat, half a plate over a seated figure's legs; a
  seated figure in a table's top hears how many plates to raise it and how many studs to set it off
  (`runs_into.table`). `clear=True` places a figure only where it runs into nothing - else an error naming what it would hit, and
  nothing placed; `child=True` stands a child on short legs (41879a, 16 LDU shorter; it does not sit). A
  figure in a storey whose feet are on the baseplate under it hears `joined_in_the_scene`, not "joined to
  nothing". Arms raised to clear a counter never go into the
  figure's own head, nor arms asked up into its own hat or hair: such an arm stops at the nearest pose clear
  of it (`arms.moved`). Stand it a cell back for the arms to hang. What a figure holds goes on its hand:
  `attach("37178-f1", "Lime", onto=[ids["hand_right"]])` puts a rolling suitcase in it by its handle. A thing
  held by a handle across it (a case, a bag, a lantern) hangs by its own weight, as near straight down as it
  is clear: a long-handled case rests against the floor, as one pulled along (`held`); `hang=60` hangs it 60
  degrees from straight down toward the way the figure looks (negative: back). With `arms=[-30, 0]`
  the arm is held back; `turn_joint(<item>, about=<hand>, angle=)` turns the item in the hand. Held a given
  way: `attach("10172", "Pearl_Gold", onto=[hand], align=["up", "up"])` holds a trophy upright,
  `align=["up", "up", "-z", "forward"]` a loudhailer pointing where the figure looks - the wrist turned and the
  arm raised for it (`held`). A part with a hole under it is held by that hole over the tip of the hand's C:
  a round plate or a tray 29635 with `align=["up", "up"]` (as level as it goes clear of the figure: `held` says
  how many degrees off, `exactly_so_runs_into` what the exact pose hits), a surfboard 90397 with
  `align=[[0, 0, -1], "up"]` (nose up); `turn_joint(<it>, about=<hand>)` turns it on the hand. A runner: `minifig(..., stride=[35, 0])` swings the right leg forward, the figure
  on its left foot; `turn_joint(<a leg>, about=<the hips>)` swings a leg off its stud by itself. A violin
  69947 is held by its neck; a book a hand holds is 24324 with its cover 24093 (33009 has no grip). A
  baby (24067, bundled) lies on a stud by the holder on its back - one stud with nothing round it (a 1 x 1
  plate, a jumper's middle); a satchel 61976 has no grip (a basket 93092, a briefcase 4449 instead). A bar
  (a carrot's top 33183, a flower stem) goes into a hollow stud - 85861, 3062b, the cones 4589 and 59900 -
  not onto a plain one. A beach umbrella 958 goes on its stand 957 (place_on_grid the stand, then attach the
  umbrella onto it: 170 LDU up, as the sets have it). A rowing boat 2551 sits on no studs (its holes stand a
  little above its bottom; the sets keep it apart, a model of its own): lay it loose - add_part over the water,
  move_part(by=[0, 120, 0], until_contact=True), loose_on_purpose.
  A rider: `minifig(seat=<horse id>)` - as the castle sets have it, standing in the saddle (4491) on its two
  studs, legs straight under its flaps, looking the way the horse looks; a horse with no saddle gets one. A
  horse rearing or on a slope (up to 60 degrees) carries its rider leaning with it. A figure takes more than
  its two studs: arms half a stud out either side, hands a stud in front (`takes`: the cells it covers and how
  far past its feet's cells it reaches, side by side). `minifig(cell=[i, k])` puts its feet
  on [i, k] and the cell beside it (`feet_on`; its middle is where they meet); where its body would run into a
  wall, a column or a counter's top there it stands on the nearest cells clear of it within `near=1` stud
  (`moved_from`, `moved` - the reply's first keys; `near=0` keeps it where asked, and `body_into` names what of
  it runs into what).
  Hanging hands in a counter are raised onto it first (`arms`); only an arm no pose clears - a wall beside the
  figure, columns either side - moves it. A hand asked into a table's
  tile or a container by a little is raised or lowered to the nearest clear pose within 25 degrees
  (`arms.moved_clear`).
- **A string of flags:** `bunting("p41", "p77", colors=["Red", "Yellow", "Blue"])` hangs a braided string
  between a free stud of each part - two lamp posts, a facade and a tree - and flags (44676a) on it by their
  clips: the shortest string made that reaches (11, 21, 31, 41 studs; `length=`), sagging as that string
  does (`sag_ldu`); `flags=` how many. It counts as its part in the parts list; the flags hang loose on
  purpose (the checks do not see the string), and `collisions` says what they run into. A pole topped with a
  1 x 1 round plate takes a string; two strings from one pole: the second's end sits on the first's end stud.
  `dry_run=True` hangs nothing and says the same. Ends a stud or two further apart than a string reaches take the
  next string up, sagging far (`why_this_length`): a 21-stud string reaches 20 studs - set posts for it.
- **What is meant to lie loose:** a tram on its rails, a car parked on the street - `loose_on_purpose([id],
  why="...")` (kept in the file): `check()` and `review()` list it apart instead of as a loose piece. A placed
  submodel marked so is meant as the one piece it is built as: a part loose inside it is still told (mark that
  part's own id, "p5.p4", if it is meant). Two pieces with a gap between them: `check()`'s `floats_over`
  says which stands over which, how far, and the move_part that sets it on.
- **Baseplates side by side:** a town's or a campus's baseplates laid edge to edge, each with what is built on
  it, stand on the table as modular buildings do - `check()` and `review()` list them `on_the_table`, not as
  loose pieces: no plates over the seams needed. Lay them first; what is put in before the baseplate under it
  goes in with that baseplate (`plan_steps()` moves all such at once, `on_its_base`).
- **Track:** straight track 53401 sits on a baseplate's studs (`place_on_grid("53401", cell=..., level=0)`:
  12 studs under its three inner sleepers) and joins the next track laid end to end, 320 LDU on - no plates
  over its ends to hold it down. A siding wants a point: LDraw has none of today's plastic track, only 9V -
  `75541c01-f1` / `75542c01-f1` (right / left, with its lever), with 9V straight `74746` and curve `74747`.
  Their ends join each other (not 53400/53401's: lay the line round a point all in 9V) and the end sleepers
  sit on studs; a point's entry is its -x end, 640 LDU from its straight exit, and the branch leaves at 22.5
  degrees. A 9V straight's end tabs reach 9 LDU past the joint each end (338 LDU long, ends 320 apart): a run
  laid end to end is its pieces' length and 0.9 stud more - leave that room where it meets a wall or the base's edge. Under the point's cover plate there are no holes, so a point cannot stand on a baseplate's studs:
  lift the whole line a plate - plates under the track (its end sleepers take their studs), tiles where the
  point goes (`check()` names any stud still in its way) - and the point is held by the track joined at its ends.
- **A car's running gear:** `chassis([[0, 0], [3, 9]], kit="classic", color="Red", model="car.ldr")` lays
  wheel holders, a spine of plates, mudguards as high over the holders as the official cars put them (a
  3788 three plates over a 4600's top), rims and tyres on the pins as the sets fit them, plates between and
  a deck: the body goes on from `top_level`. "classic" is 4600 + 4624 + 3641 (its tyres end between levels:
  build it in a submodel and place that at the y `stands` gives), "modern" is 6157 + 51719 + 50951 (its
  tyres reach a level's floor: holders a level over the road's top). A 3788 put by hand: its `level` is
  where its middle stands, its plate a level higher (place_on_grid's `mudguard` says so). A bus or a truck:
  `chassis([[0, 0], [5, 15]], kit="wide", ...)` - 6 studs wide, 8 or more long, as 7641's bus and 3221's
  truck: two 4488s back to back at each axle, 87697 tyres, a 50745 over each wheel four plates up, held by
  the deck on its studs; build it in a submodel too (`stands`), the body 6 wide from `top_level`.
- **A vehicle that drives out:** `drive_out("p921", toward="-z")` pushes it along the ground half a stud at
  a time: what it runs into (open the doors first), when it is out from under the building, and when each
  wheel has nothing under it - a forecourt shorter than the truck shows as its front wheels leaving the
  baseplate before it is out. `apply=True, studs=6` leaves it driven out for the picture. A vehicle parked
  in a block brought into the scene goes by its dotted id there - `drive_out("p5970.p5932", toward="-z")` -
  and drives out of its bay in the scene, the block staying where it is. Where it runs into something,
  `way_there` says how wide the way in line with it is against how wide it is (a railing's 4-stud gap and a
  4.8-stud truck) and where the nearest way wide enough lies. `path=[["-z", 19], ["+x", 30]]` drives it leg by
  leg, turned in place at each corner, front first all the way (`ends_facing`: the way it faces at the end).
- **Where the blocks meet the street:** `doorways()` once the blocks are in - every door and gate (each
  block's too) with its opening, which side is outside (a front door under a canopy or a porch too:
  `under_cover`), what stands in front of it within 6 studs and whether a figure steps out (3 studs clear for
  its first 2 studs), steps and drops in the ground; and every vehicle driven out the freer way, its length
  and 30 studs more (`drive_out(studs=)` looks further), with the width of the way where it stops. A vehicle
  that only another vehicle stands in front of is driven again with that one gone: `gets_out_after` (a queue at
  a stop), or `behind` and what stops it then (a trailer parked behind its truck, too wide for the gate the
  truck drives through). Read its `says` first.
- **A train on its track:** `ride(["loco", "coach1", "coach2"])` (front first) puts each vehicle on the rails
  (a 2878c01's axle rests 37 LDU over the 9V track's origin: rail tops 16 over it, heads 47.4 to 53.6 either
  side of the middle - `studs=0` only does that, `apply=True` keeps it) and runs the train round the loop,
  or to where the track ends, through each point the way it is set (`switches={"p44": "branching"}`). It
  names what the train runs into, two coaches whose ends touch on a curve, the closest it comes to the
  platform edge and under the canopy, and an axle pulled off the middle of the track past its flanges' room
  (a long rigid wheelbase on a curve: put the axles on bogies that turn). Two vehicles set into each other
  (`vehicles_stand_into_each_other`) and a train motor with no wheels on its axle tubes (`motors_without_wheels`)
  are said too. A bogie that turns is set on the rails as it would stand turned. A coaster car on coaster track
  too.
  A turntable's deck leaves a gap to the tracks round it: `gap=32` runs across ends in line that far apart
  (`line.gaps_crossed`), where without it the line ends there (`line.ends_that_do_not_meet`).
- **Looking inside:** `render_model(hide=["floor2", "roof"])` leaves those submodels out of the picture -
  the ground floor's rooms, without listing their parts.
- **Floors that come off:** build each storey and the roof as a submodel from the start (`new_submodel`,
  `model=` on every call, then `add_part("floor2.ldr", at=[0, 0, 0])`), and check with
  `lift_off(["roof.ldr", "floor2.ldr", "floor1.ldr"])`: each section, the top one first, must come off
  straight up in one piece (`comes_off_up`, `pieces_by_itself`, `held_below_by` - studs only, not pins).
- `plan(level)` maps a layer by each part's real shape (an arch's opening, a slope's low end show as open; studs
  under a part's top - a minifig seat's, an arch's lower ones, a bracket's, a road plate's in its cut-outs - show
  as `o` at their own level); `plan(level, part="p12")` maps one part level by level; `by="box"` the old way, by boxes. A storey's floor:
  `plan(29, up_to=54, cells=[[0, 0], [15, 15]], ids=True)` - `#` taken anywhere up to that level, `o` a free stud
  with nothing over it (where a figure, a chair, a plant can stand), `_` a tiled floor (stood on, nothing held
  there), `.` an opening - no furniture over it - and `who` the ids in each cell taken.

## Stickers

A shop's name over its door, a house number, a dial on a dashboard, a number plate, a road sign: printed on a
sticker and put on a face of a part. brickcad draws the picture, carries it in the model's own file (LDraw's
TEXMAP: other LDraw programs show it too), lists it to be printed, and lays every sticker on a sheet at true
size to print on sticker paper and cut out.

- **Where it can go:** `sticker_faces("p12")` - the flat faces of a placed part (front, back, left, right,
  top, slope front ...), each with `free` (its free area, [width, height] LDU as one reads it there;
  `studs`), `sticker` (the largest sticker it takes), which way it `looks` (a vector; `facing`: "-z", "+x" ...
  for a face square to the axes - `sticker(face="-x")` takes that too), the parts that stand on it
  (`covered_by`: hidden there), and `default`, the face `sticker()` takes when none is named. A tile's top and a brick's, panel's or slope's
  face are where real stickers go; `between_studs` marks a face studs stand on. A part of a placed submodel
  goes by its dotted id ("p4306.p4211"), and `facing` is the scene's way: on a submodel placed turned (a bus
  parked across the street) each face also says `in_its_submodel`, the way it looks in the bus itself, and
  `sticker(face="+x")` says which face that is there (`face_in_the_scene`).
- **Put one on:** `sticker("p12", text="...", background="White", ink="Dark_Red", face="front")` - as large
  as the face takes, a little in from its edges, unless `size=[w, h]` LDU; `at=[right, up]` LDU from the
  middle of the face, `turn=` quarter turns. Text: lines split by "\n", as large as fits, Chinese, Japanese
  and Korean too (`characters_no_font_has` names what no font on the machine has); `font` sans, serif or
  mono, `bold`, `align`, `vertical=True` (top to bottom), `border=` (a colour, or [colour, width]). Shapes:
  `draw=[{"rect": [x, y, w, h], "fill": "Red"}, {"circle": [cx, cy, r], ...}, {"text": ..., "box": [...]}]`
  in LDU from the sticker's top left; a picture file: `image=` (fit contain, cover or stretch).
  `background="clear"` (or Trans_Clear) prints on clear film: the part shows through. The reply has a
  picture of the part with its stickers, and says what is wrong: `covered_by`, `overhang` (past the face's
  free area), `over_stickers` (on another sticker). `dry_run=True` says it and puts nothing on.
- **On a round face** - a round brick's side, a tank, a curved slope (`sticker_faces` names them "round front",
  "round top" ..., with their `round`: radius and axis): the sticker brickcad draws is bent round it. Its
  `size` is as printed, flat, and `free` and `at` measure round the face (a sticker made to fit wraps at most
  150 degrees; the reply's `round` says how far it goes). On an upright one its width goes round - `turn=1`:
  its height, the lettering up the side; on one that lies (a curved slope, a tank on its side) its height goes
  round and its lettering runs along. LDraw's stickers (`part=`) are flat: flat faces only.
- **One of LDraw's:** `stickers("words of its title", size=[w, h])` finds stickers of official sets with
  their sizes (`picture=True`: a numbered sheet of them); `sticker("p12", part="<number>")` puts one on.
- **It goes with its part:** moved, turned, copied, mirrored, swung in a motion (here and in the studio),
  the sticker rides along; `remove_part` of the part takes its stickers off too (`stickers_too`). A sticker
  moved or copied by itself is on whatever part lies right behind it there (moved into the air: on nothing).
  To change one, remove it and put it on again. `list_parts` says what each sticker is `on`; `check()` lists
  stickers that are covered or lie on nothing (`stickers`): a covered one as `sticker` (its own id), `on` (the
  part it is on) and `covered_by`.
- **Printing them:** `sticker_sheet()` - A4 pages at true size, numbered, as many copies as the model has,
  a 50 mm bar to check the print's scale (PNG pages and a PDF). `bom()` lists them as `stickers_to_print`
  (BrickLink's list leaves them out: nobody sells them); `make_instructions()` shows each sticker in the
  step its part comes in (one its page's camera cannot see is drawn in a box in a corner:
  `stickers_shown_in_a_box`) and adds the sheet.
- In the studio the person puts stickers on by hand: pick a part, a face, the words and colours (a sticker
  picked: drawn again).

## Submodels

`new_submodel("wheel")`, build it with `model="wheel.ldr"` on every call (its own frame), then attach the
whole unit to the main model: `seats("wheel.ldr", onto=[...])`, `attach("wheel.ldr", ...)`. Reuse one
submodel for identical units (instructions then show it once). Part ids are unique across all models;
`model=` says which model a call works in. A part inside a placed submodel has a dotted id as seen from the
model shown ("p157.p600.p661": the placement, the placement inside it, the part): `check`, `mechanism`, `drive`
and `list_parts` name parts so, and `move_part`, `snap_part`, `duplicate`, `remove_part`, `recolour`,
`set_step` take these ids as they are - the reply's `in_submodel` says which model the part lives in and how
many times that model stands in the whole (a submodel placed twice changes in both places;
`flatten_submodel(id)` first, to change one alone - or `own_copy(id)`: that placement gets a submodel of its
own, `door_2.ldr`, and its parts keep their ids, so a script that names "p432.p49" goes on working).
Parts built in the main model that belong in a storey or a block placed there (a porch, a lamp):
`move_into(ids, into=<the placement's id>)` moves them into that submodel where they stand, ids kept ("p12" is
"p40.p12" from the main model now), stickers with them, steps after the submodel's own - no editing the file.
A drive with `apply=True` on a part inside a submodel is written in the submodel's own lines when that
submodel stands once in the file (`posed_inside` says which): one door of two opened in the scene is
`own_copy(the door's placement)`, then the same drive - and what it meets there is measured in the scene.
Removing the last placing of a submodel leaves its definition in the file (`remove_part` answers
`placed_nowhere_now`): its parts are in the file and in no model that is built. `bom()` counts them and
names them under `in_submodels_placed_nowhere` (with `total_placed`, the count without them);
`remove_submodel(name)` deletes such a definition (one still placed is refused, with where).

## Working on a model somebody gives you

`open_model(path)` reads the file; `describe_model()` and `list_parts()` give the overview - on a model of several
hundred parts ask for what you need: `list_parts(box=[[x0,y0,z0],[x1,y1,z1]])` the parts that reach into a
region (`reaches_out` on a row: only a part of it is in the box; `whole=True`: those that lie in it
altogether, their studs standing up out of it allowed - ask so before you remove "what is in the box"; a
figure only partly in it, an arm reaching out, has the rest of its parts named: `figures_cut_by_the_box`),
`list_parts(near=[x,y,z], within=60)` those round a point (nearest first), `part="3001"`, `color="Blue"`,
`inside="p140"` (one placed submodel), `joins=True` (what each is joined to). `they_take_up` is the box of
what was listed (`low`, `high`, `levels`, as a row's). A row says how its part lies: `turn` (degrees about the
upright, as `place_on_grid(turn=)`), `upside_down`, or `rot` at any other angle. Every row has `at`, where the part is in the model shown; `part=` also takes ids
(`part="p12,p40"`), for the rows of parts you already know.
`swap_part(id, part)` puts another part in the place of a placed one - a tyre of another size on the same
rim, a 5-long beam for a 7-long - keeping its id, position, turn and step (remove + add gives a new id at
the end of the build order); the reply's `verdict` says what it is joined to now, `no_longer_joined_to`
what it lost.
`bom(compare_to="base.mpd")` compares with the model yours was made from, by part and colour: `added` and
`taken_out` with their counts - the parts someone needs beside the base set to build yours (a part moved
from one place to another is neither; counting ids gives a larger number that means nothing to a builder).
A bent flexible axle or hose (`flex()`) is one part in both lists, however many segments it is drawn with.
A file from somewhere else usually comes with faults of its own (official sets as drawn have parts a
little into each other, and loose bits). They are told apart from yours: `check()` and `review()` keep every
fault in their lists and mark the ones the file had when it was opened `already_there`, new ones first;
`check()["new"]` and `review()["since_the_file"]` count what you added. Your own are the ones to fix. After
saving and opening your file again, say what it was made from - `open_model("out.mpd",
made_from="base.mpd")` - and the comparison stays the same. (A stage you saved yourself and open again is
"the file": what a script run twice drew twice is `already_there` then - `check()["drawn_twice"]` lists
the same part in the same place whichever way.)
Before changing a mechanism you did not build, see what it does: `mechanism()`, then `travel(part)` for each
motion that matters (steering, a tipping bed), and again after your changes: what you add must not stand in
its way. `room(keep=True)` does that for all of them at once and keeps it: each motion noted in the model
with the travel it has, every part you place from then on told when it stands in the way of one
(`in_the_room_of` in its verdict), and `room()` or `review()` to go through them all again at the end.
Every question about one state of the model after the first is answered from what is kept
(`inspect_part` on each of a thousand parts costs seconds, not minutes).

## Rebuilding a physical model from photos

Use the reference tools when the request is to reproduce a real build from a photo (the parts photo and the
build photo as separate views). State lives in `references/<name>/` in the project folder; all steps are
optional helpers around the one-step tools (`place_on_grid`, `seats`/`attach`, `check`, `bom`, `render_model`).

1. `reference_add(path, name, view="front", rectify=[[x,y],...])` - removes the background, crops to the model,
   optionally perspective-corrects a flat elevation from its four corners (normalised 0..1 of the clean image,
   TL, TR, BR, BL); returns the cleaned image/mask paths (`background_rgb`, `shadow_fraction`,
   `illuminant_gain` when the backdrop is bright and neutral). Enclosed openings (an arch window, a see-through
   gap) stay open in the mask; floor shadows connected to the border are dropped and the photo's warm/cool cast
   is corrected from the paper backdrop for `reference_colours` and the comparison. Look at the cleaned image
   before going on. Re-adding the same view keeps its calibration and grid when the prepared image is the same
   size (`calibration_kept`); a changed size says `calibration_dropped`.
2. `reference_calibrate(name, view, points=[[x1,y1],[x2,y2]], stud_distance=N, unit="stud")` or `px_per_stud=`
   - pixels per stud across the photo; add `points_vertical=`/`stud_distance_vertical=` (or `px_per_stud_y=`)
   for the vertical scale when the photo is not square (`anisotropy`; the grid and `reference_crop`'s
   `stud_box` then use both). `part="40066", span="width"|"depth"|"height"` takes the distance from the
   part's own LDU size - no stud counting. Then `reference_grid(name, view)` draws the stud/plate grid to read
   cells and levels. `reference_crop(name, view, box=[x0,y0,x1,y1], zoom=2)` for details;
   `reference_colours(name, view, k=8)` maps the palette to LDraw colour names, each with `candidates` (nearest
   three) and `ambiguous` when the best two are within 5 units - confirm with `colours(part=...)`.
3. `reference_inventory(name, add=[{part, color, count, evidence}], ...)` - the target BOM (validate part with
   `parts_search`/`part_info`, colour with `colours()`). Only listed parts belong in a faithful rebuild; the
   reply compares target vs placed counts (`missing`, `extras`).
4. `reproduce_start(name)` and the guided loop: `reproduce_status(name)` (stages, inventory diff, model health,
   last comparison, `last_refusal`, next steps, and a `model_snapshot.mpd` written beside the reference so a
   crash does not lose the build), `reproduce_next(name)` (recommended tool calls), then build with the one-step
   tools: place repeated frames first with `place_on_grid`; for a piece that bridges two or more placed parts
   call `seats(part, onto=[a, b], to_all=True)` (e.g. a 3455 arch spanning two 40066 frames) and `attach` a
   seat; a refused placement (`error`) is fixed, not ignored - its hints surface again in `last_refusal`.
   Walls are often two studs deep: each 40066 tower can be a front and a back frame; a `40066`'s corner posts
   (its outer cells) top out three plates below its inner studs, which is where staggered `3307`/`3455` arches
   seat; a `4728`/`4727`/`24866` flower has a single-cell base with a 2x2 overhang and can sit next to a frame
   only with a cell between; the 2x2 flowers cannot join the two rows of a wall - a hidden `3022` plate does,
   and `check()` reports one piece only when something joins them. A green leaf flower is `4727`, not `4728`.
5. `reference_verify(name, view, min_iou=0.55)` renders the model orthographically, crops both silhouettes to
   their content boxes and reports `silhouette_iou`, `colour_mae`, `aspect_diff` and a side-by-side/overlay
   image (with the scores on it) to inspect; `reproduce_verify(name)` adds the model check and assembly check;
   iterate until it passes.
6. `reproduce_finish(name)` closes when the inventory is fully placed (no extras), the model check is ok and
   the comparison passed; `accept_deviations="<reason>"` records user-accepted deviations. It writes
   `references/<name>/report.md`; `reproduce_report(name)` rewrites the report without closing or reopening; a
   later comparison that fails reopens a finished reproduction (`finished=false`).

## Parts and colours

Colour names are forgiving ("Light Bluish Gray", "light bluish grey", 71); `colours("grey")` lists them,
`colours(part="3040b")` only those the part was made in. `bom()` marks every row `made_in_this_colour` and
lists the ones that are not under `not_made_in_this_colour.lots` (empty when all exist). A part placed in a
colour it never came in goes in all the same, `never_made_in` first in the reply: `comes_in` its commonest
colours, `nearest` the one made nearest the colour asked (a figure's `whole_figure.nearest`: one its torso and
both arms all came in). `parts_search` returns `{n, parts: [...]}`.
`part_info(part)["goes_with"]` lists what official sets join that part to by a hinge, a clip, a ball, as glass
or door in its frame, as tyre on its rim, as wheel on its pin - "which door fits this frame", "which glass",
"which tyre", "which wheel goes on this holder" answered by what the sets do, commonest first. Its `underneath`
says when nothing beneath a part takes a stud: laid on a plate it joins nothing and lies loose.
`connectors_by_side` says which of its six sides carries what (studs on top, holes beneath, pins at the ends:
a lattice fence's studs are underneath), and `reaches_past_its_cells` how far it reaches past the cells
place_on_grid gives it (a chair's back, a plant's leaves) - before it is placed. A roller-coaster track piece
has `track`: its ends, a curve's centre and radius, how pieces join (a 2 x 2 tile or plate across the two ends'
studs) and where a car rides.
`part_info` says which way an asymmetric part faces as it lies in its own frame - `orientation.slope_faces`
(where the slanted face looks), `tall_side` (a seat's back, a panel's wall, a slope's high end),
`closed_sides` (the walls of a panel or windscreen), `glass_or_door_side` (a window or door frame) - turn the
part so these point where you want them. For a part that goes on an axle (a gear, a worm, a crank)
`turning_room` gives how far it reaches from the axle's line as it turns and how long it is along the axle:
keep bricks, plates and studs out of that cylinder (a 24-tooth gear reaches 32.4 LDU - more than a stud and
a half - and a worm 12.7, wider than the one-stud gap it seems to fit).
`part_info` of a gear, a worm or a rack has `gear`: each ring of teeth with its tooth count, pitch radius and
where along the axis it sits (the old differential housing 6573 has 16 teeth at one end and 24 at the other:
`rings[].at` says which is where).
`part_info` shows each connector's layout along its axis, e.g. an axle pin "pin -18..-2; collar -2..0;
axle 0..20", so you can tell which end goes where; seats list both ends of such parts separately. Pass the
booklet's step number as `step=` when you add parts: saved files keep the numbering, empty steps included.

**LEGO's themes.** `theme(name)` says what the official sets of a theme are made of: how many sets and of
what size, its palette, the kinds of parts, the parts most of its sets use and those that mark it (`lift`: how
many times more often than in LEGO's sets at large) - `kind=`, `colour=`, `part=`, `since=` narrow it. It takes
the names fans in China use too (城市组 City, 机械组 Technic, 超级赛车 Speed Champions, 建筑组 Architecture, 植物
Botanicals, 星球大战 Star Wars, 火车 trains, 街景 Modular Buildings). Eight themes have a skill of their own that
says how they build - lego-city, lego-modular-buildings, lego-technic, lego-speed-champions, lego-architecture,
lego-botanicals, lego-star-wars, lego-trains: read the one a brief names before the first part. Parts are
given by Rebrickable's numbers; `ldraw` names the part to place where LDraw numbers it otherwise (the bogie plate
4025 is 4092b), and a part no set of the theme has comes with `its_sets_use`, the like-named ones they do.
`describe_model(like=)` and `review(like=)` set a model against a theme's official models ("city", "technic",
"speed_champions", "star_wars", "train", "botanicals", besides "modular", "architecture", "landmark", "ideas",
"car").

## Rough placement

`attach(..., prefer=[x, y, z])` orders every seat by how near it brings the part to that point (use it to say
"centred here" on a long plate with many seats); `slide_to=[x, y, z]` names where the part's ORIGIN goes along
its axis, not where a face goes - `part_info`'s bbox says where the origin is in the part. A reply with
`barely_on` means the hole grips its shaft by less than half its length (a gear on the stub of an axle): slide
it further on or take a longer axle; `past_its_end` that slide_to is beyond the shaft's end (where the end is,
how much of the hole would be on it, how many studs longer an axle must be); slide_to looks over all the seats,
and `off_slide_to` says how far across from it the part had to go (a dish on a 2 x 2 plate sits on one stud,
14 LDU off its middle - a jumper 87580 gives it a stud in the middle). A part refused because what it fits is
filled already hears by what (one 2496 is both wheels on their axle, in the truck's two clips); one
place_on_grid laid into something hears which of its other turns go in clear at that cell
(`other_turns_here`), and one that joins nothing the cell that puts its hole on a free stud
(`a_hole_on_a_stud`: a plant 2417 on a round pot). A part put elsewhere along its
axis names what is in the way at the asked place and by how much - a stud of a plate under a worm's gap is
enough to send the worm out past its bearings: a tile there leaves the place free.
`attach(..., near=[x, y, z], within=12)` uses only the connectors within `within` of that point and, of the
seats on them, takes the one that puts the part's middle nearest it; when the nearest one is blocked and the
part goes to another (the far face of a plate), the reply carries a `warning` naming what blocks it - read
it, and `undo()` if that is not where you meant.
`add_part(part, at=[x,y,z], rot=...)` then `snap_part(id)` moves it to the nearest pose that joins the model
without collisions. `move_part(id, by=[0,200,0], until_contact=True)` lowers a part until it rests on what is
below, seated on the studs (`with_ids=[...]`: a group moved as one - a roof lowered onto its walls). `duplicate`, `mirror` (left/right counterparts are found) and `make_submodel` help with repeats;
`flatten_submodel(id, step=N)` dissolves a placed submodel back into its parent's own parts (same poses).

## Mechanisms

brickcad works out how a model moves from its joints and gear meshes: parts that cannot move against each
other form rigid bodies; pins and round holes let bodies turn, smooth shafts turn and slide, balls swivel;
gears, worms and racks tie speeds together. Closed loops (a crank with its piston, a steering linkage),
differentials and gear trains are all solved the same way.

- `linkage(points, bars, ground, slides, drive, by)` - a linkage tried on paper before any part is placed:
  bars, pins, pivots on the frame, sliders on rails (fixed, or carried by a bar), driven by turning a bar,
  pushing a slider or lengthening the stretch between two points (an actuator). It says how far each point
  goes, how far each bar swings, what stays level (`watch`), where it binds, and draws it. Size a scissor, a
  four-bar or a boom's actuator with it first - the points are hole positions, 20 LDU apart on a beam - then
  build what it shows.
- `linkage_plan(swing_deg=[60, 100])` - which crank, rod and rocker, on which holes, make a crank's going
  round into a swing of that many degrees (a wiper, a wing): plans on the grid of holes (`up_step=8` for
  pivots in bricks on plates), best grip first, each with the `sketch` that linkage() draws and moves.
- `mechanism()` - what can move as the model stands. `motions`: each independent motion of several bodies,
  with the part to drive it by and, per body, what it does ("turns" at a `ratio` such as "-5/3", "swings",
  "slides", "moves"). `held_by_faces`: things that hang on one pin or axle and would swing on it by their
  joints alone, but have parts in their way at once both ways (`in_the_way`, one list for each way round):
  they are taken not to turn there (`against`: what holds them) - a steering arm lying between two beams, a
  dial held in a wall while the shaft goes through it. Move what is in the way and they swing.
  `held_between_faces`: a lot of parts that would slide as one by its joints alone - axles in round holes
  are all that joins it to the rest - and stands against the rest at once, both ways. It is no motion (not
  in `motions`; `drive(part, slide=True)` of one of them says so, with what stops it), but no connector
  fixes it either: a chassis whose front half only hangs on the shafts that pass into the rear. A pin or a
  beam across (`stands_against` names the parts that meet) makes the two one piece.
  `racks_on_faces`: racks in mesh that no joint keeps on their line (a steering rack with a link on a ball
  at either end) but the faces behind and beside them do: each is taken to slide along its length against
  what holds it. A rack you build needs that channel - a face behind it, a wall on a side, its pinion in
  front - or rails through its holes, or two equal levers on its end holes (it then swings a little toward
  their pivots as it runs: leave it that room, and no channel is claimed for it); with none of these it can
  lift and yaw, and its motions say so.
  `slides_in_a_sleeve`: a square bar in a square sleeve (the rack 18942 in its housing 18940, a 15-long beam
  in a 57779 frame) is a slider along the sleeve, not a fixed joint: it stays put unless a motion needs it
  to slide (a pinion or a worm on its rack) or `drive(bar, slide=True)` asks; `nothing_stops_it_toward`
  names the way it would run out of its sleeve.
  `telescopic_shafts`: an axle in a sliding axle hole (77590, the ball of the 8 mm CV joint; its cup is
  52730) slides in it and turns with it - the drive shaft to something that itself moves (a blade's tilt
  actuator on the blade's arm) changes its length as that goes. `can_go_ldu`: how far the axle can still go
  in (to the hole's closed end) and out (10 LDU of it stay in); a motion that needs more ends there, so
  draw the axle with room both ways.
  `drawn_off_their_holes`: an axle or pin that runs through another part's hole beside the hole's line,
  further off than a joint allows (0.45 LDU): no joint is made there, so what should turn on that shaft is
  loose of it - a motion that needs the hinge is not found, or ends at once on these very parts. It is a
  file drawn by hand that has this (the right push arm of 42131-1's blade stands 2.5 and 3.4 LDU off its
  two pivots); `off_ldu` says by how much, and check() names the same pairs (`why`: "a shaft drawn off its
  hole", with a hint that says it is drawn off, not misplaced). Move one of the two onto the other by that
  much; `snap_part()` does it for a part that is free.
  `carried_along`: single parts joined to nothing that sit on one body with its faces round them (a part
  whose fit the part data does not describe, or one laid on and never joined) - each goes with that body
  when it moves, and check() still counts it as a piece of its own: join it if it is yours.
  `not_looked_at`: a step of the analysis failed on this model - the tool's fault, not the model's - and
  what that step finds (named in `steps`) is missing from the reply: do not read its absence as "none".
  `turns_freely`: single things that turn on one joint line - wheels and rotors, but
  also anything you meant to be fixed and held by one pin only. `swivels_on_a_ball`: what sits on a ball
  joint (a head, a tail, a limb) - it turns any way about the ball's centre, three degrees of freedom in
  one row; `drive(part, by, axis=[x, y, z])` poses it about any axis through the ball, `travel(part,
  axis=...)` says how far it goes each way (to the side a small ball's neck meets the socket after some 40
  degrees; about its own stem it goes on round), `turn_joint(part, ball_part, angle, toward=[x, y, z])`
  the same for a quick pose. `gear_meshes` (with "jammed"/"still" when
  they cannot turn), `nearly_meshing` (gears a few LDU off: 1.25 LDU of centre distance per tooth, summed -
  8 and 24 teeth mesh at 40), `can_slide_out` (shafts nothing stops - also a cross axle that carries a
  guide block or a bearing and has no bush either side: it is held where it is drawn while the rest is
  driven, and listed here; put a bush each side of it), `degrees_of_freedom`.
- `end_play` in mechanism() (and in review()'s look_at for geared shafts): a shaft that is stopped both ways,
  but only after some travel (`stopped_within_ldu`: 3.5 up to 20) - whatever it drives has that slack, and
  with 9 LDU and more a gear on it can leave its mesh. Move a bush, a knob or a gear up to the frame. The row
  names the parts that slide: the whole shaft with what is fixed on it, once.
- `travel(part)` - both ends of the motion in one call: `range` of the driver from where it stands, what
  `ends` it each way (two parts meeting, a joint's limit, or nothing: it goes round), every body's position
  at each end and the extremes of those that come back (a wing's `goes_between`), and with `picture=True`
  four poses from one end to the other. Use it to answer "how far does it open", "what is the lock", "does
  the deck reach 60 degrees" - instead of several drives. A turntable placed whole (3680c01, 3403c01,
  61485c01) turns on its own base as its halves placed one by one do (`note`: which piece turns on which). `watch=[["p12", "p20"]]` (parts or lists of parts)
  adds the free space between them at each end and where it is least and most: the width two claws open to,
  the headroom under a deck, whether jaws meet on what they should hold (put the thing between them and
  watch each jaw against it: a gap of 0 at the end that is stopped `by` jaw and thing is a grip).
- `room(keep=True)` - once a mechanism works and before anything is built round it (a cab over a slewing
  ring, a body over a chassis, a housing round a gearbox with a lever): every motion taken to its ends and
  noted in the model. From then on a part placed where a moving part comes on its way is told in the
  placing call's verdict (`in_the_room_of`: the motion, the moving part it would meet, the driver's value
  there); a part put ON a moving part goes with it (`goes_with`), and the standing parts it would meet on
  the way are told (`on_its_way_meets`); `room()` takes each noted motion through its noted travel in the
  model as it is now (`free`, or `in_its_room`: what stands in the way and from where), two motions of one
  part together (`two_at_once`: a wheel's steering with its spring at each end), and `review()` puts a
  motion that lost its travel under `must_fix`. A motion added later is noted by `room(keep=True)` again.
  A note whose part is a bare pin in its holes now - the lamp that turned on it was changed for another -
  is no lost travel: its row is `free` with `moves_nothing_now`, and `room(forget=[id])` drops the note
  (by the driver's id, or by the motion as `room()` prints it: "p2 turned against p1").
  For an opening at the TIPS of two arms name two connectors instead of two parts -
  `watch=[["p25:c8", "p26:c8"]]` follows the distance between those two points (the nearest surfaces of two
  jaws are back at their pivots, so the part-to-part gap says nothing about how far the tips open).
  `measure(a, b)` gives the same `gap` for the model as it stands; `drive(..., watch=...)` along one drive.
  One id or one connector by itself - `watch=["p88"]`, `watch=["p88:c3"]` - is followed as a place: where
  it is at the start and at the end, how far it went, and `studs_above_the_ground` at the start, at the end
  and at its most on the way - how high a bucket's tip comes at full lift, where a hook hangs under a jib.
  Where a part stands now (after a drive with `apply=True`): `list_parts(part=id)` gives its `at`, `low`
  and `high`; `connectors(id)` each connector's `at`.
  Any body of a mechanism can be the one you drive: to put the sails at 45 degrees, drive a sail by 45 with
  apply=True - the crank follows at its ratio.
- `render_model(highlight=[ids], others="fade")` is an x-ray: the highlighted parts are drawn whole through
  everything in front of them - the way to look at a gear train inside its walls.
- `gear_places(gear, meshing_with)` - where the next gear of a train can go: the free holes and shafts near a
  placed gear, worm or rack on which the new one would be in mesh with it, each with the gear's centre and
  pose, the teeth and ratio, whether it has room there, and the calls that put it there. `none` with the axle
  distance `needs` when no hole lies right (16 and 24 teeth want 50 LDU: not on a row of holes 20 apart);
  on a rack, `needs` gives the line the pinion's axle must run on (`pinion_on_the_rack`). Lay out a gear train
  with it instead of adding up pitch radii.
  On an axle that crosses the placed gear's (bevels, a crown) the place is worked out from the pitch circles,
  not looked for on a lattice: a 12-tooth bevel sits 17 LDU from the crossing for another 12, 27 for a 20.
  A gear with teeth on one face (a single bevel, a crown) carries `teeth_face` and its `how` an `align=` -
  pass it, or attach() takes the first seat, which is back to front as often as not. `note`: the placed
  gear itself is a little off for that line, and where it should be. When nothing fits, `needs` gives the
  point where the other axle has to cross and `nearly` the free lines that cross in the wrong place, with
  what would bring the two into mesh ("turn p4 round on its shaft and slide it 3 LDU along ...").
  A gear's own verdict, when you place it, says what it is `in_mesh_with` ("parallel 8:24", "worm, 24
  teeth") or how far off ("not in mesh: 3.0 LDU too close ...") - no need to wait for mechanism().
- Trains whose gears go round on an arm (a planet gear on a carrier, about a sun gear that stands still) are
  solved like any other: the planet's row says "moves", with how far it has spun (`turned`, counted through:
  1440 for four turns) and its `ratio` "while its centre is carried round". When the part that should stand
  still is not what the tool takes as the frame (it takes the body with most joint lines), name it:
  `mechanism(ground="p1")`, `drive(part, by, ground="p1")`.
- A stroke on a moving carrier: a body that slides in a guide which itself goes round (a carousel horse's
  pole, a piston in a rocking cylinder) is reported as "moves", and its row carries `slides_in` - the part it
  slides against and its `travel` in that guide. Read the stroke there.
- Gear teeth: you do not have to work out tooth positions by hand. A drawing lets two gears stand tooth on
  tooth; built gears cannot, so one of the two shafts ends up part of a tooth round (7.5 degrees for 24
  teeth), with every arm, claw or crank fixed on it. `gear_meshes` says for each spur pair how its teeth
  stand (`teeth_as_drawn`); `mesh_teeth()` turns the shafts until all pairs are seated - a shaft alone when
  only its bearings hold it, or with its crank, rod and slider following through the mechanism when it carries
  a linkage (each row says what turned and `carries` what that does to anything drawn as a mirror image) - and lists
  the pairs that cannot be (a linkage holds both sides, or a ring of gears does not close). Run it once the
  gears are in (spur pairs, bevels on crossing axles and gears on worms are all seated), then look at
  whatever was meant to be symmetric or in time: two equal gears with their
  axles drawn at the same angle come out half a tooth apart - mount one arm a hole or a quarter turn
  differently, pair the claws through an odd number of gears, or accept the offset and say so. Worms are
  covered too: a worm's thread stands half a lead further along on its far side, so two gears facing each
  other across one worm are half a tooth apart when built (a stud's stagger along the worm, about 2.5
  leads, brings them back in step). `keep=["p12"]` leaves the shafts you name as drawn (a crank you want
  level) and turns their partners; a gear fixed in a platform or an arm is seated by turning that body on
  its own joint. A worm row's `thread` says which hand it is. Racks are seated by turning
  their gear. `mirrored(["p25"], ["p26"])` says whether two parts (or two groups) are each other's mirror
  image and by how many degrees they are not - ask it after mesh_teeth() of anything meant to be symmetric.
- Which way is positive: every turn is counted counter-clockwise about an axis that points up when the shaft
  is upright, else toward +x, else toward +z (slides likewise go positive up, toward +x or +z) - the same in
  `drive`, `travel`, `turn_joint` and every `about` / `along` in a reply. So an upright hinge turns
  counter-clockwise, seen from above, for a positive angle - no need to try a small turn first to find out.
- `drive(part, by=360)` - turn the body `part` is on (as a hand would, the frame held) and follow
  everything: `reached` (did it get there), where the motion `stopped` and `by` which two parts (the end of a
  steering lock, an arm hitting the frame), then each body's total travel and ratio; `came_apart` joints,
  `collisions` passed through with stop_at_contact=False. `locked` with `would_move_without` names each
  joint or gear mesh that alone holds it. `slide=True` pushes along a sliding joint (LDU). `hold=[ids]`
  keeps bodies still (one wheel of a differential). `picture=True` draws four poses side by side.
  A fan or propeller among what turns: `blows` says which way its blades send the air for this sense of
  turning (flat-bladed propellers move none and are not listed) - turn the crank the other way, or add or
  take out a gear pair, to make it blow the other way.
  A differential (or any gear carried round between two others) is named by `mechanism()` under
  `differentials`: carrier, the two sides, the law between the three and the drives that show each case;
  a drive through one with nothing held shows both sides turning alike and says so
  (`through_a_differential`).
  `driver.positive_is` says which way round a positive `by` is for someone looking at the model
  ("clockwise seen from the -x side"), `positive_takes_it` where the part's middle goes first.
  What follows the driver: whatever the joints and gears force along - and nothing else. A part on a
  friction pin, a clip or a click hinge is carried with the body it sits on; a part that turns freely on an
  axle (a wheel, an unpinned arm, a rotor someone forgot to lock to its shaft) stays behind. So a propeller
  that does not turn when you drive its shaft is not fixed to it.
  `transmission` names links that pass their push on badly: one pushing a slider so far off its line, or so
  far beyond its guides, that friction jams it (`jam_factor` 1 and over: it locks; over 0.5: stiff), and one
  nearly in line with the lever it turns (a dead point). `clearance=True` adds the smallest gaps between
  moving parts and their surroundings along the way, and `no_play_between`: what slides or swings between
  two still parts with no room on either side - a deck as wide as its slot moves in the drawing and binds
  on the table; leave half a plate. `push=True` lets contacts move things: a cam or a
  tappet lifting a lever that falls back, a rod lifted through the hole it stands in (a cam's follower with
  a figure on top: up with the cam, down again by its weight), a flap pushed open, an arm in the way that
  swings aside - each is listed under `pushed` with the part that pushes it, from where on the way, and how
  far it swings or slides; without it such a contact is where the motion stops (`stopped.gives_way` says so
  where what was met is a shaft that slides between its stops). An axle with a bush either side of a round
  hole and room between them is such a shaft - the piston of a small engine, lifted by a two-hole beam on the
  crank and let fall again: `mechanism()` lists them under `slides_between_stops`, and
  `drive(crank, 360, push=True)` takes the crank right round with every piston under `pushed`.
  An engine of engine parts (`parts_search("engine")`): cylinder 2850b - two pin holes through its sides, so
  a row of them is pinned together and to the frame, 40 LDU from one to the next; piston 2851 -
  `attach("2851", to=["<cylinder>:c6"])` puts its peg in the cylinder's socket, where it slides; rod 2852 -
  its ball into the piston (`to=["<piston>:c0"]`), its hole on the crank pin; crankshaft 2853a - its pin
  into the rod's hole (`to=["<rod>:c1"]`), its axle hole on the engine's shaft, 10 LDU from the pin (a
  stroke of 20); crankshaft centre 2854 between two of them joins their pins, the throws opposite. The
  shaft lies 66 LDU under the cylinder's origin. Then `drive(shaft, 360)`: every piston `slides` 20 LDU and
  the turn is `reached` with contacts on. An engine of plain parts - thin liftarms for cranks, 3-hole beams
  for rods, an axle through a cross block for each piston and its guide - works as well, if three things
  hold: the crank's own axle does not run through the plane a rod swings in (the rod meets it a third of
  a turn on: cranks on stub axles from either side, the crank pin alone between them); each guide's cross
  axle has a bush either side (`can_slide_out` names it otherwise); and `drive(crank, 360)` is `reached`
  - a `stopped.by` names the two parts that meet. `animation=True` writes a GIF of the motion for the person
  the model is for. `apply=True` leaves the model at the pose reached: the way to steer the wheels,
  raise an arm, or set a crank - one undo step. To find a range, drive +360 and -360 and read `stopped.at`.
  `stands` says how firmly the model stands at the end of the motion and where on the way it comes nearest
  to tipping (the margin physics() gives for the model as built); `tips_over` where it would fall.
  `table`: a moving part that goes lower than what the model stands on (`goes_below_by_ldu`, the part, where
  on the way) - a crank whose handle sweeps under the wheels cannot be turned on a table; or, within a
  stud of it, how much it `clears_by_ldu`. review() takes every mechanism once round for this and lists a
  part that goes all the way round under the table under must_fix.
  `travel()` gives the same over both ends, and `physics(drive=part)` under `over_the_motion` - a crane with
  its boom right up, in one call.
  A rack is watched to the end of its teeth: a drive stops where the pinion would run off them, and
  `rack_ends` says when it comes within a tooth of that (the 1 x 7 rack 87761 has teeth over its middle
  50 LDU only). For a steering, `steering` in drive() / travel() says in plain words which way the wheels
  turn (seen from above) for which way the hand turns the wheel (seen from where it is held) - and whether
  the car then goes the way its wheel is turned or the wrong way round.
  An end stop is planned, not found by trying: `stop_places(part, stop="3004", by=..., want=...)` follows
  the motion as far as it goes now and lists the seats on what stands still where that part would end it,
  each with the driver's value it stops at (`stops_it_at`) and the seat (`at`, `rot` for add_part) - a deck
  that should stand at 90 degrees and no further, a bed that must not tip over. `both_ways=True`: one part
  that ends it both ways (a plate the two arms of a steering meet in turn). Where the stop you named reaches
  nothing, the reply names a longer part of its kind that does (`a_longer_part_would`: the part, how many
  places, the nearest) - a pin is often too short to stand in a door's way, an axle pin or an axle with stop
  is not.
  `gravity` says what the parts' own weight does to the motion: the torque at the driver at the start (N*mm),
  the most the hand must overcome and where, and what happens if you let go - an arm that "would run on and
  settle near -90" hangs down unless something holds it (a friction pin holds a few N*mm; a worm holds
  anything: `let_go` then says the worm holds it, and driving a part on the gear's side of a worm answers
  `locked`, `held_by_worm` - that is the self-locking, proven; `through_worm=True` shows the motion anyway).
  A linear actuator does the same with a screw: put it in as one part ("61927-f1", "92693c01-f1") or as its
  body, piston and input (the way to have it stand part of the way out: the piston anywhere along the bore),
  gear a crank to the input's axle, and `drive` the crank - the piston goes out 3.75 LDU a turn (the small
  one 3), stops at the ends of its stroke, and what it carries answers `locked`, `held_by_actuator` when
  pushed. `mechanism()` lists them under `actuators` with the turns to either end. Two actuators on one drive
  must be turned the same way round: mirror-image gearing turns them opposite ways and they fight
  (`cannot_turn` says so). **Which hole is the input**: `part_info("61927-f1")` and `connectors(id)` say it
  for a one-part actuator - one hole is "THE INPUT" (an axle in it turns the screw), the body's holes carry
  it and drive nothing, the piston's end goes to what it pushes. Of the body's two holes (and of the
  piston's) one is round - a pin or an axle in it is a pivot - and one is a cross hole, which grips its
  axle: that axle turning in round holes of the frame lets the actuator swing (a boom's actuator must),
  locked in cross-hole parts it holds the actuator stiff (a lift's actuator lying along its base). Build
  the drive to the input, hang the body on its own holes.
  **Before anything is built**: `actuator_plan("61927-f1", want_deg=50)` gives the layouts on the stud
  lattice in which the actuator swings a part from about level up by that much: where its hinge stands
  from the part's pivot (forward and below), how far along the part its piston's end sits, the angles with
  the piston in and out, the leverage - the search a designer otherwise writes a script for before
  choosing a tower's height. No model is needed.
  **Which holes it goes between**: `actuator_places(swings=<the boom's id>, actuator="61927-f1",
  want_deg=45)` - the actuator is the third side of a triangle (pivot to the hole its body turns in, pivot
  to the hole its piston's end holds, its own length between the two), and this lists the pairs of free
  holes and shafts it fits between, with how far the part swings over the stroke, where that range lies
  from how it is drawn, whether pushing out lifts it, and the leverage at either end; pairs that use the
  whole stroke with leverage to spare and swing at least `want_deg` come first, of them the ones that go in
  as the model stands. For the large actuator it also plans the usual way to carry it: its bracket 61904
  with the ears on an axle (the hinge line 50 LDU behind the input, a bevel on that axle driving the input
  as it swings) - an axle that turns in the frame, the crank's own, counts as a line of the frame. With
  the id of an actuator already hinged it keeps the hinge and lists the holes for the piston's end - and
  says what the present attachment gives. Put the swinging part on its pivot first.
  **Through its whole stroke, once it is in**: `actuator_stroke(<the actuator>)` runs it both ways from
  where it stands - how far the piston goes before something ends it, and what that is (`ends`: "the end of
  its own stroke", a part met (`meets` names the pair), or the linkage out of reach: the dead point of the
  triangle); `reach`: the part of the stroke the model can use (one that uses a fifth of it is on the wrong
  holes); `moves`: each body with its angle piston in and piston out; `turned_through`: the shafts from the
  knob, each with its turns for the stroke - how long a hand turns; and `holds`.
  **An actuator must hold what it pushes.** It is one side of a triangle: its own hinge and the load's
  hinge each on something rigid, the piston's end on the load. Put the hinge on a beam that is itself on one
  pin, or tie the load to the piston's beam by links on a pin each, and every check passes, the knob moves
  the piston - and the boom sags wherever the screw stands. `review()` names it under `look_at` ("an
  actuator does not hold what it pushes": the load, how it moves with every screw still, why, how to make
  it firm), and `actuator_stroke` under `holds`. Fix it before anything is hung on the boom.
  An actuator nobody drives is a rigid link in every other motion: as the stick is driven, the bucket's
  actuator keeps its length and its knob turns idly (`actuators_held_by_their_screws` in the reply). A knob
  that is to stand still while another function works goes into `hold=[...]`: its input then rolls on its
  gear and the bucket curls a little as the stick swings - what the real model does with that knob held.
  A one-part actuator driven with `apply=True` is in the model as its body, input and piston from then on
  (the one part cannot show a piston part of the way out; the reply's `taken_apart` gives the new ids -
  asked for by the old id, every tool says where it went).
  Poses know: `show_pose` of a pose kept before brings the one part back under its own id, and the other
  way round.
  What hangs is found for you: a part held by one free joint line and heavier on one side of it (a tailgate
  on plain pins, a gondola, a bucket on a hook) is put where its weight takes it at every step of a drive,
  stopping against what it meets - `hangs` says how far it swings on what carries it, where it ends, and
  what it rests against. On friction pins the same part stays as it is put. Several parts that hang as one
  do the same (a hook block: two links side by side on the boom's axle, a second axle through their lower
  ends - joined to nothing else once cut at the line they hang on).
  Strings. A winch's rope, a crane's hoist line, a drawbridge's chain is no part in the file:
  `add_string(name, wound_on=<drum id>, to=<load id>, over=[...])` notes it in the model (saved with it,
  drawn in every picture) and every drive follows it. (Ids of parts inside a placed submodel are written as
  `list_parts()` gives them, "p1.p919" - in an official file every part is one; `shift()` takes a ring's id
  the same way.) The drum is a reel (61510, 32012) or a bare axle, on
  a shaft that turns: one turn takes in the hub's circumference (`per_turn_of_the_drum_ldu`: 48 LDU on a
  61510, 38 on a bare axle). `over` lists what the string runs over on its way, in order (an axle or a bush
  at the boom's tip; "p12:c3" names one connector); `to` is what it carries. Two cases:
  - what it carries is a piece of its own, joined to nothing (a hook, a bucket, a platform): it hangs plumb
    under the last thing the string runs over, goes up and down with the drum and follows a boom that
    swings. `strings` in drive()'s reply gives `load_rises_ldu`, `drum_turned_deg` and `hangs_free_ldu`; the
    motion stops when the load is right up, and a load let down onto the table stands there (`slack`).
    The hook on its rope is held by it: check() and review() do not count it as a loose piece (`on_strings`),
    and its weight counts where it hangs when physics() asks whether the model stands.
  - what it carries is a part of the model that swings on one free hinge line (a bridge deck, a hatch, a
    barrier): its weight keeps the string taut - wound in, the string lifts it; let out, it goes down until
    it rests on something or hangs plumb. Tie it at the far end ("p9:c2", or a small part fixed there), not
    at the middle of a long deck. `hangs` gives its swing with `held_by_string`; the motion stops when the
    string has pulled it up against something (`stopped.why`).
  - what it carries slides on rails (a castle gate between its posts, a lift's car, a forklift's carriage):
    held to the rest by shafts in round holes only, all parallel, on two lines or more - two axles fixed in
    the sliding part (cross holes) that run in round holes of the frame, or two axles fixed in the frame
    with the part's round holes on them. Named as a string's load it is a body of its own (without a
    string two such parts count as one: what they could slide is taken for play): wound in, the string
    lifts it along its rails; let out, it goes down until it lies on something (`rests_on`), the string
    slack from there. `strings` gives `it_rises_ldu`; `came_apart` says when a rail leaves a hole.
    On level rails nothing brings it back but a second string: two strings from one shaft, wound opposite
    ways (`winds="+"` and `"-"`), each over the end of the rails it pulls toward, haul a trolley out and
    back (`it_moves_ldu`) - let them run level with what they pull, or they come to pull against each other.
  `falls=2` for a hook block the string runs down to and back up from: half the travel per turn. `gravity`
  counts what the string carries (`counts_what_hangs_on`): a crank straight on the drum is run back by the
  load unless a worm, a ratchet or friction holds it - put a worm in a winch that has to hold. As drawn a
  string is taken to be just taut. A string is no part and no collision check sees it: `runs_through` in
  mechanism() names the parts its straight way passes through as drawn, `runs_into` in a drive those it comes
  to pass through on the way (the ends of each stretch are not counted). Not modelled: stretch, a pulley's
  own radius. `mechanism()` lists the strings, each with what winds it (`wound_by`: the crank
  to drive, and whether a positive or a negative `by` winds it in); `remove_string(name)` takes one out.
  Two strings to the two corners of a deck both carry it when they are alike within 2.5 LDU (`within_ldu`). A winch is a drum on a shaft, a crank geared to it - through
  a worm if it has to hold - something for the string to run over where the load should hang, and the load.
- `turn_joint(id, about=other_id, angle=30)` turns one part and everything on its side about one joint when
  there is no loop (a door, a lid, an arm on one pivot); `until_contact=True` stops before the first
  collision. With a loop it refuses - use `drive`.
- What the solver takes for granted: an axle in a cross hole, a stud in a tube, a bar in a clip and a tyre on
  its rim do not slip (the bar turns); a clicked pin turns but does not slide; a smooth axle in a round hole
  turns and slides unless its neighbours stop it; a motor's axle hole turns in its housing (`drive(<the
  motor>)`, fixed in the frame as a motor is, turns the axle in its output); a CV joint bends and carries the
  spin over - the wheel spindle's driver 32494 in a hub 92909 too, and drawn up to 6.5 LDU out of the middle
  of its cup (it plunges as the suspension works); an axle in a sliding axle hole (77590) slides between
  the hole's ends and turns with it. Parts that are assemblies in themselves move inside: a universal joint (61903)
  bends on its two axes, a linear actuator (61927-f1, 92693c01-f1, 40918-f1) is a screw - its input's turns
  send the piston out, 100, 60 or 160 LDU to the end - and a shock absorber (76537) gives a stud. When a pose
  is applied, a part that is one assembly in the file is drawn as made (unbent, not extended): place an
  actuator as body, piston and input if the model is to be kept with it part of the way out. A free part
  that hangs is put where its weight takes it; one that is balanced on its axle stays as it is while what
  carries it moves. A piece joined to nothing is not moved by any joint, but `mechanism()` says under
  `lies_loose` how the faces round it hold it - what it rests on, how far it can go each way, and so whether
  it is held all round, a slider with a travel (a drawer on tiles between two walls, a sliding door), or
  simply loose; `review()` repeats it beside "the model is in N pieces", which is then yours to judge.
  A small loose piece (30 parts at most) stops no motion: `drive` and `travel` go through it and list it
  under `through_loose_parts` with what met it and from about where - so a stop you built that the motion
  ignores is a stop that is not joined to anything: join it and ask again. A stop against a larger loose
  assembly is kept and says so (`a_piece_joined_to_nothing`); so is one against a part that hangs on the end
  of a flexible axle alone (`a_piece_on_a_flexible_axle`: `flex()` between two holes holds what it ends in,
  though `check()` goes on listing that part as loose).
  Gears in mesh that the file draws tooth on tooth do not stop a drive: it goes through and names them
  (`teeth_drawn_into_each_other`) - `mesh_teeth()` turns them to where real ones sit. A shock absorber or a
  pneumatic cylinder placed as its two parts (the rod and the cylinder, each added by itself) is a strut
  with its stroke as soon as the rod is on the cylinder's line: `travel(rod, slide=True)` gives the stroke,
  and an arm it holds moves against it.
  Rubber belts are, the same way as strings: `add_belt(name, a, b)` notes a belt round two pulleys on
  parallel axles (a wedge belt wheel 4185, the large pulley 3736, a half bush for the small one) - their
  rims run at one speed, so `b` makes radius_a / radius_b turns for one of `a`, the same way round
  (crossed=True: the other way). Where the belt lies is read off each part's shape; the reply gives the
  ratio and the belt's length. A belt gives the ratio, not the force: it slips under load.
- **Tracks and chains**: `tread(around=[ids])` lays a loop of links round its wheels, link by link, as
  official models are drawn - the wide tread link 57518 (or 88323) on the sprockets 57519 (10 teeth), 57520
  (6) and 42529 (14), `link="3711"` (chain) or `"3873"` (narrow tread) on gears with an even number of teeth.
  One call for each loop: a tracked vehicle has a left tread and a right one, each round the sprockets of its
  side (two at least; rollers between them may be named too - `runs_over`). The wheels come first: on
  parallel axles, in one plane, and far enough from the frame that a link (96 LDU wide for 57518, its hinge
  line 48.5 LDU from the axle of a 57519, 30 from that of a 57520) clears every beam - the reply's `verdict`
  lists what the links run into. The loop gets the fewest links that go round; `slack_ldu` says what it is
  longer than its way. Aim for none: two equal sprockets fit with a whole number of links between their
  axles - 30 LDU each, so axles 3, 6, 9, 12, 15, 18 studs apart are tight and on the grid (18 studs and two
  57519: 34 links, as in 42006) - and for unequal ones `tight` names the distance. The loop is one placed
  submodel (`id`): `remove_part(id)` takes it off, and after moving a wheel it is taken off and laid anew.
  Then the wheels turn together (`mechanism()`: gear_meshes of kind "chain or tread", by their teeth),
  `drive()` of one sprocket turns the other, `physics()` stands the model on the lower run, the parts list
  counts the links, `plan_steps()` gives the loop its own step after its wheels. drive() turns the wheels and
  leaves the links as drawn; in the studio's Motion tab the person sees the loop run round with them.
  A gearbox: a driving ring (18947 on its ridged joiner 18948; the old 6539 on 6538b) turns with its shaft
  and slides half a stud either way along it; beside it, free on plain axles, stand gears with a clutch
  (16 teeth 18946, 20 teeth 35185 or 81346, 24 teeth 2471; the old 6542 has its clutch on one face only) -
  the ring's teeth go into the one it is pushed toward, and that gear then turns with the shaft. In the
  middle the ring holds neither: every gear on that shaft idles and nothing is passed on - and that is how
  a ring is drawn unless you draw it 10 LDU toward a gear. `mechanism()` lists the rings under
  `driving_rings` (what each can hold, where it stands, the changeover catch near it), and everything else
  it says is for the rings as they stand. `shift(ring, gear)` notes another position (`shift(ring)`: the
  middle) without moving the drawing; `gear_ratios(input, output)` gives the whole table at once - one row
  a combination of ring positions: "drives" with the ratio, "neutral", or "locked" (two ratios held at
  once: nothing turns). An output moved by a linear actuator - `gear_ratios(knob, the boom's beam)` - reads
  "drives" with `actuator`, the turns of its screw for one of the input and `piston_ldu_per_turn`; if it
  reads "neutral" in the gear meant for it, either the train does not reach the actuator or the beam is not
  held by it (two beams joined by links on single pins shear: `travel(beam)` of a beam that is held says
  "an actuator's screw holds it" - a range or a stop instead means it can move with the screw still). A
  gearbox is right when the table shows as many distinct speeds as it has gears,
  a neutral, and no locked row that its lever can reach - which is for the gate and the catches to
  prevent: one lever for two rings (a rocker, a rotary catch 35188) that pushes one ring into gear only
  as it pulls the other out.
  A car on its wheels: a differential between two wheels leaves each free to turn by itself, so driven from
  one wheel the other stands and the engine makes half its turns (or none). `drive(wheel, by=360,
  rolling=True)` ties the wheels that stand on the table to it - all run on it at one speed, as when the car
  is pushed along in a straight line, nothing steering or springing meanwhile (`rolling.wheels` names them):
  every wheel turns alike, each differential goes round as a whole, and the engine and its pistons do what
  they do in the rolling car. `gear_ratios(wheel, crank, rolling=True)` is the engine's turns for one turn of
  the wheels in every gear - how to show "the pistons move as it rolls", and a gearbox's speeds from the road
  (a model with no driving ring has the one row: the train as it stands).
  A drive that runs out of its `budget` says `time_ran_out` beside `reached`: that is the clock, not the
  mechanism - `stopped.followed_to` is how far the mechanism itself was followed where only the looking
  for contacts was cut short. Ask for less at a time, or pass a larger budget.
  A drive that ends with "its parts would have to stretch" names the joints (`stopped.would_stretch`): the
  loop that is out of reach goes through them - a link a hole too short, an actuator at the dead point of
  its triangle. Joints that are off already where it stops (`at_the_stop` near `off_by`) have crept off
  along the way: two parts of that loop are not in line as placed (an actuator a degree out of the plane it
  swings in) - set them straight rather than lengthen anything.
  Whether your lever does shift it is simulated: put a changeover catch (6641, 51149; the foot of the
  shift lever 6549) in the ring's groove - 6641's cross hole (c0, the one its axle goes through) stands
  40 LDU from the ring's axis, over the ring's middle; the part's origin, at the lever end, is then 60 from
  the axis - and `drive(the catch's lever or axle, by=30, push=True)`: the catch pushes the ring along its
  joiner and `shifted` names the gear the ring ends in (or says it stands "short of a gear": a longer throw,
  a catch nearer the groove). A catch that was turned and moved no ring is named in
  `catches_that_pushed_nothing`, with how far its hole is from where it belongs. With `apply=True` the ring is left drawn in that gear; then `drive(input)` shows
  the train in that gear, and the lever driven back takes the ring to the middle again. Without `push` the
  catch stops at the ring and the reply says so (`stopped.shifts`). The old 16-tooth clutch gear 6542 takes
  the ring on its recessed face only (its +z face): turned the other way the ring meets it, and
  `mechanism()` says "turn the gear round".
  A shift pattern, and whether the levers can lock the box, are checked the same way, a position at a time:
  `drive(lever, push=True, apply=True)` for each lever as the pattern has it (a lever on a ball: lean it
  into its lane first, `axis=` across the lane, then push it along the lane), then `drive(input, 360)` -
  the output's turns are that gear's ratio, `locked` means two gears are held at once and the pattern needs
  an interlock or a gate that keeps the second lever out - and `undo()` (or the levers driven back) before
  the next position. A catch pushes its ring about 8.5 LDU and the joiner's notch takes it home; turned on,
  the blade lifts out of the groove and the lever swings free until something else stops it: give every
  lever a gate (two tiles, a slot in a plate) that stops it just past the point where the ring is home.
  The joiners' axle holes are closed in the middle (`connectors` says "blind"): a shaft does not pass
  through a joiner - it ends in it, 20 LDU deep from either side.
  Linear actuators: one shaft geared to the inputs of two actuators (the pair that lifts a boom) drives
  both - `through_actuator` and its `also`; an actuator whose knob nothing turns goes along as a rigid
  link; and what a piston carries cannot be pushed (`held_by_actuator`).
  Not simulated: a slider held only by
  the faces around it (a boom of plain bricks in a box of plates, a trolley on rails) is joined to nothing -
  guide it with axles through round holes or a square bar in a square sleeve (`slides_in_a_sleeve`), or it
  shows as loose and its rack and pinion as locked. A carriage on two
  parallel axles in round holes slides when it carries a rack in mesh with a gear, or hangs on a string
  (`add_string`): the pinion's turn or the string moves it along its rails, and it stops where it meets
  something. (Two parts on two parallel shafts with neither a rack nor a string count as one piece in
  `mechanism()`: what they could slide along the shafts is taken for play.) Asked to slide by name -
  `drive(<the outrigger>, by=-40, slide=True)` - such a part goes along its shafts (`on_parallel_shafts`:
  which shafts, and its `travel` from where a shaft would come out of its hole at the one end, half a stud
  of it left in, to the other); it stops where it meets something first, or at the end of its travel
  (`stopped.why`). `travel(..., slide=True)` gives both ends.
- `physics()` reports whether the model stands (under `stability`: `stands`, `tip_margin_ldu`, the centre
  of mass and what touches the ground) and weak stud joints. A model on wheels has `stability.wheels`: how
  many there are, which are `on_the_floor`, and each one that is not with how far it hangs above it
  (`off_the_floor_ldu`) and the `sizes` when the tyres are not all one size - a car whose rear wheels are
  bigger stands on those and carries its front ones in the air unless the front axle sits lower. `settle()`
  names the parts it comes to rest on (`rests_on_parts`). An axle placed alone keeps its spin: parts locked onto it (axle holes) can only sit at quarter
  turns of that spin - turn the axle first if a part needs another angle.

## Output

`save_model(path)` (MPD; ids are kept; unknown lines preserved; a name alone goes into the folder you work in,
your project's - where the person looks for it; save as the build goes, after each stage: a model only in the
session is lost if the server stops), `bom(export="csv"|"bricklink")`,
`make_instructions()` (HTML + PDF, the cover as its first page, and a CMYK `instructions_print.pdf` with
the vector cover), `make_box()` (LEGO-style set box `format="box"` or gusseted paper bag `format="bag"`:
CMYK vector-text art PDF, vector dieline PDF/SVG, net PNG, 3-D preview, optional `tile="a4"`), and
`make_package()` (the whole deliverable folder and ZIP: model, render, manual cover, instructions, box/bag,
parts CSV, BrickLink list, sticker sheet, README). Set the design details on the model as design properties
with `set_design_properties(title=..., logo=..., intended_age="8+", set_number="10300", pieces=..., theme=...,
box_size=..., background=..., photo=..., photo_role=..., photo_filter=..., custom_text=[...],
custom_graphic=[...])` (kept in the file as `0 !BRICKCAD
TITLE|LOGO|AGE|SETNUM|PIECES|THEME|BOXSIZE|PHOTO|BACKGROUND|PHOTOROLE|PHOTOFILTER|CUSTOM_TEXT|CUSTOM_GRAPHIC`
lines; `""` clears one, an omitted one is unchanged; `custom_text`/`custom_graphic` are repeatable lists
with `where=cover|box|both`, optional `panel=front|side|top|back`, `x`, `y`, `align`, `size`, `font`
(`sans`, `serif`, `mono`, bundled `artistic` (Great Vibes script), `formal` (Old Standard serif), `playful`
(Lobster display), or a .ttf/.otf/.ttc path), `color`, `background` (scrim/plate/none/#RRGGBB), `opacity`; `[]` clears a list). Piece count is computed
from the BOM by default (stickers printed by brickcad excluded) and shown on the manual cover and the box;
`pieces=` overrides it, `pieces=""` hides it. `make_cover()` draws the cover alone (PNG + vector CMYK PDF) - A4 portrait at 300 DPI by default (`dpi=`, `page=`), the model
on a cream card in a palette chosen for the background, the bundled brickcad wordmark or a custom
PNG/JPEG/WebP/SVG logo (relative logo/photo paths resolve beside the model file or in the output folder), the
title falling back to the model name, and age/set-number badges only where set (`title=`, `logo=`,
`intended_age=`, `set_number=` override the properties). The background graphic is a procedural theme (`navy`
default, `sunset`, `ocean`, `meadow`, `dawn`, `mesh`, `brand-duotone`, `studs`, `brickwork`, `confetti`,
`halftone`, `stripes`, `colour-blocks`, `studio`, `sky`, `night`, `bokeh`, `workbench`, `sand`), a bundled CC0
photo (`photo:sky|meadow|sand|workbench|night|studio`), `auto` (a gradient tinted from the model's part
colours) or a photo: `photo_role="background"` fills the page behind the layout (filter `auto|soft|blur|dim|
duotone|none`, default `auto`, with an automatic readability veil behind the text), `photo_role="scene"` puts a
photo of the finished build in the model card instead of the render (filter `none|vignette|mild|duotone`).
`focus=` anchors the photo crop (`"auto"` or [x, y] in 0..1).
`open_studio()` is brickcad's interface for the person: the model on a
desk, photo-real, its building replayed part by part, its mechanisms set going - one motion after another,
each from where the last left the model (a boom raised stays up while its jib goes out; the model's own
lines are not touched by that). Open it whenever they ask to
see the model or for the interface - also before the first part: the page follows the session, so they watch
you build (give them the url). When they say "this part" or "these", `studio_selection()` gives the ids of
what they picked there. They can edit the model there by hand too (move, turn, recolour, delete, add parts on
seats, undo - in the session you work in): `changes(since=rev)` lists what they changed. `render_model(highlight=,
others="dim", frame=[ids])` draws pictures like a building instruction.

## Things to know

- Collision checks are exact (triangle meshes shrunk by 0.1 LDU): touching is fine, any overlap is reported
  with its depth. Designed overlaps (pins in holes, meshing gears, tyres on rims) are excused only where the
  joint is.
- Parts without connector data (rare; some tyres, glass, old minifig parts) join by contact only.
- A beam from hole to hole: `beam_between("p12:c3", "p40:c0")` measures the two holes, says whether a row of
  holes a stud apart can join them (3 along and 4 up is 5: a diagonal brace) and which beams reach, and lays
  the beam there with its holes on the two - no rotation matrix. Then pin it (`attach("2780", to=["p12:c3"])`).
- `let_hang()` lets everything that hangs come to rest where its weight takes it - after posing by hand; drive()
  and mesh_teeth() do it themselves.
- A model meant to be posed is delivered with its poses: `keep_pose("standing")` as built, then pose it and
  `keep_pose("sitting")`; `show_pose(name)` puts it back into any of them (and lists them without a name).
  They are saved in the file, and make_instructions() gives each a page.
- `recolour(ids, color)` gives placed parts another colour where they are: id, joints and building step
  stay (remove + add puts the part at the end of the build order), and the reply says whether each kind
  was ever made in that colour.
- `settle()` sets the whole model down as it is posed and lets go: while its centre of mass is not over what
  touches the floor it tips, edge by edge, until it rests - `tips`, what it `rests_on`, whether it then
  `stands`. physics() judges the model as it lies - except one drawn a hair off the table (a car with two
  tyres a fraction of a plate off the floor): that rocks less than a degree onto its feet and is judged as it
  rests (`stability.set_down` says so; no need to settle first). `settle(toward=[x, y, z])` leans it that way first
  (a dog with folded hind legs balances on its front paws; leaned toward its tail it sits on its haunches);
  `apply=True` turns the model to where it rests. Posed animals and figures: fold the limbs, settle, look.
  Not for a vehicle that only rocks a hair onto its wheels: turned so, the whole model stands a fraction of
  a degree off its grid, and every coordinate after that is off with it (`off_its_grid` warns).
  A file that was saved so - `open_model()` says `off_its_grid` - is put back with `square_up()` before
  anything is built onto it: one call, the whole model back on the grid it was drawn on.
- People: `minifig(cell=[i, k], level=1, face=90, torso="Blue", legs="Black", headgear="3833",
  headgear_color="Yellow")` stands a whole minifig on two studs in one call - hips, legs, torso, arms, hands,
  head, hair or hat, each a part of its own, put together as LDraw's own figures are (`sitting=True` bends
  the legs forward and sits it on the surface at `level`). `arms=[right, left]` raises the arms forward by
  so many degrees; left out, they hang - unless they would be in a wall (a cockpit two studs wide), when
  each is raised to the first pose that is clear and the reply says so. Its arms, head and legs then turn
  like any joint (`turn_joint(ids["arm_right"], about=ids["torso"], angle=120)`). A `headgear_warning`
  means the hat's part has no connector here and sits on nothing: take another number. Do not assemble
  figures with attach(): a head has more than one hole and the legs fit under a plate as well as on it.
  What a figure wears round its neck - a backpack `neck="2524"`, airtanks "3838", a cape "4524", a quiver
  "4498" (`neck_color=`) - goes between torso and head, the head and its hat standing up on it as in the
  sets; `attach("2524", "Red", onto=[ids["torso"]])` puts one on a figure standing already, the same way
  (`worn`: the head raised, by how much).
- Plan a gear train before you place it: `gear_train(ratio=12, same_axis=True, same_direction=True)` lists the
  pairs of gears that give the ratio and fit holes a stud apart - each stage's teeth, part numbers and where
  its second axle lies from its first in studs (diagonals such as [2, 1] for 16 + 20 teeth included) - and,
  with `same_axis`, chosen so that the last wheel comes back onto the first one's line (a clock's hands, a
  hub round its axle), ends on a wheel a hand can be fixed to (a turntable's top, the differential housing
  6573) and keeps every gear in between clear of the axle that runs through. A worm variant is offered where one fits. Then build the shafts and let `gear_places`
  find the holes.
- Look for a part by the job it must do: `parts_search(has=["gear", "free on axle"])` lists the gears that
  turn freely on an axle (a round hole on their own axis: idlers, hollow shafts, the differential housings),
  `parts_search("technic", has=["pin hole", "ball"])` Technic parts with both; `has` takes the connector
  words part_info uses, "gear" / "worm" / "rack", a tooth count ("24 teeth"), "free on axle" / "fixed on
  axle".
- Gears mesh by geometry, and `mechanism()` lists every mesh it finds. Pitch radius is 1.25 LDU per tooth:
  two gears on parallel axles mesh when their centres are the sum apart - 8+8 teeth 20 LDU (1 stud), 12+12
  30, 8+24 / 16+16 / 12+20 40 (2 studs), 16+24 / 20+20 50, 8+40 / 24+24 / 12+36 / 20+28 60 (3 studs).
  Across (axles at right angles, meeting): each double-bevel gear's centre sits the other's pitch radius + 5
  from the other's axle (12 and 12 teeth: 20 and 20; 12 and 20: the 12 at 30, the 20 at 20); a single bevel
  (6589, 32198) the other's pitch radius + 2 (two 12s: 17 and 17 - its flat back then stands a whole stud
  from the other axle; a 12 with a 20: the 12 at 27, the 20 at 17). These are how 799 such meshes stand in
  official models, and what counts as a mesh: within 3.5 LDU of it. A single bevel has its teeth on one
  face, and that face is turned TOWARDS the other gear's axle: it meshes only with its axle across the
  other gear's, never side by side like spur gears, and never back to front (mechanism() then says "turn it
  round on its shaft" under `nearly_meshing`; a mesh a little too deep or shallow carries `depth`). Two
  spur gears do not mesh at right angles at all. gear_places() offers the right places and says which way
  round. Worm (4716): its axle 10 + the gear's pitch radius from the
  gear's axle, in the gear's plane; one turn moves the gear one tooth, and a worm cannot be driven backwards
  in real life. Rack: the gear's axle its pitch radius above the rack's pitch line (2 LDU below the tooth
  tips); one turn moves the rack 7.854 LDU per tooth. A worm lying ALONG a rack, its axle parallel to the
  rack's length and 10 LDU above the pitch line, is a mesh too (`teeth: ["worm", "rack"]`): one turn moves
  the rack one tooth, 7.854 LDU, and the worm holds it wherever it stops - the slow, self-locking way to run
  a boom or a mast out (twenty turns for a 20-stud stroke: travel() follows it to the end).
  `nearly_meshing` names pairs a few LDU off.
- If no seat exists where you expect one, the target connector may be occupied (a pin already fills the hole)
  or the part would collide: `seats(..., limit=50)` and `connectors(id)` help find out.
  A hole closed at one end says so: `connectors(id)` marks it `blind` with the side it is open to (a wheel
  hub's axle hole, a tooth's socket, the cross hole of some connectors) - a shaft goes in to the bottom and
  stops, so a wheel with a blind hub sits on the END of its axle; seats that would push the shaft through
  the closed end are not offered, and one axle cannot run through two such wheels.
  `not_centred` in a seats() reply: the part has the footprint of the one part it was asked onto, yet no
  seat puts it centre on centre (a smooth 4 x 4 dome on a 4 x 4 round brick): their studs and stud holes do
  not line up that way - put a plate between them whose studs fit both, or take another part.
- Collisions in `check()` come in classes: `collisions` (real), `misaligned` (a joint is a little off; `why`
  says when a stop or collar is pushed into a hole instead), `tight` (< 0.5 LDU, or a shallow overlap of
  parts stacked on one connector): only the first two need fixing.
- A part drawn up to 2.3 LDU off what it sits on (official files have gears a step of the grid off their
  axles) is listed by `check()` as misaligned and not holding (`approximate_joints`: `off`, `holds`) - in a
  model of your own, `snap_part` it. The mechanism reads such a model as it was meant: the joint counts in
  `mechanism()`, `drive`, `travel` and `gear_ratios`, and a gear so drawn turns about its shaft's line
  (`read_as_on_their_shafts` names it).
- Older files: LDraw renumbered some parts with a turn (32531 -> 32531a, 32532 -> 32532a). If `check()` says
  a file places them as the new part unturned, `fix_moved_parts()` swaps in the new number at the same pose.
- Choosing among seats: `prefer=[x,y,z]` (where the part should be) orders seats with as many joints by
  distance, those on the point's side of the parts asked onto first (a point under a base: under it, even
  where more studs would hold it on top); `tied` in the answer says when several are equally good (attach
  picked one of them). When the pose nearest the point is taken by something in its way, attach's `warning` says
  by what and how deep, and where the part went instead (a windscreen turned round over the bonnet).
  Seats are ranked by joints, and may also join parts you did not name (`also_into` in attach's reply names
  them - an axle pin pushed on into the beam behind leaves no free end); when `onto` or `to` names every
  part the piece should join, `only=True` drops seats that join anything else. Rows give `ends` (world position of a shaft's
  pin end / axle end); `attach(..., slide_to=[x,y,z])` slides along the seat's axis until the part's origin is as near that point as it can get.
  Seat numbers belong to one listing: list again after each edit.
- Closing a loop (a subassembly hung on one pin that must also reach a second hole through a strut on a
  pivot): attach it by the first joint (seats(sub, to=[...], using=["p12:c0"])), then
  `swing_to("<sub instance>.<strut id>", <pivot id>, "<part>:c<k>")` turns the strut - and the subassembly on its pin, if needed - until a
  connector on the strut's side lines up with the target.
- A linkage the book closes with a new axle (a strut hanging on one pivot, an upright on another, the axle through
  both): parts placed in earlier steps may have to turn. `seats(axle, to=[hole1, hole2], to_all=True)` then says
  the holes are not on one line and names a `close_loop`; `close_loop("p55:c2", "p53.p39:c0")` turns one side or
  both (it finds the joints) - its two mirror-image solutions: pick the book's - then attach the axle. An axle
  that one part alone holds gets a `closure` note on attach/add_part when such a turn exists: check the book's
  picture - if the axle goes through another part there, that is the turn.
- `open_connectors(near=[x,y,z], within=40, kind="pin hole")` lists the free room near a point: holes with
  no pin, pin and axle ends sticking out, with ids to pass to seats(to=[...]).
- **A map of a part's holes before it is placed**: `connectors("32524", detail=True)` - a part number instead
  of an id - lists every hole, stud and shaft of that part in its own frame (`what`: pin hole, axle hole...,
  `at`, `axis`, `length`); `part_info("32524", picture=True)` draws it from two sides. No scratch model needed.
  A round hole through a plate that a pin goes in (a train base's bogie holes, a turntable's middle) is a pin
  hole; `connectors_by_side` in part_info counts each kind on each side it opens to.
- A gear, a bush or a wheel put on a shaft with `attach(..., onto=[axle], near=[x, y, z])` is slid as near the
  point as the shaft is free; where it is taken there the reply's `warning` says how far off the part ended
  and which stretches are free (`seat.slide`). `slide_to=` names where the part's own origin goes.
- Two gears that run into each other: the check's collision row carries `gears` - which of the two sits how
  far off the place where they mesh, and which way to slide it (a bevel 5 LDU too near the other's axle).
- Every tool returns a JSON string: `json.loads` it. Every reply is an object, lists inside it under a named
  key: `parts_search` -> `parts` (rows: `part` the number, `title` its name, `used`: in how many official
  models, `also`: other names it goes by), `colours` -> `colours`, `connectors` / `open_connectors` ->
  `connectors` (`connectors(id, detail=True)` gives objects with `at`, `axis` and `id` - "p12:c3", what
  `to=` takes - `connectors(id,
  near=[x, y, z])` the nearest to a point first: nothing to parse), `seats` -> `seats` (rows: `seat` the
  number attach(seat=) takes, `joints` how many connectors it joins, `kinds` which, `to` the parts it joins,
  `at` and `rot` the pose, `pairs` which connector goes into which), `list_parts` ->
  `parts` (`id`, `part`, `color`, `at`, `step`), `inspect_part(id)` -> `box` (its world box: `low`, `high`), `bom` ->
  `parts` (one row for each lot: `part`, `colour`, `count`, `title`; `total` is the number of parts, `lots`
  the number of rows; with stickers on the model `total` counts them and `parts_without_stickers` is the count
  `check()` gives).
- Editing: `remove_part(id)` takes a part out, `move_part(id, at=, rot=, by=)` moves one, `undo()` reverts the
  last change (and says what it undid) - no need to rebuild from the start file to fix one part. What a removal
  leaves held by nothing (a tree's leaves when its trunk goes, a door when its frame goes) comes back as
  `left_loose`; ids that are no part of the model are an error when none was (nothing removed), a `warning` first
  when some were - a part inside a placed submodel goes by its dotted id, or name `model=`.
- A bent flexible axle (32580 and the other "Technic Axle Flexible" lengths): `flex("flex_axle_7", "<pin>:c1",
  "<pin>:c1")` - tips into the two holes, the curve exactly the axle's length.
- `blocked` in a seats reply: a pose joining more parts than any seat offered collides with one or two parts
  (named, with depth). Often one of those was placed wrong earlier - check it against the book before taking a
  worse seat or forcing the part in with move_part.
- A link between two balls (towballs joined by a ball-socket link): the arms carrying the balls are usually
  turned so the balls sit exactly the link's socket spacing apart. If `seats(link, to=[ball1, ball2],
  to_all=True)` finds nothing, they are not that far apart: `swing_to(<arm id>, <pivot id>, "<ball part>:c<k>",
  distance=<socket spacing>)` turns one arm until they are; the seats call then puts the link on both balls.
  When both arms turn, any angle of one arm closes with some angle of the other: set one arm's angle from the
  book first (read it where the arm is drawn large, relative to its beam), then close with the other. check()
  is clean at every closure, and a whole-model compare_step does not tell them apart.
- Long booklets: build each subassembly the book builds on its own (its steps, its own model) in a focused
  pass, reading every hole and side, then attach it (in tests a subassembly built late inside a long
  whole-model run came out far worse than the same one built on its own).
- Building from a LEGO booklet: `booklet_steps(pdf)` reads each step's page and parts-box count;
  `check_steps(pdf)` lists the steps where the model has more or fewer parts than the book (pass the
  booklet's step number as step= everywhere); `bom(compare_to=parts.csv)` lists every line where
  the model's count differs from the set's; check_steps' `look_alikes` names a step whose parts-box icon clearly shows a part the model's step lacks
  while the model has a same-colour look-alike (2780 vs 32054, bush vs half bush - the BOM passes those), and
  `parts_box(pdf, step)` lists each icon of a step with its three best candidates (ranked with the set's
  quantities: an icon the book prints seven times is the part the set has seven of). check_steps also returns
  `kinds_differ`: steps whose parts box clearly shows a part your step lacks while your step has a part the
  box does not show - you took another part for it (a 32039 for a 6536), or gave a part the wrong step. Neither checks positions: `compare_step(pdf, step)` renders the model at that step from the
  camera that best matches the book's picture; look at its `difference` image: solid RED = drawn by your model
  only, solid BLUE = drawn by the book only, a red patch with a blue one of the same shape nearby = that part
  is in another hole or the other way round (thin fringes are only the views being a few pixels apart). Its
  `fit` number is coarse (a right and a wrong subassembly can score alike); callouts and parts drawn apart
  score low whatever the model (try picture=k). A step drawn pulled apart along red arrows (a subassembly
  being brought in): `compare_step(pdf, step, explode={"p63": [-100, 0, 0]})` shifts those parts for the
  comparison only (pieces the arrows bring in are left out of the book's outline automatically). If the result
  carries a `note` that the picture shows only part of the model, the fit means nothing: compare by eye.
  A book often builds a subassembly on its own for some steps and brings it in later; its pictures then show
  that piece alone. compare_step tries this by itself (the piece the step builds on; the parts of the last
  steps) and says so in `shows_only` - the fit and the difference image are then about those parts only.
  Either way of building is fine: the new piece apart, or its parts straight where they end up. A piece built
  apart moves as one: `move_part(id, piece=True, by=[...], turn=[x, y, z, degrees])` takes everything joined
  to `id` along rigidly (turn it over as the book does, bring it to where the book joins it, then check()).
  One part turned in place - `move_part(id, turn=[0, 1, 0, 90])`, a horse turned round - turns about the middle
  of the studs under it and stays on the grid (`turned_about`, `then_onto_the_grid_by`).
  A piece drawn on its own may be drawn in any pose: compare_step then also tries views from all round and
  turns the render in the picture's plane (`roll` in the reply), so the pose you built it in does not matter.
  A step running over several pages (booklet_steps' `last_page`) shows the finished step on
  its last page: `compare_step(pdf, step, page=<last_page>)`.
- Several clean seats and no way to tell which the book means (which way round a subassembly sits, which of the
  holes of a panel): `seats_by_book(part, pdf, step, ...the seats arguments..., page=N)` puts the part in each
  seat in turn, scores each against the book's picture from one camera, and lists them best first (nothing is
  placed; `attach(..., seat=k)` with the same arguments takes one). A clear lead is a result (0.86 against 0.56
  on a test). When the book draws the part apart with an arrow, fit cannot place it: the reply then leads with a
  `warning` and `by_arrow` - the seats ordered by how near their holes lie to the arrows' heads (right for three
  of three single pins tested; weak for a whole subassembly drawn apart).
- Hoses and flexible axles: `flex(kind, "p3:c0", "p9:c2")` lays one between two connectors as a generated
  submodel - ribbed and flexible hoses, flexible axles (flex_axle_N), rigid 3 mm hoses (rigid_hose_N, the 75cNN of
  a parts list). Do not stand in a straight part for a bent one.
- Tyres have no connectors: `seats(tyre, onto=[rim])` seats them around rims by geometry.
- Cameras: lon 0 looks from the model's -Z side, lon 90 from +X; LEGO booklets look from above (about lat
  30-40); the longitude depends on how your model's first part was laid down - find it once (compare_step's
  `lat`/`lon`, or a few renders) and keep it. `render_model(lat=-30)` looks from below (booklet pictures of the underside); `name=` names the file.
- A big subassembly against a big model can take a while: seats stops at a time budget (15 s) and says so;
  narrow it with `onto`, `to`, `near` or `using`.
- On a scene of thousands of parts a reply printed whole can run past what a terminal keeps (a bus depot's
  designer met `review()`, `bom()` and `place_many()` replies of over 30 KB): print the keys you read (`error`,
  `verdict`, `must_fix`; what went wrong - `not_placed`, `never_made_in`, `moved_from` - is a reply's first key),
  and write a whole reply to a file in your work folder when you want it all. `bom()` gives 200 lots a page
  (`bom(offset=200)` the next), `list_parts(limit=, offset=)` as many rows as asked.
