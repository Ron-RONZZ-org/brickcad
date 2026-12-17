[← README](../../README.md)

# Measured on official models

The models measured on are the LDraw Official Model Repository (all of it: 1,802 model files, Technic, Ideas,
Architecture, trains, Creator, Star Wars …), community models (Datsville, 1,742 files), BrickGPT's
StableText2Brick structures (47k, all labelled stable) and LDraw files from open-source tools. None of them are
in this repository: `scripts/fetch_omr.py` fetches the official ones into `corpus/omr`. In a dogfood run a fresh
agent rebuilds a set from step pictures. `python -I scripts/gates.py quick|full` runs every gate and diffs a JSON
scoreboard (`corpus/scoreboard/`).

The numbers are from 2026-11-11 unless a row says otherwise:

| gate | result |
|---|---|
| load / lossless round trip | 1,802 OMR files: all load, open → save → reopen identical; remove-one/add-one edits on 601 files identical |
| connector coverage | 98.9% of 647k official part instances have connectors |
| collisions on 20 official models | 125 pairs (148 before contacts under 0.5 LDU were classed as tight); an audit found some real file errors and some missing connector data among them |
| mutations (perturbed official parts) | 99.1% flagged; 91.4% by collision alone; slide-into-neighbour 23/23, spin-into-wall 11/11 |
| replay (rebuild official models through the Session API, asking with the official neighbours as `onto`) | the official pose is among the seats for 97.5% of parts and in the top 20 for 88%, first for 43%, among the seats tied for best for 72%; median 0.3 s per query. Held-out models never tuned on (12 sets, 430 items): 97.2% / 89.3%, first 57%, tied-best 81%; median 0.14 s, slowest 41 s; single parts 98.8% but whole submodels only 6 of 13. Asking with only the main neighbour (as an agent would): 98.3% / 87.5%, first 44% |
| physics | StableLego stairs: 19 hold, 20 break (clutch calibrated); 4 of 1,500 stable StableText2Brick structures predicted to break; a two-stage 8:24 gear train gives 1/9 |
| community models | Datsville 1,742 files and 100 open-source tool samples: 0 crashes, 0 round-trip problems |
| agent dogfoods on real LEGO booklets (parts at the official place / counting mould and print variants such as 48989 = 65489) | 42102 steps 1–22: 31/40 / 40/40; 42044 steps 1–10: 26/43 / 26. Whole 42044 (~215 calls): 83 of 112 parts placed, 24 at the official place in one alignment, 48 aligning each official step on its own (best of two alignment methods) — one 18-part subassembly was built wrong inside (4 right) late in a long run; built on its own in a focused pass (two runs, no booklet tools) it came out 15/18 both times. 31040 (System, whole model): 47/65. 42044 steps 1-18 with a decomposed workflow (a planner splits the book; frame, subassembly and its attachment built in separate focused runs, 245 calls): 47 of the first 62 official parts in one alignment vs the single whole-model run's 24, the subassembly attached where the book has it (closed with `swing_to`), 50 step by step - but a rerun of the attach step alone took the hole next to the right one (31): 1 of 2 attach runs right. Whole model, same workflow continued through step 43 (repair of tool-flagged steps, a planner, 8 more segments; 616 calls): 72 of 110 official parts in one alignment vs the single run's 24. The gain is the workflow (focused segments) plus `swing_to`, not the CAD alone; one run of each, indicative only. Second set chosen blind by filter, 9390 Mini Tow Truck (137 parts, two books), same workflow with mid-run repairs (1120 calls): 99 of 137 in one alignment (116 at 12 LDU tolerance); there was no single run there, so this measures the workflow with brickcad, not the CAD alone |
| tools vs model (stage D: 3 segments x Sonnet / Opus / Fable x 3 runs, same frozen tools, start files from the official models; medians, parts at the official place) | 42044 step 10 (9 parts): 7 / 6 / 7 (9 / 8 / 9 counting a stack the official file holds in a later, freely swung pose; post hoc); 42044 tail attach (18): 18 / 18 / 18; 9390 steps 12-16 (13 new parts + 5 earlier ones to swing to close a linkage): 8 / 17 / 18 (new parts alone 8 / 12 / 13), Sonnet with the previous tools 2. A no-CAD reading test of all 43 parts boxes: identical answers. On ordinary steps the models tie with these tools; the linkage separates them (Opus and Fable swung the earlier parts in 6 of 6 runs, Fable always before any advice; Sonnet in none of 6, and earlier only after advice). Caveats: 3 runs per cell, and the agents could consult a stronger advisor model and did so unevenly. |
| unseen set, agents (stages F and G: 42026, never used for any gate or tuning; Sonnet, current tools vs the stage D tools, 3 runs each, no advisor) | steps 3-5 (8 parts): 8 / 8 / 7 vs 8 / 8 / 8; steps 6-8 (11): 5 / 11 / 10 vs 11 / 11 / 6; steps 9-10 (12), by a key corrected for the OMR file's step-10 subassembly (turned 180 degrees from the book, colliding with its own supports): 5 / 9 / 12 vs 5 / 5 / 9. No tools difference by the pre-registered rule; every final model with the current tools was free of collisions (the older tools left collisions in 2 of 9 runs) |
| a second unseen set, agents (stage H: 42031, steps 17-19, 9 parts; same arms) | 9 / 9 / 9 vs 7 / 3 / 6 (one segment passed the filter, so no tools difference is claimed by the rule); the stage D runs' misses were part identity (a yellow half bush or a 6536 taken for the book's trans-orange round plate and angle connector - the current parts box lists the right candidate); the stage exposed two real connections the kernel lacked, both in the official model and both fixed: a round plate resting on a half pin's collar, and a stud pushed into a pin hole up to its plate |
| gear meshes found from geometry (355 official models with gears; rules calibrated on every close pair of toothed parts in them) | 2,202 meshes: 1,084 on parallel axles, 792 across, 129 worm, 197 rack; the mesh-collision test alone saw only gears whose teeth overlap in the file |
| can the gears of official models turn? (mechanism analysis of the same 355; a gear that cannot is the kinematic model's error, or a part LDraw gives as one rigid piece) | 97.4% of 2,321 meshes can, in the 310 of them with a mesh (3 December; 97.1% of 1,968 when first surveyed, first pass 88.6%; what was wrong: tyres tied to the bearing inside the wheel, several assemblies in one file, linear actuators and CV joints rigid, shafts kinked a degree in hand-posed files; since then racks kept on their line by the faces round them, square bars in sleeves, worms on racks, hubs joined to nothing); every mesh turns in 283 of the 310; median 1.9 s a model, 9 s at the 90th percentile, 67 s the longest |
| driving a mechanism (42057 as agents built it, 198 parts) | one turn of the knob: crankshaft -600 degrees (5:3), rotor mast -600, tail rotor +1000 (25:9), two pistons 20 LDU of stroke each half a turn apart, no collision on the way; 0.3 s to analyse, 3 s to drive with 24 collision samples |
| a steering linkage found by an agent's design (stage L baseline car, 119 parts) | knob, tie rod and both knuckles 1:1; stops at 31 degrees either way, the tie rod on the crossbeam - the agent had found "about 30" by hand-posing in a dozen calls |
| designing from a user's request (stage L: five headless Fable runs at xhigh, a verbatim request each, no human; scored by driving the result) | a lighthouse (167 and 178 parts, 16 min, $6), a car with a roof knob that steers both front wheels (119 and 113 parts, 40 min, $13-14; lock 31 and 35 degrees), a hand-cranked bird whose wings flap once a turn through a crank, a sliding push rod and a yoke (74 parts, 38 min, $13): each one piece, no collisions, stands, within its limits, and does what was asked when driven. With mechanism() and drive() the agent checked its linkage in two calls where the run before hand-posed it at ten angles; with per-part colours neither later model used a colour its part never came in (the two before did, once each). Later rounds on Opus 5.5 at max effort (one trial each, all passing their driven checks): a drawbridge, a windmill, a worm gripper, a house, a carousel with four bobbing horses (146 parts, 55 min, $11), a clock with hands at 12 to 1 on one axis (91 parts, 74 min, $14), a dump truck with a cranked, self-holding bed (142 parts, 38 min, $8); by round 19 also display models with nothing to drive (a nuclear power station on a 32 x 16 base, 163 parts, 19 min, $5; an 8-wide 1965 Mustang, 113 parts, 38 min, $9) and a conversion of a file the user gives (the official 42022 hot rod into a pickup with a tailgate: 425 parts, no fault added to the file's own, steering and engine working as in the set, 54 min, $12) |
| a whole set with no human in the loop (stages J + K: 42057 Ultralight Helicopter, 198 pieces, a set nothing here had touched; 18 fresh Fable sessions at effort xhigh, each starting from the previous one's saved file, plus 2 repair runs the tools' own checks called for) | 198 built, every step's count as in the book; under one rigid alignment 165 sit at the official place within 4 LDU and 6 more where the OMR file names the same part otherwise (171 of 198); 21 are right among themselves but posed otherwise on joints that turn freely (the nose swung 15 degrees on its fork, the rotor spun 44); 2 rigid hoses could only be placed straight; 4 are wrong. The final model is one piece, nothing misaligned, two 0.9 LDU overlaps where the straight hoses cross their holes. About 4.5 hours of agent time; the second half cost $58. One run: an existence result, not a rate |
| the first half of that chain on its own (stage J: 42057, a set nothing here had touched; booklet steps 1-51, 105 pieces, ten fresh Fable runs each starting from the previous one's saved file) | 105 built; under one rigid alignment 90 sit at the official place within 4 LDU, 5 more where the OMR file names the same part otherwise (95 of 105), 8 are right among themselves but posed otherwise on free joints, 2 are wrong; the final model is one piece with no collision; no repair was triggered; 260 tool calls, 1.5M tokens, 113 minutes of agent time. Later segments corrected earlier ones three times (an axle pushed home, the crank turned half a turn, the engine - built apart as in the book - turned over and mounted). One run: an existence result, not a rate |
| three models on two harder unseen segments (stage I: 42031 steps 25-28, a subassembly the book builds apart, and 34-35, a 14-piece boom; current tools, 2 runs each, no advisor) | steps 25-28 (10 parts, 9 reachable by the key): Sonnet 5 / 4, Opus 8 / 8, Fable 8 / 8; steps 34-35 (16): 13 / 13, 13 / 14, 15 / 15; the stronger models used about half Sonnet's calls. By the pre-registered rule Fable is above Sonnet; the other pairs are not separated. The key (the OMR file's order) turned out a part off the book in both segments, and the parts box misnamed one connector that four of the six stronger-model runs then took - fixed afterwards with a rule that holds each icon's count over the book against the set's quantities |
| parts taken for other parts (`check_steps` -> `kinds_differ`: each step's parts box against the step's parts) | flags every part-identity error agents made in stages H and I (a 32039 for a 6536 twice, a yellow half bush for a trans-orange round plate, a 6536 for an angle connector) and none of the correct runs checked; on the official 42031 file cut by the book's counts it marks exactly the steps where the file's order is a part off the book (1-5, 27-31, 34-35) |
| which tools a run really loaded | an audit over all 118 agent transcripts (stages A-H) found 2 runs that started Python isolated (-I) and so loaded the dev tree instead of their frozen copy: one stage H run (void, rerun) and one stage D run in a segment where every cell was at the ceiling; later prompts forbid the flag and every stage's audit checks it |
| book pictures that draw parts apart (arrows) | the model's outline is compared without the pieces the arrows bring in (official 42026 steps 7-9: fit 0.56-0.59 -> 0.84-0.91); `seats_by_book` ranks a part's seats against the picture (the book's pose of a subassembly 0.86 against at most 0.56 for seven others) and, for a part drawn apart, by the arrows' heads (the official hole first for 3 of 3 pins where the fit chose wrong) |
| linkage closure (`close_loop`: turn one or two parts so two holes share a line for the next axle) | 6 official Technic sets, an axle through two turnable parts removed and both sides turned off 15-25 degrees: the official pose recovered in 30 of 31 cases, first in 29; while building official models part by part its hint fired falsely at 3 of 72 one-part-held axles. With it, Sonnet closed 9390's step-12 linkage in 3 of 3 runs (0 of 3 before; in sample) |
| parts-box icons named against the set's parts list (look-alikes the BOM passes) | 42044 steps 1-20: right part first 87%, in the top 3 98%; 42116: 81% / 88%, 42026: 87% / 98%, 42031: 94% / 97%, 9390: 87% / 98% (within two steps of the file's order; the count of each icon over the whole book is held against the set's quantities - a rule found on 42031, where one bitmap printed seven times could only be the part the set has seven of); large blob-like parts (fairings, tyres) cannot be told apart at icon size; the swap check flagged all 3 32054-for-2780 swaps and 5 of 6 bush-for-half-bush swaps agents made in 42044/9390 (thresholds set on those books), with 1 false alarm in unseen 42116's 65 steps |
| physical check against agent-shaped errors (official Technic models, each part moved as agents err) | flagged: slid 88-91%, one hole off 99%, end for end 83%, turned in a cross hole 100% (39% before the axle-spin check), lifted off 100%; mirrored 27% and look-alike swaps 54% are mostly physically valid states only the book shows wrong |
| agent dogfoods on our own step pictures | 8203: 25/33 parts at the official place; 7808: 33/34 |

Gates: load; connector coverage; joints; collisions on official sets (real / misaligned / tight, and a
fixed list of 20 models); mutations (perturbed parts must be flagged); replay (rebuild official models
part by part through the Session API: is the official pose among the seats); lossless round trip; timing on a
5,000-part model; robustness on community models.

## The theme skills

Each skill in `skills/lego-*` was written by one run (Claude Opus 5.5) from the theme's inventories in Rebrickable's
tables, official models of the LDraw Official Model Repository opened and measured in brickcad, and published interviews
with LEGO's designers. Every technique was rebuilt and checked in brickcad, then every number was reviewed against its
source. `scripts/skill_check.py` checks that each part exists, was made in the colour named, and that each tool call is valid;
a separate check found no model in a skill that copies an official one.

| theme | official sets counted | models made for the skill's own trial |
|---|---|---|
| City | 825, 2005 to 2026 | a fire station, 779 parts |
| Modular Buildings | 22, 2007 to 2026 | a corner bookshop, 2,437 parts |
| Technic | 578, 1977 to 2026 | an off-roader, 262 parts |
| Speed Champions | 102, 2015 to 2026 | a sports car, 192 parts |
| Architecture | 66, 2008 to 2026 | Sather Tower, 332 parts |
| Botanicals | 52, 2021 to 2026 | a bouquet in a vase, 352 parts |
| Star Wars | 903, 1999 to 2026 | a fighter on a stand, 151 parts |
| Trains | 186, 1966 to 2026 | a freight train on an oval, 387 parts |

2,710 different sets of 20 parts or more; City and Trains share 24. They hold 1,167,457 parts.

The same eight requests went to agents with and without the theme skills, one build each way:

| theme | inside the official range, of 14 measures: with / without | share of the parts the skill names: with / without |
|---|---|---|
| City | 13 / 11 | 0.74 / 0.69 |
| Modular Buildings | 12 / 7 | 0.87 / 0.77 |
| Technic | 12 / 12 | 0.90 / 0.80 |
| Speed Champions | 10 / 7 | 0.92 / 0.76 |
| Architecture | 14 / 13 | 0.69 / 0.54 |
| Botanicals | 5 / 10 | 0.90 / 0.51 |
| Star Wars | 14 / too small to measure | 0.83 / 0.54 |
| Trains | 13 / 13 | 0.89 / 0.78 |

With one build per request, a measure or two can be chance. The share of the skill's parts went the same way in all
eight, which chance would do once in 256. Palette and common parts did not differ: both groups could ask `theme()`.
Botanicals has only three official models to measure against, so its ranges are narrow.
