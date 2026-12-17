"""What a professional static model looks like in numbers, and where a model stands against the official sets of
its family. Per model, from the placements and the part titles alone: lots and shapes per 100 parts, colours
with 2% of the parts, the share of the commonest colour, of parts lying sideways, of small parts, parts per
square stud, and the shares of tiles, plates, bricks, slopes, curved parts, brackets and windows.

The numbers say nothing about whether a model is good to look at. They say where it differs from what the
designers of the sets do - and a model that passes every check of its brief with plain walls of plain bricks
differs in most of them (the first modular building an agent made here: 4 of 14 within the official range).

OFFICIAL was measured on the OMR files of 3 December 2026, and again on 6 December: bricks and
plates with studs on a side counted as turning the studs, as brackets are."""
import collections
import re

# [least, lower quartile, upper quartile, most] over the official sets of a family: 14 modular buildings
# (10182 ... 10297), 5 landmarks (10214, 10253, 10256, 10276, 10294), the 27 Architecture sets of 400 parts
# and more, 14 models of the Ideas and CUUSOO numbers (21107 ... 21325; two second models among them)
OFFICIAL = {
    "modular": {"n": 14, "lots_per_100": [12.3, 14.7, 20.9, 22.2], "shapes_per_100": [6.1, 8.4, 10.1, 12.0],
                "colours_2pct": [7, 8, 10, 13], "top_colour_share": [0.177, 0.192, 0.251, 0.385],
                "sideways": [0.036, 0.048, 0.136, 0.195], "small_share": [0.489, 0.519, 0.581, 0.609],
                "parts_per_stud2": [1.44, 1.63, 2.31, 2.92], "kind_tile": [0.143, 0.167, 0.204, 0.216],
                "kind_plate": [0.139, 0.173, 0.219, 0.246], "kind_brick": [0.173, 0.193, 0.247, 0.391],
                "kind_slope": [0.024, 0.033, 0.055, 0.072], "kind_curved": [0.058, 0.083, 0.119, 0.144],
                "kind_bracket_snot": [0.033, 0.051, 0.068, 0.081], "kind_window_door": [0.018, 0.039, 0.065, 0.094]},
    "landmark": {"n": 5, "lots_per_100": [2.4, 2.8, 5.4, 7.6], "shapes_per_100": [1.4, 2.0, 3.3, 3.7],
                 "colours_2pct": [5, 7, 8, 10], "top_colour_share": [0.251, 0.468, 0.588, 0.597],
                 "sideways": [0.088, 0.146, 0.27, 0.347], "small_share": [0.488, 0.588, 0.643, 0.73],
                 "parts_per_stud2": [1.19, 1.49, 2.08, 3.0], "kind_tile": [0.071, 0.076, 0.104, 0.183],
                 "kind_plate": [0.238, 0.239, 0.311, 0.355], "kind_brick": [0.095, 0.162, 0.191, 0.21],
                 "kind_slope": [0.006, 0.033, 0.096, 0.201], "kind_curved": [0.059, 0.094, 0.163, 0.206],
                 "kind_bracket_snot": [0.055, 0.061, 0.084, 0.097], "kind_window_door": [0.028, 0.031, 0.079, 0.099]},
    "architecture": {"n": 27, "lots_per_100": [4.3, 9.4, 18.1, 28.5], "shapes_per_100": [2.2, 6.6, 12.4, 16.5],
                     "colours_2pct": [4, 6, 9, 10], "top_colour_share": [0.183, 0.297, 0.466, 0.758],
                     "sideways": [0.001, 0.036, 0.328, 0.722], "small_share": [0.403, 0.55, 0.688, 0.724],
                     "parts_per_stud2": [0.65, 1.2, 2.12, 5.2], "kind_tile": [0.083, 0.193, 0.316, 0.615],
                     "kind_plate": [0.104, 0.221, 0.318, 0.448], "kind_brick": [0.004, 0.025, 0.109, 0.229],
                     "kind_slope": [0.003, 0.018, 0.083, 0.167], "kind_curved": [0.003, 0.028, 0.144, 0.426],
                     "kind_bracket_snot": [0.008, 0.034, 0.102, 0.206],
                     "kind_window_door": [0.004, 0.01, 0.032, 0.054]},
    "ideas": {"n": 14, "lots_per_100": [9.3, 16.2, 25.5, 35.2], "shapes_per_100": [5.9, 9.0, 16.7, 21.7],
              "colours_2pct": [5, 7, 11, 14], "top_colour_share": [0.113, 0.301, 0.396, 0.56],
              "sideways": [0.008, 0.134, 0.454, 0.687], "small_share": [0.307, 0.46, 0.542, 0.819],
              "parts_per_stud2": [0.41, 0.92, 1.78, 7.78], "kind_tile": [0.023, 0.123, 0.176, 0.388],
              "kind_plate": [0.141, 0.211, 0.265, 0.333], "kind_brick": [0.012, 0.052, 0.195, 0.349],
              "kind_slope": [0.007, 0.047, 0.111, 0.218], "kind_curved": [0.016, 0.049, 0.113, 0.166],
              "kind_bracket_snot": [0.014, 0.08, 0.137, 0.157], "kind_window_door": [0.003, 0.005, 0.04, 0.096]},
}

FAMILIES = {"modular": "the 14 official modular buildings", "landmark": "5 official landmark buildings",
            "architecture": "the 27 Architecture sets of 400 parts and more",
            "ideas": "14 Ideas models (the Ideas and CUUSOO numbers, 21107 ... 21325)",
            "car": "12 official Technic cars (8880, 8448, 42039, 42056, 42077, 42083, 42093, 42096, 42111, "
                   "42115, 42123, 42125)"}

# round 37: the themes with a skill (skills/lego-*), measured the same way on their OMR models (11 December 2026). Speed Champions has 6 there
# and Botanicals 3: their quartiles are a handful of sets'
OFFICIAL["city"] = {"n": 37, "lots_per_100": [24.9, 37.3, 45.4, 62.2], "shapes_per_100": [23.3, 28.6, 37.7, 48.2],
    "colours_2pct": [7, 9, 10, 12], "top_colour_share": [0.143, 0.198, 0.298, 0.422],
    "sideways": [0.031, 0.116, 0.215, 0.428], "small_share": [0.225, 0.377, 0.463, 0.566],
    "parts_per_stud2": [0.08, 0.25, 0.38, 0.91], "kind_tile": [0.047, 0.081, 0.14, 0.229],
    "kind_plate": [0.124, 0.17, 0.205, 0.269], "kind_brick": [0.013, 0.045, 0.111, 0.202],
    "kind_slope": [0.021, 0.061, 0.105, 0.185], "kind_curved": [0.024, 0.059, 0.109, 0.197],
    "kind_bracket_snot": [0.021, 0.055, 0.098, 0.175], "kind_window_door": [0.006, 0.026, 0.051, 0.146]}
OFFICIAL["technic"] = {"n": 102, "lots_per_100": [4.4, 12.2, 23.6, 38.6], "shapes_per_100": [3.8, 9.5, 21.1, 38.6],
    "colours_2pct": [4, 6, 8, 10], "top_colour_share": [0.233, 0.302, 0.409, 0.529],
    "sideways": [0.187, 0.403, 0.552, 0.68], "small_share": [0.0, 0.182, 0.271, 0.462],
    "parts_per_stud2": [0.14, 0.64, 1.04, 1.89], "kind_tile": [0.002, 0.007, 0.022, 0.06],
    "kind_plate": [0.0, 0.005, 0.016, 0.049], "kind_brick": [0.0, 0.001, 0.01, 0.016],
    "kind_slope": [0.001, 0.004, 0.013, 0.032], "kind_curved": [0.005, 0.016, 0.034, 0.077],
    "kind_bracket_snot": [0.0, 0.001, 0.005, 0.008], "kind_window_door": [0.0, 0.002, 0.005, 0.022]}
OFFICIAL["speed_champions"] = {"n": 6, "lots_per_100": [27.4, 34.5, 43.9, 45.6],
    "shapes_per_100": [24.5, 24.8, 36.4, 39.9], "colours_2pct": [6, 7, 9, 9],
    "top_colour_share": [0.298, 0.363, 0.429, 0.467], "sideways": [0.149, 0.214, 0.274, 0.412],
    "small_share": [0.432, 0.486, 0.509, 0.559], "parts_per_stud2": [0.49, 0.56, 0.82, 1.21],
    "kind_tile": [0.077, 0.103, 0.151, 0.153], "kind_plate": [0.185, 0.189, 0.344, 0.345],
    "kind_brick": [0.015, 0.017, 0.037, 0.053], "kind_slope": [0.118, 0.137, 0.182, 0.188],
    "kind_curved": [0.05, 0.058, 0.118, 0.149], "kind_bracket_snot": [0.062, 0.072, 0.092, 0.101],
    "kind_window_door": [0.004, 0.005, 0.011, 0.017]}
OFFICIAL["star_wars"] = {"n": 37, "lots_per_100": [4.0, 16.9, 32.0, 49.7], "shapes_per_100": [3.2, 12.2, 23.9, 43.2],
    "colours_2pct": [3, 4, 8, 13], "top_colour_share": [0.22, 0.296, 0.442, 0.661],
    "sideways": [0.02, 0.119, 0.332, 0.69], "small_share": [0.195, 0.296, 0.421, 0.621],
    "parts_per_stud2": [0.14, 0.39, 0.79, 2.7], "kind_tile": [0.012, 0.072, 0.119, 0.153],
    "kind_plate": [0.131, 0.183, 0.277, 0.518], "kind_brick": [0.02, 0.031, 0.104, 0.493],
    "kind_slope": [0.005, 0.069, 0.122, 0.171], "kind_curved": [0.006, 0.061, 0.104, 0.208],
    "kind_bracket_snot": [0.01, 0.071, 0.106, 0.133], "kind_window_door": [0.002, 0.009, 0.027, 0.073]}
OFFICIAL["train"] = {"n": 46, "lots_per_100": [16.4, 22.1, 33.3, 50.0], "shapes_per_100": [11.1, 15.9, 27.1, 42.5],
    "colours_2pct": [3, 5, 7, 9], "top_colour_share": [0.213, 0.332, 0.449, 0.836],
    "sideways": [0.0, 0.021, 0.061, 0.209], "small_share": [0.197, 0.342, 0.465, 0.677],
    "parts_per_stud2": [0.05, 0.19, 0.92, 1.64], "kind_tile": [0.007, 0.042, 0.103, 0.177],
    "kind_plate": [0.074, 0.177, 0.243, 0.304], "kind_brick": [0.043, 0.154, 0.275, 0.645],
    "kind_slope": [0.005, 0.035, 0.097, 0.226], "kind_curved": [0.006, 0.02, 0.101, 0.169],
    "kind_bracket_snot": [0.001, 0.023, 0.066, 0.124], "kind_window_door": [0.012, 0.04, 0.078, 0.229]}
OFFICIAL["botanicals"] = {"n": 3, "lots_per_100": [10.5, 10.5, 31.6, 31.6], "shapes_per_100": [8.9, 8.9, 25.1, 25.1],
    "colours_2pct": [7, 7, 18, 18], "top_colour_share": [0.145, 0.145, 0.297, 0.297],
    "sideways": [0.087, 0.087, 0.451, 0.451], "small_share": [0.374, 0.374, 0.713, 0.713],
    "parts_per_stud2": [0.69, 0.69, 0.96, 0.96], "kind_tile": [0.077, 0.077, 0.394, 0.394],
    "kind_plate": [0.145, 0.145, 0.27, 0.27], "kind_brick": [0.019, 0.019, 0.028, 0.028],
    "kind_slope": [0.061, 0.061, 0.061, 0.061], "kind_curved": [0.15, 0.15, 0.276, 0.276],
    "kind_bracket_snot": [0.087, 0.087, 0.107, 0.107], "kind_window_door": [0.014, 0.014, 0.144, 0.144]}
FAMILIES.update({
    "city": "37 official City sets of 150 parts and more (2005-2019: stations, shops, trucks, planes - those in the "
            "OMR)",
    "technic": "102 official Technic sets of 150 parts and more from 2005 on (studless)",
    "speed_champions": "the 6 official Speed Champions cars in the OMR (75870, 75878, 75892, 75893, 75895, 76897; "
                       "2016-2020)",
    "star_wars": "37 official Star Wars sets of 150 parts and more (1999-2020: ships, walkers, UCS models)",
    "train": "46 official trains of 150 parts and more (LEGO's train lines from 1980, City's, and 10158, 10183, "
             "10233, 10277)",
    "botanicals": "the 3 official Botanicals sets in the OMR (10280 Flower Bouquet, 10281 Bonsai Tree, 10349 Happy "
                  "Plants)",
})

# the body of a car (body_measures() below; 5 December 2026)
OFFICIAL["car"] = {"n": 12, "as_high_as_the_roof": [0.263, 0.369, 0.506, 0.671],
                   "lower_end_in_wheels": [0.91, 0.975, 1.19, 1.42], "higher_end_in_wheels": [1.17, 1.345, 1.762, 1.99],
                   "roof_in_wheels": [1.62, 1.772, 1.992, 2.11], "at_an_angle": [0.112, 0.238, 0.311, 0.45],
                   "panels": [0.0, 0.028, 0.038, 0.051], "panel_ways": [0, 3.75, 9.25, 15],
                   "side_filled": [0.797, 0.865, 0.907, 0.974], "plan_filled": [0.592, 0.84, 0.927, 0.998],
                   "over_the_wheels": [0.1, 0.78, 1.21, 2.55]}
# the line of the top from one end to the other, in wheel diameters above the ground, at 16 places along the
# length: what a designer of the sets draws first
TOP_LINES = {"42056 (911 GT3 RS)": [0.8, 0.9, 1.1, 1.2, 1.2, 1.2, 1.2, 0.8, 1.8, 1.8, 1.7, 1.6, 1.5, 1.4, 1.3, 1.8],
             "42115 (Sian)": [0.9, 1.1, 1.2, 1.3, 1.4, 1.5, 1.7, 1.7, 1.6, 1.6, 1.6, 1.6, 1.5, 1.5, 1.5, 1.4],
             "42111 (Charger)": [1.6, 1.6, 1.8, 1.9, 1.7, 1.6, 2.0, 2.0, 2.0, 2.0, 2.0, 1.8, 1.6, 1.4, 1.4, 1.4],
             "8880 (Super Car)": [0.9, 1.1, 1.2, 1.3, 1.0, 1.1, 1.1, 1.8, 1.8, 1.8, 1.8, 1.7, 1.6, 1.5, 1.7, 1.4]}

KINDS = (("tile", ("tile",)), ("slope", ("slope", "roof", "wedge")),
         ("curved", ("round", "cylinder", "cone", "dome", "dish", "arch", "curved", "macaroni", "hemisphere")),
         ("window_door", ("window", "door", "glass", "windscreen", "fence", "bar ")), ("technic", ("technic",)),
         ("bracket_snot", ("bracket", "with stud on", "with studs on", "headlight", "with clip", "with handle",
                           "hinge", "with bar", "jumper", "with 1 stud", "with pin")),
         ("plate", ("plate",)), ("brick", ("brick",)))

# studs on a side, the front or the back, however many: "Brick 1 x 2 with Two Studs on One Side" (11211), "1 x 4
# with 4 Studs on One Side" - not "with studs on", and a modular's 32 of them counted as plain bricks (0.001
# turned the studs). Studs on top, on an edge or the ends are not sideways.
SIDE_STUDS = re.compile(r"studs? on (?:\w+ ){0,2}(?:sides?|front|back)\b")

# what each measure is, and what a designer of sets does about it when a model is below / above every one of
# theirs (said only then: inside their range a number is no finding)
MEASURES = {
    "lots_per_100": ("different lots (a part in a colour) per 100 parts",
                     "the same few parts in the same few colours, over and over",
                     None),
    "shapes_per_100": ("different shapes per 100 parts",
                       "few shapes - walls and floors made of one kind of part. A set breaks a surface up: masonry "
                       "and grooved bricks (98283, 2877), arches over openings, round bricks and plates as "
                       "columns and cornices, jumpers (15573) for half-stud steps, grilles (2412b), ingots (99563)",
                       None),
    "colours_2pct": ("colours that are 2% of the parts or more",
                     "few colours: sets add a second wall colour for a base or a band, and an accent for doors, "
                     "awnings and trim",
                     "many colours of weight: a set keeps to a palette"),
    "top_colour_share": ("share of the commonest colour",
                         None,
                         "one colour is most of the model: break it with a base course, a band, window "
                         "surrounds or a roof in another colour"),
    "sideways": ("share of parts lying on their side (studs not up)",
                 "almost everything is stacked studs up. Sets build sideways too: brackets (99780, 99207, 36840, "
                 "2436b) and bricks with studs on the side (87087, 4070, 11211, 22885) carry facing tiles, signs, "
                 "lamps, sills, shutters and lettering - cladding(cells, face, levels) lays such bands (sills, "
                 "string courses, a frieze of round plates) or a smooth panel round the windows on a wall in one "
                 "call",
                 None),
    "small_share": ("share of 1 x 1 and 1 x 2 parts among those with a size in their name",
                    "large parts: the detail of a set is in its 1 x 1 and 1 x 2 parts",
                    None),
    "parts_per_stud2": ("parts per square stud of footprint",
                        "thin for its footprint: a shell - no floors with their furniture, no depth in the walls; "
                        "or open ground on a large base, paved and empty - the sets fill it (benches, lamps, "
                        "planters, bins, bicycles, figures at work) or build on a base no larger than the scene",
                        None),
    "kind_tile": ("share of tiles",
                  "studs show where a set is smooth: tiles on floors, pavements, sills, parapets, steps and "
                  "table tops",
                  "tiled over: the sets tile the pavement, floors, sills, steps and tops, and leave studs on lawns, "
                  "yards, back lots and flat roofs - a plate in a green or tan for a lawn or a bed a plate up, the "
                  "base's own studs elsewhere. unpave(cells) takes the tiles off an area"),
    "kind_plate": ("share of plates",
                   "few plates: the sets build a floor of two layers of plates and tile it only where it is smooth "
                   "(slab(cells, layers=2)), run plate courses and ledges along a facade (wall(bands=[{\"plates\": "
                   "1, \"after\": 5, ...}])), make sills, canopies and a cornice that steps out of plates, and raise "
                   "a lawn, a bed or a platform with plates rather than bricks",
                   None),
    "kind_brick": ("share of bricks", None,
                   "walls of plain bricks: sets mix in plates and tiles as courses and ledges, windows, arches "
                   "and profile bricks"),
    "kind_slope": ("share of slopes", "hardly a slope: roofs, awnings, buttresses, plinths, gables", None),
    "kind_curved": ("share of round and curved parts (round bricks and plates, arches, cones, domes, dishes, "
                    "macaroni; a curved slope - \"Slope Curved\" - is counted with the slopes, in the sets' "
                    "figures as in the model's)",
                    "hardly anything round: arches over windows and doors, columns of round bricks, dishes and "
                    "domes (a curved slope counts as a slope here)",
                    "more round and curved parts than any of these sets: they keep curves for what is round - an "
                    "arch, a column, a dome, a roof's sweep - and lay walls, floors and ground straight"),
    "kind_bracket_snot": ("share of parts that turn the studs (brackets, studs on the side, clips, hinges, jumpers)",
                          "few parts that turn the studs or hold something: brackets, bricks with studs on the "
                          "side, clips with bars, hinges, jumpers (cladding() puts bricks with studs on the side "
                          "in a wall's courses and lays tiles on them)",
                          None),
    "kind_window_door": ("share of windows, doors, glass, fences and bars (a colonnade of bars counts here: "
                         "21022's measures 0.168)",
                         "few windows and doors for its size", None),
    # a car's body
    "as_high_as_the_roof": ("share of the length where the top is within 15% of the roof's height",
                            "a cabin that is short for the car",
                            "the top is one level from end to end - a deck, not a car: on the sets the bonnet "
                            "and the tail lie well below the roof and the cabin stands out of them (see "
                            "top_line against their_top_lines). Lower the bonnet and the tail, or raise the roof"),
    "lower_end_in_wheels": ("height of the top at the lower end of the car, in wheel diameters",
                            None,
                            "the nose stands high: on the sets the top of the nose is about one wheel diameter "
                            "above the ground and the bonnet rises from it to the windscreen. A bonnet that "
                            "slopes: panels hung on a line of pins at the front and held by a strut "
                            "(strut_places), or fairings, whose skin slopes on a level mounting (panels())"),
    "higher_end_in_wheels": ("height of the top at the higher end of the car, in wheel diameters", None,
                             "the tail stands high: the sets let the line fall from the roof to the tail"),
    "roof_in_wheels": ("height of the roof in wheel diameters",
                       "a low roof for these wheels", "a tall roof for these wheels"),
    "at_an_angle": ("share of parts that stand at an angle to the grid the model is built on",
                    "nearly every part is square to the grid: the sets' pillars, windscreens, bonnets, flanks and "
                    "wings stand at slopes - beams pinned at two holes a diagonal apart (beam_between: 3-4-5), "
                    "leaves on a hinge line held by a strut (strut_places), axles in angle connectors, "
                    "flexible axles (flex)",
                    None),
    "panels": ("share of panels among the parts",
               "few panels: the skin of a set's body is panels and fairings (panels() lists them, cover() fits "
               "them to an area), with beams and flexible axles as its lines",
               None),
    "panel_ways": ("directions the panels' skins look in",
                   "the panels look few ways: all flat on top or upright on the sides. The sets turn them to "
                   "follow the body - over the wings, down the flanks, across the tail",
                   None),
    "over_the_wheels": ("studs of air over a tyre as it stands, up to the lowest part above it (the middle one of "
                        "the model's wheels)",
                        None,
                        "the arches stand high over the wheels: on the sets a wing or an arch lies half a stud to a "
                        "stud and a half over the tyre as it stands. How far a tyre really comes up - over its "
                        "spring's stroke, at full lock - is what room() says (`wheels`: comes_up_studs); an arch "
                        "clears that by a stud and need not clear more (`wheels` below: `more_than_it_needs`)"),
    "side_filled": ("share of the side view that is filled, under the line of the top",
                    "the side shows through: open bays where the sets have a door, a sill, a flank panel", None),
    "plan_filled": ("share of the plan (seen from above) that is filled",
                    "seen from above much of the car is open", None),
}


# the most tiles any official modular building has (0.216 of its parts): the scene tools that lay tiles warn past it
TILED_OVER = 0.22


def tiled_over(s, adding: int = 0) -> dict | None:
    """A warning when tiles are - or, with `adding` tiles more, would be - more of the whole model's parts than
    in any official modular building (the main model with its submodels; none under 150 parts)."""
    try:
        m = measures(s)
    except Exception:
        return None
    n = m.get("parts", 0)
    if n + adding < 150:
        return None
    share = (m.get("kind_tile", 0.0) * n + adding) / (n + adding)
    # against the family the model was last set against (describe_model / review like=): an Architecture
    # model's builder was told its 28% of tiles against the modulars' 14-22% - the Architecture sets run to
    # 62%, their middle half 19-32% (round 37's Architecture trial)
    fam = (getattr(s, "__dict__", {}) or {}).get("_family")
    rng = OFFICIAL.get(fam, {}).get("kind_tile") if fam else None
    if rng and fam != "modular":
        if share <= rng[3]:
            return None
        said = (getattr(s, "_tiles_said", None) or {}).get(getattr(s, "main", ""))
        if said is not None and share < said + 0.03:
            return dict(tile_share=round(share, 3))
        if not adding:
            s._tiles_said = {getattr(s, "main", ""): share}
        return dict(warning=(
            f"tiles {'would be' if adding else 'are now'} {share:.0%} of the model's parts - more than in any of "
            f"{FAMILIES[fam]} ({rng[0]:.0%}-{rng[3]:.0%}, the middle half {rng[1]:.0%}-{rng[2]:.0%}). unpave(cells) "
            f"takes the tiles off an area"), tile_share=round(share, 3), family=fam)
    if share <= TILED_OVER:
        return None
    try:
        kept_ = getattr(s.models[s.main], "reserved", None) or {}
    except Exception:
        kept_ = {}
    if kept_:
        # a site whose plots wait for blocks to be brought in (reserve): its streets and squares are tiled, and the
        # buildings are most of the scene's parts - set against the modulars, a seaside town's site of pavement and
        # pier was told its tiles were 76% of it (round 34)
        return dict(tile_share=round(share, 3),
                    site_only=f"the site alone: {len(kept_)} plot{'s' if len(kept_) != 1 else ''} kept for blocks to "
                              "be brought in - the scene's share is the one to hold to the modulars' 14-22%, once "
                              "they are in")
    # said once, then again only when the share has grown by 3 points since: a city centre's builders read it on
    # every paving call after the first, the brief's own tiled forecourt among them (round 33)
    said = (getattr(s, "_tiles_said", None) or {}).get(getattr(s, "main", ""))
    if said is not None and share < said + 0.03:
        return dict(tile_share=round(share, 3))
    if not adding:
        s._tiles_said = {getattr(s, "main", ""): share}
    return dict(warning=(
        f"tiles {'would be' if adding else 'are now'} {share:.0%} of the model's parts - in the official modular "
        "buildings 14-22%: they tile the pavement, floors, sills, steps and tops, and leave studs on lawns, yards, "
        "back lots and flat roofs (a plate in a green or tan for a lawn or a bed, the base's own studs "
        "elsewhere). unpave(cells) takes the tiles off an area" +
        ("" if fam == "modular" else
         " (the modulars are the yardstick until the model is set against its own family: describe_model(like=...)"
         " once - 'architecture', 'city', 'star_wars' ... - and this is told against that family's sets)")),
        tile_share=round(share, 3))


def kind(title: str) -> str:
    t = title.lower()
    if t.startswith("plant"):
        return "plant"
    if "minifig" in t or t.startswith(("animal", "figure")):
        return "minifig_or_nature"
    for k, words in KINDS:
        if any(w in t for w in words) or (k == "bracket_snot" and SIDE_STUDS.search(t) and "without stud" not in t):
            return k
    return "other"


def _colour_called(s, code) -> str:
    try:
        return s.lib.colours.name(code)
    except Exception:
        return str(code)


def measures(s, model: str | None = None) -> dict:
    """The measures of a model of the session (the main one by default)."""
    import numpy as np
    insts, _ = s._instances_of(model or s.main)
    insts = [i for i in insts if getattr(i, "role", "part") in ("part", "chain")]
    n = len(insts)
    if not n:
        return dict(parts=0)
    title = {}

    def tt(i):
        if i.part not in title:
            f = s.lib.file(i.part)
            title[i.part] = ((f.title if f else "") or "").lstrip("=~_ ")
        return title[i.part]
    up = np.array([float(i.m[:3, :3][1, 1]) for i in insts])        # the part's up against the model's: +1 studs up
    pos = np.array([i.m[:3, 3] for i in insts])
    lots = collections.Counter((str(i.part).lower(), i.color) for i in insts)
    shapes = collections.Counter(str(i.part).lower() for i in insts)
    cols = collections.Counter(i.color for i in insts)
    kinds = collections.Counter(kind(tt(i)) for i in insts)

    def area(t):                                    # "Brick  1 x  2", "Plate 2 x 4": its footprint in studs
        m_ = re.search(r"(\d+)\s*x\s*(\d+)", t)
        return int(m_.group(1)) * int(m_.group(2)) if m_ else None
    areas = [a for a in (area(tt(i)) for i in insts) if a]
    lo, hi = pos.min(0), pos.max(0)
    fx, fz, h = (hi[0] - lo[0]) / 20 + 1, (hi[2] - lo[2]) / 20 + 1, (hi[1] - lo[1]) / 24 + 1
    out = dict(parts=n, lots=len(lots), shapes=len(shapes), colours=len(cols),
               colours_2pct=sum(1 for _, k in cols.most_common() if k >= 0.02 * n),
               lots_per_100=round(100 * len(lots) / n, 1), shapes_per_100=round(100 * len(shapes) / n, 1),
               top_colour_share=round(cols.most_common(1)[0][1] / n, 3),
               top_colour=_colour_called(s, cols.most_common(1)[0][0]),
               studs_up=round(float((up > 0.99).mean()), 3), sideways=round(float((np.abs(up) < 0.1).mean()), 3),
               upside_down=round(float((up < -0.99).mean()), 3),
               at_an_angle=round(float(((np.abs(up) >= 0.1) & (np.abs(up) <= 0.99)).mean()), 3),
               kinds={k: round(v / n, 3) for k, v in kinds.most_common()},
               small_share=round(sum(1 for a in areas if a <= 2) / max(len(areas), 1), 3),
               median_area=float(np.median(areas)) if areas else None,
               footprint=[round(float(fx), 1), round(float(fz), 1)], bricks_high=round(float(h), 1),
               parts_per_stud2=round(n / max(float(fx * fz), 1.0), 2), submodels=len(s.models) - 1)
    for k, v in out["kinds"].items():
        out["kind_" + k] = v
    wings_ = sum(1 for i in insts if tt(i).lower().startswith("wing "))
    if wings_:
        out["wedge_plates"] = round(wings_ / n, 3)
    return out


_FAMILY_PARTS = None


def family_parts() -> dict:
    """{family: {n, parts: {number: [sets, median per 1,000 parts, median share on its side]}}}: the parts at least
    half of a family's official sets use (8 December 2026)."""
    global _FAMILY_PARTS
    if _FAMILY_PARTS is None:
        import json
        from pathlib import Path
        try:
            _FAMILY_PARTS = json.loads((Path(__file__).resolve().parent / "data" / "family_parts.json").read_text())
        except Exception:
            _FAMILY_PARTS = {}
    return _FAMILY_PARTS


def their_parts_little_used(s, family: str, model: str | None = None, most: int = 12) -> list:
    """The parts at least half of the family's sets use that this model uses a quarter as much of or less (per
    1,000 parts) - the commonest first: where a set's variety and detail come from. Each: number, title, in how
    many of the sets, their median per 1,000 and how much of it lies on its side, here per 1,000."""
    fp = family_parts().get(family)
    if not fp:
        return []
    insts, _ = s._instances_of(model or s.main)
    insts = [i for i in insts if getattr(i, "role", "part") in ("part", "chain")]
    n = len(insts)
    if n < 150:
        return []
    present = {}

    def now(p):
        if p not in present:
            x = p
            for _ in range(4):
                f = s.lib.file(x + ".dat")
                if f is None or not f.alias_of or not s.lib.has(f.alias_of):
                    break
                x = f.alias_of.removesuffix(".dat")
            present[p] = x
        return present[p]
    here = collections.Counter(now(str(i.part).lower().removesuffix(".dat")) for i in insts)
    out = []
    for part, (sets, per_1000, side) in fp["parts"].items():
        mine = 1000.0 * here.get(part, 0) / n
        if mine > 0.25 * per_1000:
            continue
        f = s.lib.file(part + ".dat")
        out.append(dict(part=part, title=((f.title if f else "") or "").lstrip("=~_ "),
                        in_their_sets=f"{sets} of {fp['n']}", their_per_1000=per_1000,
                        **({"on_its_side_in_theirs": side} if side >= 0.05 else {}),
                        here_per_1000=round(mine, 1)))
        if len(out) >= most:
            break
    return out


def against(p: dict, family: str) -> dict:
    """Each measure against what the official sets of the family do: where it stands, and whether it is within
    their range ("in the middle": between their quartiles)."""
    rows = {}
    for k, (lo, q1, q3, hi) in ((k, v) for k, v in OFFICIAL[family].items() if k != "n"):
        v = p.get(k, 0)
        if v is None:
            continue                                # (no wheel with anything over it: nothing to set against theirs)
        rows[k] = dict(v=v, official=[lo, hi], within=lo <= v <= hi,
                       where="below all of them" if v < lo else "above all of them" if v > hi else
                       "in the middle" if q1 <= v <= q3 else "low" if v < q1 else "high")
    return rows


def _each_placed(s, fam: str, model: str | None = None) -> dict | None:
    """A scene of several buildings - a street, a square - set against the family building by building: each
    submodel it places of 150 parts or more (placed once), with how many measures lie within the sets' range and
    which do not. A city centre's merger read one verdict for the whole street, which means nothing for a street,
    and ran describe_model(model=) four times (round 33)."""
    mname = s._model_name(model) if model else s.main
    seen, rows = set(), []
    for r in s.models[mname].refs:
        sub = s._model_name(r.name)
        if sub not in s.models or sub in seen:
            continue
        seen.add(sub)
        p_ = measures(s, sub)
        if p_.get("parts", 0) < 150:
            continue
        rs_ = against(p_, fam)
        rows.append(dict(model=getattr(s.models[sub], "display", "") or sub, placed_as=r.id, parts=p_["parts"],
                         within=sum(1 for x in rs_.values() if x["within"]), of=len(rs_),
                         outside={k: x["where"] for k, x in rs_.items() if not x["within"]}))
    if len(rows) < 2:
        return None
    return dict(rows=rows[:24], what=f"each of the {len(rows)} submodels of 150 parts or more it places, set "
                                    f"against the family alone: a street or a square of buildings is no one "
                                    f"building (describe_model(model=..., like=) for one in full)")


def profile(s, like: str, model: str | None = None) -> dict:
    """A model against the official sets of a family, for its designer: the measures that lie outside what any
    of those sets does, each with what the sets do about it; those toward an end of their range; how many are
    within. {"error": ...} for a family that is not known, {"too_small": ...} under 150 parts (shares of a
    handful of parts say nothing)."""
    fam = (like or "").strip().lower()
    if fam not in OFFICIAL:
        return dict(error=f"no family {like!r}: one of " + ", ".join(f"{k!r} ({v})" for k, v in FAMILIES.items()))
    try:
        s.__dict__["_family"] = fam                   # (the yardstick tiled_over() then holds the tiles to)
    except Exception:
        pass
    p = body_measures(s, model) if fam == "car" else measures(s, model)
    if fam == "car" and not p.get("wheel_studs"):
        return dict(like=fam, parts=p.get("parts", 0),
                    no_wheels="no tyre in the model: a car's body is measured in wheel diameters")
    if p.get("parts", 0) < 150:
        return dict(like=fam, parts=p.get("parts", 0),
                    too_small="under 150 parts the shares say nothing yet: ask again when the model has grown")
    rows = against(p, fam)
    outside, toward = [], []
    for k, r in rows.items():
        name, low, high = MEASURES[k]
        q1, q3 = OFFICIAL[fam][k][1], OFFICIAL[fam][k][2]
        # (the commonest colour by name: a city centre's builder took it for Tan, and it was White; round 33)
        col_ = {"colour": p["top_colour"]} if k == "top_colour_share" and p.get("top_colour") else {}
        if not r["within"]:
            say = low if r["where"].startswith("below") else high
            outside.append(dict(measure=k, what_it_is=name, here=r["v"], **col_, theirs=r["official"], where=r["where"],
                                **({"what_sets_do": say} if say else {})))
        elif r["where"] in ("low", "high"):
            toward.append(dict(measure=k, here=r["v"], **col_, their_middle_half=[q1, q3], where=r["where"]))
    # every measure in one table, those in the middle of their range too (a builder asked for "the full table
    # of all 14"): here, and the middle half of the sets'
    every_ = {k: dict(here=r["v"], **({"colour": p["top_colour"]} if k == "top_colour_share" and p.get("top_colour") else {}),
                      their_middle_half=[OFFICIAL[fam][k][1], OFFICIAL[fam][k][2]], where=r["where"])
              for k, r in rows.items()}
    out = dict(like=fam, against=FAMILIES[fam], parts=p["parts"], within=sum(1 for r in rows.values() if r["within"]),
               of=len(rows), outside_what_any_of_them_does=outside, toward_an_end_of_their_range=toward,
               every_measure=every_,
               note="numbers of parts, not looks: they say where the model differs from what the designers of "
                    "those sets do - look at the renders for whether it matters here")
    if fam != "car":
        try:
            few = their_parts_little_used(s, fam, model)
        except Exception:
            few = None
        if few:
            out["their_parts_little_used_here"] = few
        try:
            each_ = _each_placed(s, fam, model)
        except Exception:
            each_ = None
        if each_:
            out["each_placed"] = each_
    if p.get("wedge_plates", 0) >= 0.02:
        # (theme() reads Rebrickable's names, where these are "Wedge Plate" and count with the slopes; here, as in
        # the sets' measures above, LDraw's "Wing" is no kind - a starfighter's builder chased theme()'s slopes,
        # round 37)
        out["wedge_plates"] = (f"{p['wedge_plates']:.1%} of its parts are wedge plates (LDraw 'Wing ...'): in no kind "
                               f"here, as in the sets' measures; theme() counts them with the slopes (Rebrickable "
                               f"calls them 'Wedge Plate') - take them off its slope share before setting the two side "
                               f"by side")
    if fam == "car":
        import numpy as np
        t = np.array(p["top_line"], float) / p["wheel_studs"]
        e = max(1, int(round(0.04 * len(t))))
        t = t[e:len(t) - e] if len(t) > 2 * e + 2 else t
        x = np.linspace(0, len(t) - 1, 16)
        out["top_line"] = dict(here=[round(float(np.interp(v, np.arange(len(t)), t)), 1) for v in x],
                               their_top_lines=TOP_LINES,
                               read="the height of the top along the middle of the car, in wheel diameters "
                                    "above the ground, at 16 places from one end to the other (wheels left "
                                    f"out; this car's wheel: {p['wheel_studs']:g} studs, its roof "
                                    f"{p['roof_studs']:g} studs up). Theirs run from the nose")
        try:
            _floor_and_wheels(s, model, p, out, e, x)
        except Exception as e_:
            out["floor_error"] = repr(e_)[:160]
    return out


def _line_measures(top, dia) -> dict:
    """The measures of a top line (studs above the ground, a stud a place along the car) - as body_measures()
    takes them of a model's own."""
    import numpy as np
    top = np.asarray(top, float)
    nl = len(top)
    e = max(1, int(round(0.04 * nl)))
    core = top[e:nl - e] if nl > 2 * e + 2 else top
    roof = float(np.percentile(core, 95))
    q = max(1, int(round(0.12 * nl)))
    ends = sorted([float(np.median(core[:q])), float(np.median(core[-q:]))])
    return dict(roof_studs=round(roof, 1), as_high_as_the_roof=round(float(np.mean(core >= 0.85 * roof)), 3),
                lower_end_in_wheels=round(ends[0] / dia, 2), higher_end_in_wheels=round(ends[1] / dia, 2))


def _floor_and_wheels(s, model, p, out, e, x):
    """What the body was built on, where room(keep=True) noted it: the line of the top then beside the line
    now, and each wheel's arch beside how far the tyre comes up."""
    import numpy as np
    from . import room as _room
    mdl = s.model(model)
    s._poses(mdl)
    fl = (getattr(mdl, "floor", None) or {}).get("middle")
    dia = p["wheel_studs"]
    if fl and fl["la"] == p["axis_long"]:
        # the same 16 places, by where they are along the car
        X = p["from_ldu"] + (e + x + 0.5) * 20.0
        h = np.asarray(fl["h"], float)
        idx = (X - fl["x0"]) / 20.0 - 0.5
        # (measured from what the model stood on then to what it stands on now)
        shift = (p["ground_y"] - fl["ground"])
        f = np.where((idx < -0.5) | (idx > len(h) - 0.5), np.nan, np.interp(idx, np.arange(len(h)), h + shift))
        here = np.asarray(out["top_line"]["here"], float) * dia * 20.0
        above = (here - f) / 20.0
        out["top_line"]["floor"] = [None if np.isnan(v) else round(float(v) / 20.0 / dia, 1) for v in f]
        out["top_line"]["above_the_floor_studs"] = [None if np.isnan(v) else round(float(v), 1) for v in above]
        out["top_line"]["floor_read"] = (
            "floor: the line of the model's top when its room was noted (room(keep=True), on the chassis before "
            "the body) - no body's line lies below it; above_the_floor_studs: how far the top stands above it "
            "now, place by place. On the sets a bonnet and a tail lie on what is under them: a stud or so")
        n0 = (getattr(mdl, "floor", None) or {}).get("parts")
        if n0:
            n1 = _room._n_parts(s, model)
            out["top_line"]["floor_noted_on_parts"] = int(n0)
            if n1 < 1.05 * n0 + 5:
                out["top_line"]["floor_says"] = (
                    f"the floor was noted when the model had {int(n0)} parts and it has {n1}: next to nothing was "
                    f"built on it since, so above_the_floor_studs sets the model against itself. If a body is on "
                    f"already, this is no floor - the line has to be noted on the chassis alone")
        # what this floor lets a body's line be: a top lying one stud above it from end to end, by the measures
        # a body's own line is taken by
        hf = np.asarray(fl["h"], float)
        k = np.where(hf > 0)[0]
        if len(k) >= 8 and dia > 0:
            lm = _line_measures((np.interp(np.arange(k[0], k[-1] + 1), k, hf[k]) + shift + 20.0) / 20.0, dia)
            theirs = {m_: [OFFICIAL["car"][m_][0], OFFICIAL["car"][m_][-1]]
                      for m_ in ("as_high_as_the_roof", "lower_end_in_wheels")}
            row = dict(as_high_as_the_roof=lm["as_high_as_the_roof"], lower_end_in_wheels=lm["lower_end_in_wheels"],
                       theirs=theirs, here={m_: p.get(m_) for m_ in theirs},
                       read="what this floor lets a body's line be: the same two measures for a top lying one "
                            "stud above the floor from end to end. Where `here` stands above these, that is the "
                            "body's doing and comes down with it; where these stand above `theirs`, it is the "
                            "chassis'")
            if lm["lower_end_in_wheels"] > theirs["lower_end_in_wheels"][1]:
                row["says"] = ("the floor's own end stands higher than the lower end of any of the sets: a bonnet "
                               "there lies between what stands up (towers, a frame), flush with it and not on it, "
                               "or the nose goes on ahead of the chassis' end, lower than the floor is there")
            out["top_line"]["a_stud_above_the_floor"] = row
        ends = [above[:4], above[-4:]]
        high = [float(np.nanmedian(a_)) for a_ in ends if np.isfinite(a_).any()]
        if high and max(high) > 2.0:
            out["top_line"]["says"] = (
                f"at an end of the car the top stands {max(high):.1f} studs above the floor: the body there is "
                f"that much air and plastic over the chassis. A bonnet or a deck lies a stud above what is under "
                f"it; where the floor itself is high for a car (their_top_lines: about one wheel at the nose), "
                f"it is the chassis' top there - a tower, a frame - that has to come down or be let through the body")
    rows = [dict(r) for r in p.get("over_each_wheel", [])]
    if rows and _room.rooms(s, model):
        try:
            up = {w["tyre"]: w for w in _room._wheels(s, _room.swept(s, model, budget=90.0), model)}
        except Exception:
            up = {}
        for r in rows:
            w = up.get(r["tyre"])
            if w is None:
                continue
            r["comes_up_studs"] = w["comes_up_studs"]
            if "studs_over_it" in r:
                r["more_than_it_needs"] = round(r["studs_over_it"] - w["comes_up_studs"] - 1.0, 1)
        spare = [r["more_than_it_needs"] for r in rows if "more_than_it_needs" in r]
        if spare and max(spare) > 1.0:
            out["wheels_say"] = (f"an arch stands up to {max(spare):.1f} studs higher than its wheel needs (what "
                                 f"the tyre comes up over its noted travel, and a stud): lowered by that much it "
                                 f"still clears the wheel at full bump and full lock")
        elif spare and min(spare) < -1.0:
            out["wheels_say"] = ("an arch is lower than its tyre comes up over its noted travel: room() names "
                                 "the parts the wheel meets")
    if rows:
        out["wheels"] = rows
        out["wheels_read"] = ("studs_over_it: the air over the tyre as it stands, up to the lowest part above it "
                              "(lowest_over_it)" + ("; comes_up_studs: how far the tyre's top comes up over its "
                                                    "noted travel; more_than_it_needs: the air beyond that and a "
                                                    "stud" if any("comes_up_studs" in r for r in rows) else
                                                    "; room(keep=True) on the chassis notes how far each tyre "
                                                    "comes up, and this then says how much of that air is needed"))


# ------------------------------------------------------------------------------------------------ a car's body
#
# body_measures(): what the body of a Technic car is in numbers, from where its parts' surfaces are: the line
# of its top from end to end (how much of the length is as high as the roof, how far the ends are below it),
# how much of its side and of its plan is filled, how many of its parts are panels and in how many
# directions their skins look, how many parts stand at an angle to the grid. OFFICIAL["car"]: the official
# Technic cars of the corpus.
# (Two bodies designed here on a rolling chassis kept every function and were a deck at one height from
# nose to tail, every part square to the grid: nothing the designer was shown said so.)

_SURF = {}


def _surface(scope, part, most=260):
    """A few hundred points of a part's surface, in its own frame."""
    import numpy as np
    if part in _SURF:
        return _SURF[part]
    f = scope.flat(part)
    if f is None or not len(f.tris):
        pts = np.zeros((0, 3))
    else:
        t = np.asarray(f.tris, float)
        pts = np.vstack([t.reshape(-1, 3), t.mean(1)])
        if len(pts) > most:
            pts = pts[np.linspace(0, len(pts) - 1, most).astype(int)]
        # (a big flat face is two triangles: its corners and middles alone leave the cells between empty)
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        big = np.where(area > 300.0)[0]
        if len(big):
            n = np.clip((area[big] / 150.0).astype(int), 1, 60)
            idx = np.repeat(big, n)
            rng = np.random.default_rng(0)
            r1, r2 = np.sqrt(rng.random(len(idx))), rng.random(len(idx))
            more = a[idx] * (1 - r1)[:, None] + b[idx] * (r1 * (1 - r2))[:, None] + c[idx] * (r1 * r2)[:, None]
            pts = np.vstack([pts, more])
    if len(_SURF) > 3000:
        _SURF.clear()
    _SURF[part] = pts
    return pts


def body_measures(s, model: str | None = None) -> dict:
    import numpy as np
    insts, ids_ = s._instances_of(model or s.main)
    id_of = {id(i): o for i, o in zip(insts, ids_)}
    insts = [i for i in insts if getattr(i, "role", "part") in ("part", "chain")]
    n = len(insts)
    if not n:
        return dict(parts=0)
    scope = s.doc().scope
    title = {}

    def tt(i):
        if i.part not in title:
            f = s.lib.file(i.part)
            title[i.part] = ((f.title if f else "") or "").lstrip("=~_ ")
        return title[i.part]
    P, own = [], []
    for k, i in enumerate(insts):
        q = _surface(scope, i.part)
        if len(q):
            P.append(q @ i.m[:3, :3].T + i.m[:3, 3])
            own.append(np.full(len(q), k))
    P, own = np.vstack(P), np.concatenate(own)
    lo, hi = P.min(0), P.max(0)
    la = 2 if (hi[2] - lo[2]) >= (hi[0] - lo[0]) else 0          # the axis the car is long in
    wa = 0 if la == 2 else 2
    L, W, H = (hi[la] - lo[la]) / 20.0, (hi[wa] - lo[wa]) / 20.0, (hi[1] - lo[1]) / 20.0
    nl, nw, nh = int(np.ceil(L)), int(np.ceil(W)), int(np.ceil(H))
    il = np.clip(((P[:, la] - lo[la]) / 20.0).astype(int), 0, nl - 1)
    iw = np.clip(((P[:, wa] - lo[wa]) / 20.0).astype(int), 0, nw - 1)
    ih = np.clip(((hi[1] - P[:, 1]) / 20.0).astype(int), 0, nh - 1)        # studs above the ground
    wheel = np.array([("tyre" in tt(i).lower() or "tire" in tt(i).lower() or "wheel" in tt(i).lower()) for i in insts])
    is_wheel = wheel[own]
    tyres = [i for i in insts if "tyre" in tt(i).lower() or "tire" in tt(i).lower()]
    dia = 0.0
    for i in tyres:
        f = scope.flat(i.part)
        if f is not None and len(f.tris):
            b0, b1 = f.bbox()
            dia = max(dia, float(sorted(b1 - b0)[1]) / 20.0)
    hgt = (hi[1] - P[:, 1]) / 20.0
    mid = np.abs((P[:, wa] - (lo[wa] + hi[wa]) / 2.0)) <= 0.2 * (hi[wa] - lo[wa])
    top_mid = np.zeros(nl)
    top_all = np.zeros(nl)
    np.maximum.at(top_mid, il[mid & ~is_wheel], hgt[mid & ~is_wheel])
    np.maximum.at(top_all, il[~is_wheel], hgt[~is_wheel])
    e = max(1, int(round(0.04 * nl)))
    core = top_mid[e:nl - e] if nl > 2 * e + 2 else top_mid
    roof = float(np.percentile(core, 95)) if len(core) else 0.0     # (not a knob or an aerial: the roof)
    q = max(1, int(round(0.12 * nl)))
    ends = sorted([float(np.median(core[:q])), float(np.median(core[-q:]))])
    side = np.zeros((nl, nh), bool)
    side[il, ih] = True
    under = np.zeros((nl, nh), bool)
    for j in range(nl):
        under[j, :max(1, int(np.ceil(top_all[j])))] = True
    plan = np.zeros((nl, nw), bool)
    plan[il, iw] = True
    R = np.array([i.m[:3, :3] for i in insts])
    # at an angle to the grid the model is built on - not to the file's axes: a car drawn turned as a whole
    # has every part "at an angle" to those. The grid: the way most parts stand
    cnt = collections.Counter(np.round(Rk, 2).tobytes() for Rk in R)
    ref = np.frombuffer(cnt.most_common(1)[0][0], dtype=float).reshape(3, 3)
    rel = np.einsum("ji,njk->nik", ref, R)
    off = (np.abs(rel) > 0.03) & (np.abs(rel) < 0.9995)
    tilted = off.reshape(n, -1).any(1)
    pan = np.array(["panel" in tt(i).lower() for i in insts])
    ways = set()
    for i in (x for x, p in zip(insts, pan) if p):
        f = scope.flat(i.part)
        b0, b1 = f.bbox()
        ax = int(np.argmin(b1 - b0))                               # a panel's thin way is the way its skin looks
        d = i.m[:3, :3][:, ax]
        d = d * (1.0 if d[int(np.argmax(np.abs(d)))] > 0 else -1.0)
        ways.add(tuple(np.round(d * 3.0).astype(int).tolist()))
    # the room over each wheel: from the tyre's top up to the lowest thing above it (a wheel arch, a wing),
    # in studs - over the middle of the tyre's footprint, where an arch is highest
    gaps, each = [], []
    body = ~is_wheel
    for i in tyres:
        f = scope.flat(i.part)
        if f is None or not len(f.tris):
            continue
        c = np.asarray(f.tris, float).reshape(-1, 3) @ i.m[:3, :3].T + i.m[:3, 3]
        t_lo, t_hi = c.min(0), c.max(0)
        half = 0.25 * (t_hi[la] - t_lo[la])
        mid_l = (t_lo[la] + t_hi[la]) / 2.0
        sel = body & (np.abs(P[:, la] - mid_l) <= half) & (P[:, wa] >= t_lo[wa] + 2.0) & (P[:, wa] <= t_hi[wa] - 2.0) \
            & (P[:, 1] < t_lo[1] + 1.0)
        row = dict(tyre=id_of.get(id(i), "?"))
        if sel.any():
            g = float(t_lo[1] - P[sel, 1].max()) / 20.0
            gaps.append(g)
            row["studs_over_it"] = round(g, 2)
            k_ = int(own[np.where(sel)[0][int(np.argmax(P[sel, 1]))]])
            row["lowest_over_it"] = id_of.get(id(insts[k_]), "?")
        else:
            row["nothing_over_it"] = True
        each.append(row)
    out = dict(parts=n, long_studs=round(float(L), 1), wide_studs=round(float(W), 1), high_studs=round(float(H), 1),
               wheel_studs=round(dia, 1),
               over_the_wheels=round(float(np.median(gaps)), 2) if gaps else None, over_each_wheel=each,
               axis_long=int(la), from_ldu=round(float(lo[la]), 1), ground_y=round(float(hi[1]), 1),
               roof_studs=round(roof, 1),
               as_high_as_the_roof=round(float(np.mean(core >= 0.85 * roof)) if len(core) else 0.0, 3),
               lower_end_in_wheels=round(ends[0] / dia, 2) if dia > 0 else None,
               higher_end_in_wheels=round(ends[1] / dia, 2) if dia > 0 else None,
               roof_in_wheels=round(roof / dia, 2) if dia > 0 else None,
               side_filled=round(float((side & under).sum()) / max(int(under.sum()), 1), 3),
               plan_filled=round(float(plan.sum()) / max(plan.size, 1), 3),
               at_an_angle=round(float(tilted.mean()), 3),
               panels=round(float(pan.mean()), 3), panel_ways=len(ways),
               top_line=[round(float(v), 1) for v in top_mid])
    return out
