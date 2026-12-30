<h1><a href="https://yuezhouhu.github.io/projects/brickcad/"><img src="docs/assets/readme/hero.webp" alt="brickcad: the LEGO CAD built for AI agents. The name in yellow LEGO bricks flies apart into the UC Berkeley campus, built from 2,658,209 LEGO pieces." width="100%"></a></h1>

<p align="center">
  <a href="https://yuezhouhu.github.io/projects/brickcad/">Website</a> ·
  <a href="https://yuezhouhu.github.io/projects/brickcad/#films">Films</a> ·
  <a href="https://github.com/yuezhouhu/brickcad-examples">Demos</a> ·
  <a href="#get-started">Get started</a> ·
  <a href="#from-a-request-to-a-model">Models</a> ·
  <a href="#eight-themes-distilled-into-skills">Themes</a> ·
  <a href="#results">Results</a> ·
  <a href="docs/reference/capabilities.md">Reference</a>
</p>

**brickcad is an open-source CAD for LEGO® models that AI agents can work in.** Describe what you want, and an agent
designs it from real parts, checks that it holds together, and gives you the instructions to build it.

Language models know a lot about LEGO, but they have no hands. They can't feel a stud click, or notice that a gear has
nothing to mesh with. brickcad gives them that feedback. An agent places a part and is told what it joined, what it ran
into, and whether two hands could put it there. It runs as an MCP server, so it works with Claude Code, Codex and any
other agent that speaks MCP.

- **Build at any size.** The same tools made a 176-part windmill for a desk and the campus above.
- **Make things that move.** brickcad reads gears, worms, racks, linkages, strings and train tracks from the parts
  themselves, then turns them to find out what stops them.
- **Design in a theme's style.** Eight skills, drawn from the parts lists of 2,710 official sets, teach an agent how LEGO
  builds City, Technic, Star Wars and five other themes.
- **Hand over something you can build.** Every model comes with step-by-step instructions, a parts list for BrickLink,
  and a plain LDraw file.

## Get started

Paste this to Claude Code or Codex:

```text
Clone github.com/yuezhouhu/brickcad and set it up for this project.
Then design me a windmill with a hand crank.
```

Or set it up yourself. You need Python 3.12 or later, git, curl and unzip, on macOS or Linux. On Linux,
add OpenGL for the pictures, and a C++ compiler if the machine is ARM: `apt install libegl1 libgl1 libgl1-mesa-dri g++`.

```sh
git clone https://github.com/yuezhouhu/brickcad
cd brickcad
scripts/bootstrap.sh                                   # part libraries, about 780 MB
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -e .
.venv/bin/brickcad setup --target ~/my-models --apply  # for Codex add --client codex
```

Then start your agent in `~/my-models` and ask for something. `setup` registers the MCP server there and links nine
skills, one for brickcad itself and one for each theme. Leave out `--apply` to see what it would write.

No uv, no display, several agents at once, a Codex project that is not trusted yet: [setup in full](docs/reference/setup.md).

## From a request to a model

> Design me a windmill for my desk. Turn the handle at the back and the four sails turn, about three turns of the handle
> to one of the sails. The mill should look like a small house, with a door, windows and a pointed roof. 18 to 25 cm tall,
> 200 parts at most.

<img src="docs/assets/readme/windmill.webp" alt="The windmill at five stages of its building: base plate and door frame, walls, gears, sails, finished." width="100%">

| Parts | Height | Time | Tool calls | Cost |
|---|---|---|---|---|
| 176 | 21.8 cm | 24 minutes | 30 | $5.05 |

Claude Opus 5.5 designed it. An 8-tooth gear drives a 24-tooth one, so three turns of the handle make one turn of the
sails, and every part is in a colour LEGO has made it in. The request is translated from Chinese; the file is
[here](docs/assets/models/windmill.mpd).

The models below also came from one request each. They took between 27 minutes and two hours, and cost $7 to $15 at API
prices. On the [website](https://yuezhouhu.github.io/projects/brickcad/#requests) you can read each request, turn the model
round, watch it go together and download it. More models are in [brickcad-examples](https://github.com/yuezhouhu/brickcad-examples), each with its request
and design notes, in Chinese.

<a href="https://yuezhouhu.github.io/projects/brickcad/#requests"><img src="docs/assets/readme/wall.webp" alt="Eleven models: two supercars, a corner bookshop, a Technic off-roader, a space fighter, a tree house, a bouquet, a pagoda, a castle, a ramen shop and a winter cabin." width="100%"></a>

## Five places

To find out how far this goes, we had agents build five real places. Together they come to 4,022,014 pieces. The buildings
are furnished inside, and the streets have people in them.

<table>
<tr><td colspan="2"><a href="https://yuezhouhu.github.io/projects/brickcad/#berkeley"><img src="docs/assets/readme/berkeley.webp" alt="UC Berkeley in LEGO bricks" width="100%"></a><br><b>UC Berkeley</b> · 2,658,209 pieces, 1:42<br>Laid out from lidar and map data, with 8,395 minifigures. In real bricks it would cover 10.8 by 13.6 metres. No two pieces collide.</td></tr>
<tr><td width="50%"><a href="https://yuezhouhu.github.io/projects/brickcad/#times-square"><img src="docs/assets/img/times-square-still.webp" alt="Times Square in LEGO bricks" width="100%"></a><br><b>Times Square</b> · 511,014 pieces, 1:48<br>42nd to 44th Street a few evenings before New Year, with 4,871 minifigures.</td>
<td width="50%"><a href="https://yuezhouhu.github.io/projects/brickcad/#dumbo"><img src="docs/assets/img/dumbo-still.webp" alt="DUMBO, Brooklyn in LEGO bricks" width="100%"></a><br><b>DUMBO, Brooklyn</b> · 425,258 pieces, 1:48<br>6.9 metres long. Every floor is furnished, up to the clock tower.</td></tr>
<tr><td><a href="https://yuezhouhu.github.io/projects/brickcad/#high-line"><img src="docs/assets/img/high-line-still.webp" alt="The High Line in LEGO bricks" width="100%"></a><br><b>The High Line</b> · 302,369 pieces, 1:48<br>The park on the old railway, and a hotel with 336 guest rooms.</td>
<td><a href="https://yuezhouhu.github.io/projects/brickcad/#cinema-paradiso"><img src="docs/assets/img/cinema-paradiso-still.webp" alt="Cinema Paradiso in LEGO bricks" width="100%"></a><br><b>Cinema Paradiso</b> · 125,164 pieces, 1:42<br>The square in Sicily where the film was shot. Every roof lifts off.</td></tr>
</table>

Each place has a short [film](https://yuezhouhu.github.io/projects/brickcad/#films). The models are in
[brickcad-examples](https://github.com/yuezhouhu/brickcad-examples): [UC Berkeley](https://github.com/yuezhouhu/brickcad-examples/tree/main/uc-berkeley) (zipped),
[Times Square](https://github.com/yuezhouhu/brickcad-examples/tree/main/times-square), [DUMBO](https://github.com/yuezhouhu/brickcad-examples/tree/main/dumbo),
[the High Line](https://github.com/yuezhouhu/brickcad-examples/tree/main/high-line) and
[Cinema Paradiso](https://github.com/yuezhouhu/brickcad-examples/tree/main/cinema-paradiso). They are big files, and we have only opened them in
brickcad.

## How an agent builds

Every part goes in through a tool call, and the reply says what the part joined or what it ran into. An agent can also ask
about the model before it decides what to do next:

| The question | The tool | The answer |
|---|---|---|
| Where can this gear go? | `seats` | one place, on the shaft, and it can slide 64 LDU along it |
| What happens if I turn this handle? | `travel` | the deck opens to 89.5°; "the worm p28 holds it wherever it is left" |
| Does the train get round? | `ride` | 400 studs, clear of everything |
| Can two hands put it together? | `assembly_check` | "it can be built in the order as given" |
| Will it hold? | `sturdiness` | "a poke tips it over: 0.94 N at its top" |
| Was this part ever made in orange? | `colours` | in 85 sets |
| Is it finished? | `review` | everything wrong or doubtful about the model, in one list |

`brickcad mcp` starts the server, with 137 tools in all. The [capabilities](docs/reference/capabilities.md) page covers each
area in detail:

- **Parts and joints.** The LDraw library (more than 24,000 parts), with studs, axles, pins, bars, clips, hinges and ball
  joints. `seats` finds every way a part can join the model without running into anything.
- **Mechanisms.** Gears, racks, worms, differentials, linear actuators, linkages, belts, strings and trains on track, read
  from the joints and the gear teeth.
- **Structure.** Collisions, balance, how hard each joint is loaded, what a poke knocks loose.
- **Looks.** Style measured against official sets of the same theme, roofs, streets, minifigures, stickers, mosaics.
- **Teams.** Several agents can build one scene at the same time: one draws the plots, the others take a building each,
  and one brings them together.
- **Output.** LDraw files for BrickLink Studio, LDCad or LeoCAD, HTML and PDF instructions with a LEGO-style manual cover showing the piece count (procedural or bundled CC0 photo backgrounds, a background tinted from the model's colours, or your own photo as backdrop or built-model scene), print-ready set box / gusseted paper-bag artwork (CMYK vector-text PDF, dieline PDF and SVG, 3-D preview, tiled A4 sheets), repeatable custom text/graphic overlays (`CUSTOM_TEXT`/`CUSTOM_GRAPHIC`, with bundled `artistic`/`formal`/`playful` fonts), CMYK print PDFs of the manual, and a one-call `make_package()` ZIP with every file
  (title, custom logo, intended age and set number from the model's design properties), BrickLink wanted lists, sticker
  sheets at true size.

There is a Python API too:

```python
from brickcad.session import Session

s = Session.new("tower")
base = s.add("3001", color=4)                  # a red 2 x 4 brick
top = s.attach("3001", onto=[base], color=14)  # a yellow one, where it fits
s.check()
# {'parts': 2, 'joints': 8, 'n_collisions': 0, 'pieces': 1, 'ok': True, …}
```

## Eight themes, distilled into skills

Each LEGO theme has its own habits. We measured them on the parts lists of 2,710 official sets (1.17 million parts) and on
official models, part by part, and wrote them up as eight skills. Name a theme in your request and the agent reads its
skill before it places the first brick.

<img src="docs/assets/readme/themes.webp" alt="Eight models, one for each theme an agent has a skill for: a City fire station, a modular bookshop, a Technic off-roader, a Speed Champions car, Sather Tower, a bouquet, a starfighter and a freight train." width="100%">

| Skill | Official sets | Something it knows |
|---|---|---|
| [City](skills/lego-city/SKILL.md) | 825 | Cars are six studs wide, buildings stay open at the back, and only 1.5% of the parts are printed. The rest is stickers. |
| [Modular Buildings](skills/lego-modular-buildings/SKILL.md) | 22 | A pin hole nine studs from the front and nine from the back locks each building to the next. |
| [Technic](skills/lego-technic/SKILL.md) | 578 | Friction pins hold the frame, smooth pins go only where something turns: 1,380 and 15 in the Bugatti Chiron. |
| [Speed Champions](skills/lego-speed-champions/SKILL.md) | 102 | Eight studs wide since 2020, six before that. Bricks are 2% of the parts. |
| [Architecture](skills/lego-architecture/SKILL.md) | 66 | A single landmark is about 1:400 to 1:600, a skyline 1:2,000. |
| [Botanicals](skills/lego-botanicals/SKILL.md) | 52 | Flowers are life size, and petals are mudguards, steering wheels and shoulder armour. |
| [Star Wars](skills/lego-star-wars/SKILL.md) | 903 | Grey, black and white make up 71% of the parts. Plates and wedges hide a Technic core. |
| [Trains](skills/lego-trains/SKILL.md) | 186 | Two short bogies to a carriage, axles three studs apart, three studs between bases. |

Every technique in the skills was built and checked in brickcad first, and none of them copies an official model. An agent
can also hold its own work against the sets: `describe_model` compares it on 14 measures. An agent asked for a fire station
found its first version inside the official range on 9 of them, fixed what was off and got to 13.

To see whether the skills help, we gave the same eight requests to agents with and without them. With the skills, the
models used more of each theme's typical parts in all eight cases. They came closer to the official sets in four cases and
moved further away in one, Botanicals. [The full comparison](docs/reference/measurements.md#the-theme-skills).

## Working alongside the agent

<img src="docs/assets/img/studio.webp" alt="brickcad studio: a ramen shop on a wooden desk, with its building steps, parts list and tools." width="100%">

```sh
.venv/bin/brickcad studio model.mpd
```

The studio opens a model in your browser. You can move a part, turn it, recolour it or take it out, play the building back,
and set the mechanism going. If an agent is working on the model you take turns, and it sees what you changed.

## Results

A CAD that says a part fits has to be right about it. We run brickcad over the official sets in the LDraw Official Model
Repository and count how often it agrees with LEGO's designers.

| What we measured | Result |
|---|---|
| Official models that open, save and open again with nothing lost | 1,802 of 1,802 |
| Parts taken out of a set whose official place is among the places brickcad offers | 97.5% (in the first 20: 88%) |
| Parts nudged out of place on purpose that get caught | 99.1% |
| Gear meshes in official sets that turn when asked to | 97.4% of 2,321 |

[All the measurements](docs/reference/measurements.md), with the misses.

## What it can't do yet

- **Strength is an estimate.** Friction, worn bricks and big loads are approximated. A model can pass every check and still
  need a firmer joint once it is on your table.
- **Whole sections are harder than single parts.** On twelve sets we never tuned on, brickcad offered the official place for
  98.8% of single parts, but for only 6 of 13 whole submodels.
- **No Windows yet.** We have tested it on macOS with Apple silicon and on Ubuntu 24.04.

## Development

```sh
uv pip install --python .venv/bin/python -e '.[dev]'
.venv/bin/python -m pytest tests
```

The website is plain HTML in [`docs/`](docs/index.html), with no build step. `python scripts/site_models.py` writes its 3D
models from the model files.

## Acknowledgements

Special thanks to [**Congruo Guan**](https://github.com/congruoguan-cmd) and
[**Sam Hilkey**](https://github.com/samhilkey), who contributed many valuable test cases and a great deal of user feedback
throughout development.

Thanks to [**Kunjun Li**](https://github.com/StargazerX0) and [**Hengyu Fu**](https://github.com/hengyuf), who generously
supported the project with tokens.

## Licences

brickcad's code is [MIT](LICENSE). Two sets of data in it are not: `src/brickcad/data/part_features.json` and the files in
`src/brickcad/overlay/` adapt or add to the LDCad Shadow Library, and are CC BY-SA 4.0 like the library
([details](src/brickcad/data/LICENSE.md)). The models in brickcad-examples are CC BY 4.0.

brickcad stands on other people's work:

- [LDraw.org](https://www.ldraw.org) Parts Library: CC BY 4.0 and CCAL 2.0. The Official Model Repository: CCAL or CC BY, per file.
- LDCad Shadow Library (the connection data) by Roland Melkert and contributors: CC BY-SA 4.0.
- Part, colour and set tables from [Rebrickable](https://rebrickable.com); the colour names from BrickLink's public colour guide.
- The studio and the website: three.js, three-mesh-bvh and three-gpu-pathtracer, MIT. HDRI rooms and the oak texture from
  Poly Haven, CC0. Inter and JetBrains Mono, SIL OFL.
- Streets and buildings of the five places: © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors, ODbL;
  NYC Open Data; USGS lidar.

Community models used in tests (Datsville) are CC BY-SA 4.0.

LEGO® is a trademark of the LEGO Group, which does not sponsor, authorise or endorse this project.
Star Wars is a trademark of Lucasfilm Ltd.

docs-only smoke test
