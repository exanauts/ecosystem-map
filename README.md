# ecosystem-map

An RPG-style A0 poster map of the ExaNauts / MadSuite / MadNLP software
ecosystem: packages are towns, dependencies are roads, domains are regions,
and the wider Julia world (JuMP, JuliaSmoothOptimizers, JuliaGPU, ...) lies
across the sea, shown as banners on the towns that build on it.

## How it works

| File | Written by | Purpose |
|---|---|---|
| `data/ecosystem.yaml` | hand | Sources to crawl, regions, kingdoms, and how each package is drawn |
| `data/inventory.json` | `tools/crawl.py` | Every Julia package found in the sources, with repo metadata and deps |
| `tools/check.py` | | Lists crawled packages that `ecosystem.yaml` does not curate yet |
| `tools/render.py` | | Lays out and draws the poster: `build/map.svg`, `map.pdf`, `map.png`, `layout.json` |
| `tools/crossings.py` | | The layout search: town positions with few road crossings |
| `tools/roads.py` | | The road model: grows the network, checks the promise |
| `tools/metrics.py` | | Measures of the drawn roads, printed on every render |
| `fonts/` | | IM FELL English and Cinzel Decorative (SIL OFL); install them before rendering |

```sh
pip install -r requirements.txt
python tools/crawl.py      # needs the gh CLI, logged in or with GH_TOKEN
python tools/check.py      # exit 1 if a new package needs a region
cp fonts/*.ttf ~/.fonts/ && fc-cache -f   # once
python tools/render.py     # A0 poster in build/
```

## Roads

The map keeps one promise: **you can travel from town A to town B along the
roads, always onward and never doubling back at a junction, exactly when A
depends on B.** No road passes through a town it does not serve, so a route
never suggests a dependency that is not there.

`tools/render.py` and `tools/roads.py` get there in four steps:

1. **Only direct dependencies.** A dependency that another route already
   implies is left out (A needs B, B needs C: no road from A to C). A hard
   dependency is only dropped for a route of hard ones.
2. **One sharing rule.** A stretch of road may carry several dependencies
   when every town that can reach the stretch depends on every town it leads
   to. So roads to one town join on the way, a town's roads to several places
   leave as one road and fork later, an optional dependency rides a road and
   leaves it as a footpath for the last leg, and towns that share
   dependencies share a trunk. A road widens with what it carries (three or
   more make a cobbled King's road), and a fork in open country has a signpost.
3. **Roads are grown, not laid.** Every dependency is a traveller, routed
   again and again over the land: a road it may share is cheap to walk on, one
   it may not share is dear to walk beside (the more so the closer and the more
   parallel) and cheap to cross squarely. Where two roads must cross they do so
   on a bridge.
4. **The promise is checked.** The drawn network is walked from every town
   and compared with the dependency data; a false or missing route stops the
   render.

Optional dependencies (weak deps, extensions) are dotted footpaths. Outside
ecosystems are not reached by road: a town flies the banner of each one it
builds on (hollow when optional), and the harbor of that ecosystem flies the
same colour. A landmark such as Mount Doom of Enzyme is on land and keeps its
road.

The land is made for the roads after the layout: hills and woods in each
region's character fill the open fields, the land is low along the straight
lines between towns that depend on each other, a ridge rises between roads
that may not share, and rivers run from the high ground to the sea. Roads are
routed over it on a 2.5 mm grid (A*), keep off the sea and out of other towns'
icons and labels, and are drawn as walked, smoothed. Mountains, hills and
trees are drawn from the same relief. The render prints how organic the
result is (`tools/metrics.py`): road length with a parallel neighbour,
ruler-straight length, detours and the longest single road.
See [docs/roads-design.md](docs/roads-design.md) for the reasoning.

Why it is done this way, what was tried and which knobs to turn is in
[docs/roads-design.md](docs/roads-design.md).

## Layout

Where the towns stand decides how many bridges are needed, so the layout is
searched for (`tools/crossings.py`) on the roads' straight-line skeleton:

- every assignment of regions to the six anchor slots is annealed side by
  side in one numpy batch, the weaker ones dropped in rounds;
- the best six are annealed again from eight starts each, with the towns'
  footprints (icon, label and note) growing to full size. Moves shift one
  town or swap two towns of a region. The cost counts crossings, roads through
  a town's footprint, overlapping labels, towns outside their region or
  subregion, roads leaving a town in nearly the same direction, and length;
- the search only sees straight lines, so the best `--tries` layouts
  (default 12) are routed for real, and the one with the fewest bridges is
  drawn.

Subregions are kept together and on the outer side of their region, so each
reaches the coast or a border and none is an enclave.

The whole run takes about four minutes. `--iters` and `--tries` set the
effort, and `--layout build/layout.json` redraws with the positions of an
earlier run without searching.
The render pins Python's hash seed, so the same data always gives the same
map. It ends by printing the number of bridges, footpath crossings and roads
through a town they do not serve (which should be 0).

To fix a town or region in place, give it `at: [x, y]` (millimetres from the
top-left corner) in `ecosystem.yaml`; `build/layout.json` has the current
positions to copy from.

To add a package from outside the orgs, list its repo under `sources.repos`.
To add a package to the map, give it a `region` and `kind` under `packages`.
To group towns inside a region, declare the group under `subregions` and give
each member `sub: <name>`; the group is kept together and outlined.

The scheduled regeneration workflow is next.

## Variant maps

A config in `data/maps/` can `extends: ../ecosystem.yaml` and add sources,
regions or packages. Repos the crawler cannot read (private ones) go under
`sources.manual` with their deps copied from `Project.toml`; they are drawn
without an activity glow.

```sh
python tools/render.py --config data/maps/hpc4ei.yaml --out build/hpc4ei
```
