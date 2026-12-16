# ecosystem-map

An RPG-style A0 poster map of the ExaNauts / MadSuite / MadNLP software
ecosystem: packages are towns, dependencies are roads, domains are regions,
and the wider Julia world (JuMP, JuliaSmoothOptimizers, JuliaGPU, ...) sits at
the edges as foreign kingdoms.

## How it works

| File | Written by | Purpose |
|---|---|---|
| `data/ecosystem.yaml` | hand | Sources to crawl, regions, kingdoms, and how each package is drawn |
| `data/inventory.json` | `tools/crawl.py` | Every Julia package found in the sources, with repo metadata and deps |
| `tools/check.py` | | Lists crawled packages that `ecosystem.yaml` does not curate yet |
| `tools/render.py` | | Lays out and draws the poster: `build/map.svg`, `map.pdf`, `map.png`, `layout.json` |
| `fonts/` | | IM FELL English and Cinzel Decorative (SIL OFL); install them before rendering |

```sh
pip install -r requirements.txt
python tools/crawl.py      # needs the gh CLI, logged in or with GH_TOKEN
python tools/check.py      # exit 1 if a new package needs a region
cp fonts/*.ttf ~/.fonts/ && fc-cache -f   # once
python tools/render.py     # A0 poster in build/
```

The layout minimizes road crossings in two levels (`tools/crossings.py`): an
exact search over which slot each region and outside ecosystem gets, then
simulated annealing over town positions (crossings, label overlap, territory,
road length, subregion cohesion) from a few force-layout seeds, then a small
nudge that pulls apart town labels still touching. `--iters 0 --no-slots`
skips it. The render pins Python's hash seed, so the same data always gives
the same map.
The render prints how many road crossings were drawn. To fix a town or region in place, give it `at: [x, y]` (millimetres
from the top-left corner) in `ecosystem.yaml`; `build/layout.json` has the
current positions to copy from.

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
