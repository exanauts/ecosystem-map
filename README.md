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

```sh
pip install -r requirements.txt
python tools/crawl.py      # needs the gh CLI, logged in or with GH_TOKEN
python tools/check.py      # exit 1 if a new package needs a region
```

To add a package from outside the orgs, list its repo under `sources.repos`.
To add a package to the map, give it a `region` and `kind` under `packages`.

Rendering to SVG/PDF and the scheduled regeneration workflow are next.
