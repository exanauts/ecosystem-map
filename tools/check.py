#!/usr/bin/env python3
"""Compare data/inventory.json with data/ecosystem.yaml.

Prints crawled packages with no curation entry, curated packages that the
crawl no longer finds, and external deps that match no kingdom. Exits 1 when
there is anything uncurated, so CI can open a PR asking for curation.
"""
import json, sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from crawl import load_config

cfg_path = sys.argv[1] if len(sys.argv) > 1 else "data/ecosystem.yaml"
inv_path = sys.argv[2] if len(sys.argv) > 2 else "data/inventory.json"
cfg = load_config(cfg_path)
inv = json.load(open(inv_path))
inv.update({n: dict(repo=m["repo"], deps=m.get("deps", []), pushed="2100-01-01")
            for n, m in cfg.get("sources", {}).get("manual", {}).items()})
cur = cfg["packages"]
regions = set(cfg["regions"])
known_ext = {m for k in cfg["kingdoms"].values() for m in k["match"]} | set(cfg.get("aliases", {}))
STDLIB = {"LinearAlgebra", "SparseArrays", "Printf", "DelimitedFiles", "TOML", "LazyArtifacts", "Libdl",
          "Random", "Dates", "Logging", "Test", "Artifacts", "Pkg", "Profile", "FileWatching", "SHA",
          "Distributed", "Statistics", "Serialization", "InteractiveUtils", "Markdown", "UUIDs",
          "Base64", "Sockets", "Mmap", "SharedArrays", "Unicode", "REPL", "Downloads", "Tar",
          "SuiteSparse", "LibGit2", "NetworkOptions", "CRC32c"}
IGNORE = STDLIB | set(cfg.get("ignore_deps", []))

new = sorted(set(inv) - set(cur))
gone = sorted(set(cur) - set(inv))
bad = sorted(n for n, c in cur.items() if not c.get("hidden") and c.get("region") not in regions)
ext = Counter(d for n, p in inv.items() if not cur.get(n, {}).get("hidden")
              for d in p["deps"] if d not in inv and d not in known_ext and d not in IGNORE)

import datetime
days = cfg.get("status_rules", {}).get("dormant_after_days", 365)
today = datetime.date.today()
stale = sorted(n for n, c in cur.items() if n in inv and not c.get("hidden") and "status" not in c
               and (today - datetime.date.fromisoformat(inv[n]["pushed"])).days > days)

for title, items in [("Now dormant: hide, or mark ruins/legacy", stale), ("Uncurated packages", new), ("Curated but not found", gone), ("Bad region", bad)]:
    if items:
        print(f"## {title}\n" + "\n".join(f"- {i} ({inv[i]['repo']})" if i in inv else f"- {i}" for i in items) + "\n")
common = [f"{d} ({c})" for d, c in ext.most_common() if c >= 3]
if common:
    print("## Frequent external deps with no kingdom\n" + ", ".join(common) + "\n")
sys.exit(1 if new or bad else 0)
