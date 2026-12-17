#!/usr/bin/env python3
"""Render data/ecosystem.yaml + data/inventory.json into an A0 poster.

    python tools/render.py [--out build] [--png-dpi 40]

Writes build/map.svg, build/map.pdf, build/map.png and build/layout.json.
Units are millimetres throughout. Layout is a deterministic force simulation;
pin any package or region with `at: [x, y]` in ecosystem.yaml.
"""
import argparse, base64, datetime, heapq, io, itertools, json, math, os, random, sys

from html import escape
from pathlib import Path

import networkx as nx
import numpy as np
import yaml
from shapely.geometry import MultiPoint, Point, Polygon, MultiPolygon, LineString
from shapely.ops import nearest_points, unary_union, voronoi_diagram

# Set iteration order feeds the layout optimizer; pin the hash seed so a map
# renders identically on every run and machine.
if os.environ.get("PYTHONHASHSEED") is None:
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)

SIZES = {"A0": (1189, 841), "A1": (841, 594)}
INK, INK2 = "#3b2a1a", "#6b4f33"
TERRAIN = {  # fill, glyph
    "grassland": ("#d3d9a2", "grass"), "mountains": ("#cdbb98", "mountain"),
    "volcanic": ("#cfa58b", "volcano"), "coast": ("#bdd3b5", "grass"),
    "desert": ("#e8d6a2", "dune"), "forest": ("#a8c18c", "tree"),
}
DEFAULT_REGION_AT = {"modeling": (310, 330), "solvers": (600, 330), "linalg": (900, 320),
                     "power": (830, 570), "bench": (340, 620), "frontier": (585, 640)}
DEFAULT_KINGDOM_AT = {"jump": (66, 330), "jso": (150, 95), "gpu": (1123, 300),
                      "classic": (1040, 95), "enzyme": (66, 560), "mpi": (1123, 560)}
# activity heat 0..5: cold hearth to roaring fire
HEAT = ["#9aa3a8", "#f1e08a", "#f3c04f", "#ef9433", "#e2622a", "#c02a26"]
BOUNDS_X = lambda W: (140, W - 140)   # town anchors stay this far from the edges,
BOUNDS_Y = lambda H: (200, H - 135)   # so the land never needs clipping
TIER_SIZE = {1: 42, 2: 30, 3: 21, 4: 16}
TIER_FONT = {1: 17, 2: 12.5, 3: 9, 4: 7.5}
icon_h = lambda p: TIER_SIZE[p["tier"]] * (1.45 if p["kind"] == "wizard" else .8)   # how far an icon rises above its anchor
KIND_NAMES = {"citadel": "Capital: a core package", "castle": "Solver", "town": "Package",
              "village": "Small package", "forge": "Linear solver / kernels", "mine": "Hardware backend: a mine",
              "port": "File format or language gateway", "arena": "Benchmark set", "bridge": "Interface to another ecosystem",
              "tower": "Tool or research add-on"}


STATS = {}
PICK = 2.0   # what a crossing counts for, over its cost in the search, when the layouts to route are chosen:
#              the search trades crossings against blemishes that the router or the label placement can still mend
FONT_FILES = {"deco": "CinzelDecorative-Bold.ttf", "sc": "IMFeENsc28P.ttf", "it": "IMFeENit28P.ttf", "": "IMFeENrm28P.ttf"}
_fonts = {}


def measure(s, size, cls="", spacing=0.0):
    """Width in mm of text `s` at font-size `size` (mm), from the real font metrics."""
    from PIL import ImageFont
    f = FONT_FILES.get(cls, FONT_FILES[""])
    if f not in _fonts:
        _fonts[f] = ImageFont.truetype(str(Path(__file__).resolve().parent.parent / "fonts" / f), 200)
    return _fonts[f].getlength(s) * size / 200 + spacing * len(s)


# ───────────────────────────── data ─────────────────────────────

def manual_packages(cfg):
    """Packages entered by hand under `sources.manual` (repos the crawler cannot read)."""
    out = {}
    for name, m in cfg.get("sources", {}).get("manual", {}).items():
        out[name] = dict(name=name, repo=m["repo"], url=f"https://github.com/{m['repo']}",
                         description=m.get("description", ""), stars=m.get("stars", 0),
                         pushed=m.get("pushed", datetime.date.today().isoformat()), archived=False, fork=False,
                         subdir="", version=None, deps=m.get("deps", []), weakdeps=[], activity=m.get("activity"))
    return out


def load(cfg_path, inv_path):
    sys.path.insert(0, str(Path(__file__).parent))
    from crawl import load_config
    cfg = load_config(cfg_path)
    inv = json.load(open(inv_path))
    inv.update(manual_packages(cfg))
    rules = cfg.get("status_rules", {})
    today = datetime.date.today()
    pk = {}
    for name, c in cfg["packages"].items():
        if c.get("hidden") or name not in inv:
            continue
        p = inv[name]
        age = (today - datetime.date.fromisoformat(p["pushed"])).days
        status = c.get("status") or ("ruins" if p["archived"] or age > rules.get("ruins_after_days", 1095)
                                     else "dormant" if age > rules.get("dormant_after_days", 365) else "active")
        s = p["stars"]
        tier = 1 if s >= 150 else 2 if s >= 40 else 3 if s >= 5 else 4
        if p.get("subdir") and p["repo"].split("/")[-1].removesuffix(".jl") != name:
            tier = max(tier, 3)   # a monorepo's sub-package doesn't inherit the repo's stars
        tier = c.get("tier") or tier
        pk[name] = dict(name=name, label=c.get("label", name), region=c["region"], sub=c.get("sub"), kind=c.get("kind", "town"),
                        tier=tier, status=status, note=c.get("note") or p["description"], at=c.get("at"),
                        repo=p["repo"], url=p.get("url", f"https://github.com/{p['repo']}") +
                        (f"/tree/HEAD/{p['subdir']}" if p.get("subdir") else ""), per_day=(p.get("activity") or {}).get("per_day", 0.0),
                        heat=None if p.get("activity") is None else sum(p["activity"]["per_day"] >= t
                                 for t in cfg.get("activity", {}).get("levels", [0.05, 0.2, 0.5, 1, 2])))
    alias = cfg.get("aliases", {})
    km = {m: k for k, d in cfg["kingdoms"].items() for m in d["match"]}
    landmarks = {k for k, d in cfg["kingdoms"].items() if d.get("landmark")}
    full = nx.DiGraph()
    full.add_nodes_from(pk)
    weak = set()
    for n in pk:
        strong = {alias.get(d, d) for d in inv[n]["deps"]}
        banners = {}
        for d in inv[n]["deps"] + inv[n]["weakdeps"]:
            d = alias.get(d, d)
            if d in km and km[d] not in landmarks:
                # an outside ecosystem is not a road but a banner the town flies
                banners[km[d]] = banners.get(km[d], True) and d not in strong
                continue
            d = "K:" + km[d] if d in km else d
            if (d in pk or d.startswith("K:")) and d != n and not full.has_edge(n, d):
                full.add_edge(n, d)
                if d not in strong and not (d.startswith("K:") and any(km.get(x) == d[2:] for x in strong)):
                    weak.add((n, d))
        pk[n]["banners"] = [(k, banners[k]) for k in cfg["kingdoms"] if k in banners]   # (kingdom, optional?)
    if not nx.is_directed_acyclic_graph(full):
        full.remove_edges_from(nx.find_cycle(full))
    full.graph["weak"] = weak
    g = reduce_deps(full, weak)
    g.graph["weak"] = weak & set(g.edges())
    return cfg, pk, g, full


def reduce_deps(full, weak):
    """The roads to draw: every direct dependency that a longer route does not
    already imply. A hard dependency is implied only by a route of hard
    dependencies; an optional one (a weak dep or extension) by any route."""
    hard = nx.DiGraph((a, b) for a, b in full.edges() if (a, b) not in weak)
    hard.add_nodes_from(full)
    reach = {id(h): {n: nx.descendants(h, n) for n in h} for h in (full, hard)}
    g = nx.DiGraph()
    g.add_nodes_from(full)
    for a, b in full.edges():
        h = full if (a, b) in weak else hard
        if not any(b in reach[id(h)][c] for c in h.successors(a) if c != b):
            g.add_edge(a, b)
    return g


# ───────────────────────────── layout ─────────────────────────────

def display_label(p):
    if p["kind"] == "wizard":
        return p["label"]
    return p["label"] + {"ruins": " (ruins)", "legacy": " (legacy)"}.get(p["status"], "")


def label_w(p):
    return measure(display_label(p), TIER_FONT[p["tier"]], "sc")


def note_lines(p):
    lines = wrap(p["note"], 40)
    if len(lines) > 2:
        lines = lines[:2]
        lines[1] = lines[1].rstrip(".,;:") + "…"
    return lines


def note_w(p):
    return max((measure(l, 4.1, "it") for l in note_lines(p)), default=0)


def footprints(cfg, pk, names, rat, W, H):
    """Footprint box around each town (icon above the anchor, label and note
    below) as (top, bot, half-width), plus the fixed things towns must keep off:
    region names and poster furniture, as rows of (x, y, top, bot, half-width)."""
    top, bot, hw = [], [], []
    for n in names:
        p = pk[n]; sz, f = TIER_SIZE[p["tier"]], TIER_FONT[p["tier"]]
        top.append(icon_h(p) + 4); bot.append(f + 17)
        hw.append(max(sz * 0.75, label_w(p) / 2, note_w(p) / 2) + 9)
    obstacles = [(x, y, 16, 14, measure(cfg["regions"][r]["label"].upper(), 13, "deco", 2.5) / 2 + 8) for r, (x, y) in rat.items()]
    lx, ly, rx, ry = W - 182, H - 136, 245, 180   # the bay around the legend (furniture_shapes), as three steps
    for y0, y1, f in ((ly - ry, ly - .6 * ry, .8), (ly - .6 * ry, ly - .3 * ry, .954), (ly - .3 * ry, H, 1.)):
        obstacles.append(((lx - f * rx + W) / 2, (y0 + y1) / 2, (y1 - y0) / 2, (y1 - y0) / 2, (W - lx + f * rx) / 2))
    obstacles.append((80, H - 95, 70, 70, 70))   # compass
    return np.array(top), np.array(bot), np.array(hw), np.array(obstacles, float)


def layouts(cfg, pk, g, full, W, H, iters=12000, slots=True, keep=12):
    """Lay out the towns for the roads in g: few crossings, no road through a
    town. First which region takes which slot (every assignment, annealed side
    by side with small footprints, the weaker ones dropped in rounds), then the
    best few from several starts with footprints growing to full size.
    Returns the `keep` best layouts, best first, each as
    (positions of towns and crossroads, region slots, kingdom slots)."""
    import crossings as cx
    # roads that several towns share become one trunk on the map; in the search, where roads are straight
    # lines, a crossroads stands in for each such trunk
    g = cx.crossroads(g, full)
    sk = cx.Skeleton(pk, g, full)
    rng = np.random.default_rng(cfg.get("layout_seed", 1))
    rslots = {r: tuple(c.get("at") or DEFAULT_REGION_AT.get(r, (W / 2, H / 2))) for r, c in cfg["regions"].items()}
    kslots = {k: tuple(c.get("at") or DEFAULT_KINGDOM_AT.get(k, (W / 2, 40))) for k, c in cfg["kingdoms"].items()}
    users = {}   # outside ecosystem -> {region: towns that use it}; a landmark pulls hardest, a road leads there
    for n, p in pk.items():
        for k, w in [(k, 1) for k, _ in p["banners"]] + [(b[2:], 8) for b in g.successors(n) if b.startswith("K:")]:
            users.setdefault(k, {})[p["region"]] = users.get(k, {}).get(p["region"], 0) + w
    pinned_k = [k for k, c in cfg["kingdoms"].items() if c.get("at")]
    free = [r for r in sk.regions if not cfg["regions"][r].get("at")] if slots else []
    centre = np.array([W / 2, H / 2])
    cands = []
    for perm in itertools.permutations([rslots[r] for r in free]):
        rpos = dict(rslots, **dict(zip(free, perm)))
        kpos = cx.kingdom_slots(rpos, kslots, users, pinned_k)
        # a landmark's road ends on its headland, some way in from its slot at the poster's edge
        kat = {k: tuple(np.array(p) + 80 * (centre - p) / np.linalg.norm(centre - p)) for k, p in kpos.items()}
        cands.append((rpos, kpos, kat))
    fixed = {sk.idx[n]: p["at"] for n, p in pk.items() if p["at"]}
    bounds = (BOUNDS_X(W), BOUNDS_Y(H))
    k = len(sk.cross)   # a crossroads is a signpost: a small footprint and no label

    def boxes(rpos):
        top, bot, hw, obstacles = footprints(cfg, pk, sk.names, rpos, W, H)
        return np.append(top, [14.] * k), np.append(bot, [5.] * k), np.append(hw, [9.] * k), obstacles

    def run(cs, its, T0, T1, size, start=None):
        anchors = np.array([[c[0][r] for r in sk.regions] for c in cs], float)
        kats = np.array([[c[2][x] for x in sk.kings] for c in cs], float).reshape(len(cs), len(sk.kings), 2)
        b = [boxes(c[0]) for c in cs]
        return cx.arrange(sk, anchors, kats, b[0][:3] + (np.array([x[3] for x in b]),), bounds, rng, its, fixed, start, T0, T1, size)

    Y = None   # successive halving: anneal every arrangement a little, keep the best fraction, anneal those further
    for part, its, size in ((5, iters // 8, (.3, .3)), (4, iters // 4, (.3, .3)), (6, iters // 2, (.3, .45))):
        if len(cands) <= 6:
            break
        Y, cost, cross = run(cands, its, 2.0 if Y is None else 1.0, .3, size, Y)
        order = np.argsort(cost, kind="stable")[:max(len(cands) // part, 6)]
        print(f"arrangements: {len(cands)} tried, crossings {cross.min()}..{cross.max()}, kept {len(order)} with {cross[order].min()}..{cross[order].max()}")
        cands, Y = [cands[i] for i in order], Y[order]
    reps = 48 // len(cands)   # the survivors from several starts each, footprints growing to full size
    starts = [c for c in cands for _ in range(reps)]
    Y, cost, cross = run(starts, 2 * iters, .8, .04, (.45, 1.), None if Y is None else np.repeat(Y, reps, 0))
    order = np.argsort(cost + PICK * cross, kind="stable")[:keep]
    print(f"layout: crossings {cross.min()}..{cross.max()} over {len(starts)} starts, kept {len(order)} with {sorted(cross[order].tolist())}")
    out = []
    for j in order:
        rpos, kpos, kat = starts[j]
        X = cx.declutter(Y[j], boxes(rpos), bounds, fixed=list(fixed))
        out.append(({n: (float(X[i, 0]), float(X[i, 1])) for n, i in sk.idx.items() if i < sk.m}, rpos, kpos))
    return out


def roughen(geom, rng, amp=5.0, step=2.5):
    def ring(coords):
        ls = LineString(coords)
        n = max(int(ls.length / step), 12)
        pts = [ls.interpolate(i / n, normalized=True) for i in range(n)]
        ph = rng.uniform(0, 2 * np.pi, 6)
        out = []
        for i, p in enumerate(pts):
            t = 2 * np.pi * i / n
            q = pts[(i + 1) % n]
            nx_, ny_ = q.y - p.y, -(q.x - p.x)
            L = math.hypot(nx_, ny_) or 1
            off = sum(math.sin(f * t * (ls.length / 300) * 6 + ph[k]) / f for k, f in enumerate([1, 2.3, 4.1, 7.7, 13.3, 23.1]))
            off += rng.normal(0, 0.25)
            out.append((p.x + amp * off * nx_ / L * 0.6, p.y + amp * off * ny_ / L * 0.6))
        return out
    polys = geom.geoms if isinstance(geom, MultiPolygon) else [geom]
    res = [Polygon(ring(p.exterior.coords), [ring(h.coords) for h in p.interiors]).buffer(0) for p in polys]
    return unary_union(res)


def path_d(geom):
    polys = geom.geoms if hasattr(geom, "geoms") else [geom]
    out = []
    for p in polys:
        if p.is_empty or not hasattr(p, "exterior"):
            continue
        for r in [p.exterior, *p.interiors]:
            c = list(r.coords)
            out.append("M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in c) + "Z")
    return " ".join(out)


def ellipse(cx, cy, rx, ry):
    from shapely import affinity
    return affinity.scale(Point(cx, cy).buffer(1, 64), rx, ry)


def furniture_shapes(cfg, W, H):
    """Rounded keep-out shapes for everything drawn on the sea."""
    tw = max(measure(cfg["title"], 25, "deco") + 80, 300) / 2
    kat = {k: tuple(c.get("at") or DEFAULT_KINGDOM_AT.get(k, (W / 2, 40))) for k, c in cfg["kingdoms"].items()}
    return ([Point(p).buffer(55) for p in kat.values()]
            + [ellipse(W - 182, H - 136, 245, 180),          # legend
               Point(80, H - 95).buffer(70),                 # compass
               ellipse(W / 2, 78, tw + 45, 82)])             # title


def place_region_names(cfg, pk, pos, rat, regions):
    """Slide each region's name (and blurb) to the free spot nearest its anchor,
    inside its own territory and clear of towns and their notes."""
    foot = []
    for n, (x, y) in pos.items():
        p = pk[n]; sz = TIER_SIZE[p["tier"]]; hw = max(label_w(p), note_w(p), sz) / 2 + 3
        foot.append(Polygon([(x - hw, y - max(sz, icon_h(p)) - 4), (x + hw, y - max(sz, icon_h(p)) - 4), (x + hw, y + TIER_FONT[p["tier"]] + 16), (x - hw, y + TIER_FONT[p["tier"]] + 16)]))
    towns = unary_union(foot)
    names = Polygon()
    out = {}
    for r, (x0, y0) in sorted(rat.items()):
        c = cfg["regions"][r]
        hw = max(measure(c["label"].upper(), 13, "deco", 2.5), measure(c.get("blurb", ""), 7, "it")) / 2 + 3
        inside = regions[r].buffer(-4)
        box = lambda x, y: Polygon([(x - hw, y - 11), (x + hw, y - 11), (x + hw, y + 12), (x - hw, y + 12)])
        best = None
        for dx in np.arange(-200, 201, 8):
            for dy in np.arange(-150, 151, 6):
                b = box(x0 + dx, y0 + dy)
                cost = (4 * b.intersection(towns).area + 6 * b.difference(inside).area + 20 * b.intersection(names).area
                        + 0.01 * (dx * dx + dy * dy))
                if best is None or cost < best[0]:
                    best = (cost, x0 + dx, y0 + dy)
        out[r] = (float(best[1]), float(best[2]))
        names = names.union(box(*out[r]).buffer(25))   # names keep clear of each other
    return out


def land(cfg, pk, pos, rat, W, H, rng, extra=()):
    blobs, pts, lab = [Point(p).buffer(34) for p in extra], [], []
    for n, (x, y) in pos.items():
        r = TIER_SIZE[pk[n]["tier"]]
        blobs.append(Point(x, y).buffer(r + 38).union(
            Polygon([(x - label_w(pk[n]) / 2 - 20, y - r - 10), (x + label_w(pk[n]) / 2 + 20, y - r - 10),
                     (x + label_w(pk[n]) / 2 + 20, y + r + 38), (x - label_w(pk[n]) / 2 - 20, y + r + 38)])))
        pts.append((x, y)); lab.append(pk[n]["region"])
    for r, (x, y) in rat.items():
        blobs.append(Point(x, y).buffer(85))
        for a in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            pts.append((x + 60 * math.cos(a), y + 60 * math.sin(a))); lab.append(r)
    cont = unary_union(blobs)
    while cont.geom_type == "MultiPolygon":   # one land: a far-flung town gets an isthmus to the nearest shore
        parts = sorted(cont.geoms, key=lambda q: -q.area)
        cont = unary_union([cont, LineString(nearest_points(parts[0], parts[1])).buffer(30)])
    cont = cont.buffer(30).buffer(-25)
    frame = Polygon([(25, 25), (W - 25, 25), (W - 25, H - 25), (25, H - 25)])
    # carve rounded bays around the poster furniture *before* roughening, so the
    # coast curves around them instead of being cut straight
    cont = cont.difference(unary_union(furniture_shapes(cfg, W, H)))
    cont = cont.intersection(frame.buffer(-70).buffer(40))   # rounded safety margin, rarely touched
    cont = max(getattr(cont, "geoms", [cont]), key=lambda g: g.area) if cont.geom_type == "MultiPolygon" else cont
    cont = cont.buffer(12).buffer(-12)
    # a landmark kingdom (a volcano) is not reached by sea: it gets its own
    # headland on the coast nearest its slot, and no region claims it
    wastes = {}
    for k, c in cfg["kingdoms"].items():
        if not c.get("landmark"):
            continue
        kx, ky = c.get("at") or DEFAULT_KINGDOM_AT.get(k, (W / 2, 40))
        d = np.array([W / 2 - kx, H / 2 - ky]); d /= np.linalg.norm(d)
        p = np.array([kx, ky], float)
        while Point(*p).distance(cont) > 28:
            p += 2 * d
        wastes[k] = (float(p[0]), float(p[1]))
        cont = unary_union([cont, Point(*p).buffer(44)]).buffer(18).buffer(-18)
    cont = roughen(cont, rng, amp=9, step=3)
    cont = cont.intersection(frame.buffer(-4))
    cont = max(getattr(cont, "geoms", [cont]), key=lambda g: g.area) if cont.geom_type == "MultiPolygon" else cont
    cont = Polygon(cont.exterior)   # no inland lakes
    vor = voronoi_diagram(MultiPoint(pts), envelope=frame.buffer(200))
    cells = {r: [] for r in rat}
    for cell in vor.geoms:
        for i, p in enumerate(pts):
            if cell.contains(Point(p)):
                cells[lab[i]].append(cell)
                break
    regions = {r: unary_union(c).intersection(cont) for r, c in cells.items()}
    foot = [Point(x, y).buffer(TIER_SIZE[pk[n]["tier"]] + 6).union(Polygon([(x - label_w(pk[n]) / 2 - 4, y), (x + label_w(pk[n]) / 2 + 4, y),
         (x + label_w(pk[n]) / 2 + 4, y + 16), (x - label_w(pk[n]) / 2 - 4, y + 16)])) for n, (x, y) in pos.items()]
    ash = {k: convex_cell(Point(p).buffer(36), foot, cont) for k, p in wastes.items()}
    if ash:
        regions = {r: g.difference(unary_union(list(ash.values()))) for r, g in regions.items()}
    return cont, regions, wastes, ash


RELIEF = {  # region terrain: hill height, share of woods, size of hills and dales (mm)
    "mountains": (1.0, .08, 85), "volcanic": (.9, .04, 70), "forest": (.45, .75, 110),
    "grassland": (.42, .12, 130), "coast": (.35, .22, 120), "desert": (.5, 0., 100)}


def relief(cfg, g, full, where, regions, cont, foot, W, H, rng, step=2.5):
    """The lie of the land over the road grid, made after the layout around the
    straight-line skeleton of the roads: hills and woods in the character of
    each region fill the open fields, the land is low along the skeleton, and a
    ridge rises between roads that may not share. Rivers run from the highest
    ground to the sea. Returns (height, woods, river cells, river lines), the
    first three as flat arrays over the grid of roads.Network."""
    import shapely, roads
    from scipy.ndimage import gaussian_filter
    nx_, ny_ = int(W / step) + 2, int(H / step) + 2
    gx, gy = (a.ravel() for a in np.meshgrid(np.arange(nx_) * step, np.arange(ny_) * step))
    height, woods = np.zeros(nx_ * ny_), np.zeros(nx_ * ny_)
    for r, geom in sorted(regions.items()):
        amp, wood, size = RELIEF[cfg["regions"][r]["terrain"]]
        inside = shapely.contains_xy(geom, gx, gy)
        hills = np.clip((roads._noise(ny_, nx_, rng, size / step).ravel() - .38) / .3, 0, 1)
        trees = np.clip((roads._noise(ny_, nx_, rng, 70 / step).ravel() - (1 - wood)) / max(wood, .05), 0, 1) if wood else 0
        height[inside] = amp * hills[inside]
        woods[inside] = (trees * np.ones_like(height))[inside]
    smooth = lambda a, mm: gaussian_filter(a.reshape(ny_, nx_), mm / step).ravel()
    height, woods = smooth(height, 6), smooth(woods, 4)
    # the skeleton: low land along it, a ridge between roads that may not share
    edges = [(a, b) for a, b in g.edges() if a in where and b in where]
    fw = full.graph.get("weak", set())
    dany = {n: nx.descendants(full, n) for n in full}
    ok = lambda e, f: (e[1] == f[1] or f[1] in dany.get(e[0], ())) and (e[1] == f[1] or e[1] in dany.get(f[0], ())) and e[0] != f[1] and f[0] != e[1]
    D = np.empty((len(edges), len(gx)), np.float32)
    for k, (a, b) in enumerate(edges):
        (ax, ay), (bx, by) = where[a], where[b]
        dx, dy = bx - ax, by - ay
        t = np.clip(((gx - ax) * dx + (gy - ay) * dy) / max(dx * dx + dy * dy, 1e-9), 0, 1)
        D[k] = np.hypot(ax + t * dx - gx, ay + t * dy - gy)
    near = D.argmin(0)
    d1 = D[near, np.arange(len(gx))]
    height *= .35 + .65 * np.clip((d1 - 10) / 45, 0, 1)
    ridge = np.zeros(len(gx))
    for k, e in enumerate(edges):
        cells = np.where(near == k)[0]
        rivals = [j for j, f in enumerate(edges) if j != k and not ok(e, f) and not set(e) & set(f)]
        if not len(cells) or not rivals:
            continue
        d2 = D[rivals][:, cells].min(0)
        ridge[cells] = np.exp(-((d2 - d1[cells]) / 7) ** 2) * np.clip(1 - d1[cells] / 40, 0, 1)
    height = np.maximum(height, .75 * smooth(ridge, 3))
    land = shapely.contains_xy(cont.buffer(-2), gx, gy)
    height[~land], woods[~land] = 0, 0
    # rivers: from the highest ground, down the dales, to the sea
    blocked = np.zeros(len(gx), bool)
    for f in foot:
        blocked[f] = True
    for p in where.values():
        blocked |= np.hypot(gx - p[0], gy - p[1]) < 22
    wander = roads._noise(ny_, nx_, rng, 14 / step).ravel()   # rivers wind
    cost = (1 + 8 * height + 14 * wander + 40 * smooth(blocked.astype(float), 4)).tolist()
    river = np.zeros(len(gx), bool)
    lines, sources = [], []
    from scipy.ndimage import distance_transform_edt
    inland = distance_transform_edt(land.reshape(ny_, nx_)).ravel() * step   # mm to the sea
    order = np.argsort(-height * np.clip((inland - 60) / 120, 0, 1))
    for c in order[:4000]:
        if blocked[c] or not land[c] or any(math.hypot(gx[c] - x, gy[c] - y) < 260 for x, y in sources):
            continue
        sources.append((gx[c], gy[c]))
        if len(sources) == 3:
            break
    for sx, sy in sources:
        src = int(round(sy / step)) * nx_ + int(round(sx / step))
        dist, came, heap = {src: 0.0}, {}, [(0.0, src)]
        end = None
        while heap:
            dc, c = heapq.heappop(heap)
            if dc > dist.get(c, math.inf):
                continue
            if not land[c] or river[c]:   # the sea, or another river
                end = c
                break
            for dd, w in ((1, 1), (-1, 1), (nx_, 1), (-nx_, 1), (nx_ + 1, 1.41), (nx_ - 1, 1.41), (-nx_ + 1, 1.41), (-nx_ - 1, 1.41)):
                v = c + dd
                if 0 <= v < len(gx):
                    nd = dc + w * .5 * (cost[c] + cost[v])
                    if nd < dist.get(v, math.inf):
                        dist[v] = nd; came[v] = c
                        heapq.heappush(heap, (nd, v))
        if end is None:
            continue
        path = [end]
        while path[-1] != src:
            path.append(came[path[-1]])
        path = path[::-1]
        if len(path) * step < (120 if not land[end] else 50):   # a brook, not a river
            continue
        pts = np.array([(gx[c], gy[c]) for c in path], float)
        from scipy.ndimage import gaussian_filter1d
        pts = np.stack([gaussian_filter1d(pts[:, j], 2.5, mode="nearest") for j in range(2)], 1)
        lines.append(pts)
        for c in path:
            river[c] = True
    river = smooth(river.astype(float), 1.5) > .15
    return height, woods, river, lines


# ───────────────────────────── textures ─────────────────────────────

def noise(h, w, rng, octaves=6):
    out = np.zeros((h, w))
    for o in range(octaves):
        s = 2 ** (o + 2)
        g = rng.random((s + 1, s + 1))
        ys, xs = np.linspace(0, s, h), np.linspace(0, s, w)
        y0, x0 = ys.astype(int).clip(0, s - 1), xs.astype(int).clip(0, s - 1)
        fy, fx = (ys - y0)[:, None], (xs - x0)[None, :]
        fy, fx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)
        a = g[y0][:, x0] * (1 - fx) + g[y0][:, x0 + 1] * fx
        b = g[y0 + 1][:, x0] * (1 - fx) + g[y0 + 1][:, x0 + 1] * fx
        out += (a * (1 - fy) + b * fy) / 2 ** o
    return (out - out.min()) / (out.max() - out.min())


def png_b64(rgba):
    import zlib, struct
    h, w, _ = rgba.shape
    raw = b"".join(b"\x00" + rgba[y].tobytes() for y in range(h))
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)) + \
        chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode()


def textures(W, H, rng, scale=1.0):
    w, h = int(W * scale), int(H * scale)
    n = noise(h, w, rng) * 0.7 + noise(h, w, rng, 3) * 0.3
    yy, xx = np.mgrid[0:h, 0:w]
    edge = np.minimum.reduce([xx, yy, w - 1 - xx, h - 1 - yy]) / (min(w, h) * 0.18)
    vig = np.clip(1 - edge, 0, 1) ** 1.6
    base = np.array([243, 228, 193]); dark = np.array([196, 160, 110])
    t = np.clip(0.35 * n + 0.65 * vig * (0.6 + 0.4 * n), 0, 1)[..., None]
    rgb = base * (1 - t) + dark * t
    bg = np.dstack([rgb, np.full((h, w), 255)]).astype(np.uint8)
    grain = noise(h, w, rng, 7)
    a = (np.clip(grain - 0.45, 0, 1) * 90 + vig * 70).astype(np.uint8)
    ov = np.dstack([np.full((h, w), 110), np.full((h, w), 80), np.full((h, w), 45), a]).astype(np.uint8)
    return png_b64(bg), png_b64(ov)


# ───────────────────────────── glyphs ─────────────────────────────

def glyph(kind, x, y, s, rng):
    """Terrain decoration centred at (x, y), size s."""
    c = INK2
    if kind == "mountain":
        h = s * rng.uniform(0.8, 1.2)
        return (f'<path d="M{x - s:.1f},{y:.1f} L{x - s * .15:.1f},{y - h:.1f} L{x + s:.1f},{y:.1f}" fill="#e2d3b0" stroke="{c}" stroke-width=".6"/>'
                f'<path d="M{x - s * .15:.1f},{y - h:.1f} L{x + s * .1:.1f},{y - h * .45:.1f} L{x - s * .05:.1f},{y - h * .3:.1f} L{x + s * .2:.1f},{y:.1f}" fill="none" stroke="{c}" stroke-width=".4"/>'
                f'<path d="M{x - s * .15:.1f},{y - h:.1f} L{x + s:.1f},{y:.1f} L{x + s * .2:.1f},{y:.1f}Z" fill="{c}" opacity=".18"/>')
    if kind == "volcano":
        h = s * 0.9
        return (f'<path d="M{x - s:.1f},{y:.1f} L{x - s * .25:.1f},{y - h:.1f} L{x + s * .25:.1f},{y - h:.1f} L{x + s:.1f},{y:.1f}" fill="#d9b99a" stroke="{c}" stroke-width=".6"/>'
                f'<path d="M{x - s * .25:.1f},{y - h:.1f} Q{x:.1f},{y - h * .7:.1f} {x + s * .25:.1f},{y - h:.1f}" fill="#b5442c" stroke="{c}" stroke-width=".4"/>'
                f'<path d="M{x:.1f},{y - h - 1:.1f} q{-s * .3:.1f},{-s * .3:.1f} 0,{-s * .55:.1f} q{s * .3:.1f},{-s * .25:.1f} 0,{-s * .5:.1f}" fill="none" stroke="#8a7a6a" stroke-width=".5" opacity=".7"/>')
    if kind == "hill":   # a low, rounded hill
        return (f'<path d="M{x - s:.1f},{y:.1f} Q{x - s * .45:.1f},{y - s * .9:.1f} {x + s * .1:.1f},{y - s * .62:.1f} Q{x + s * .7:.1f},{y - s * .4:.1f} {x + s:.1f},{y:.1f}" '
                f'fill="#e4dcb4" stroke="{c}" stroke-width=".5" stroke-linecap="round"/>'
                f'<path d="M{x + s * .1:.1f},{y - s * .62:.1f} Q{x + s * .55:.1f},{y - s * .35:.1f} {x + s * .6:.1f},{y:.1f} L{x + s:.1f},{y:.1f} Q{x + s * .7:.1f},{y - s * .4:.1f} {x + s * .1:.1f},{y - s * .62:.1f}Z" fill="{c}" opacity=".15"/>')
    if kind == "tree":
        return (f'<path d="M{x:.1f},{y:.1f} v{-s * .4:.1f}" stroke="{c}" stroke-width=".5"/>'
                f'<path d="M{x - s * .45:.1f},{y - s * .35:.1f} L{x:.1f},{y - s * 1.3:.1f} L{x + s * .45:.1f},{y - s * .35:.1f}Z" fill="#7f9c62" stroke="{c}" stroke-width=".45"/>')
    if kind == "dune":
        return f'<path d="M{x - s:.1f},{y:.1f} Q{x - s * .2:.1f},{y - s * .5:.1f} {x + s * .4:.1f},{y - s * .1:.1f} T{x + s:.1f},{y:.1f}" fill="none" stroke="{c}" stroke-width=".5" opacity=".8"/>'
    if kind == "grass":
        return "".join(f'<path d="M{x + dx:.1f},{y:.1f} q{dx * .3:.1f},{-s * .3:.1f} {dx * .6 + .3:.1f},{-s * .6:.1f}" fill="none" stroke="#6c7f45" stroke-width=".45"/>'
                       for dx in (-s * .35, 0, s * .35))
    if kind == "pool":
        return (f'<ellipse cx="{x:.1f}" cy="{y:.1f}" rx="{s * 1.3:.1f}" ry="{s * .45:.1f}" fill="#9cb9b6" stroke="#5c7f86" stroke-width=".4" opacity=".85"/>'
                f'<path d="M{x - s * .6:.1f},{y - s * .05:.1f} h{s * .5:.1f} M{x + s * .1:.1f},{y + s * .15:.1f} h{s * .6:.1f}" stroke="#eef3ee" stroke-width=".35"/>')
    if kind == "reeds":
        return (f'<path d="M{x - s * .9:.1f},{y:.1f} h{s * 1.8:.1f}" stroke="#5c7f86" stroke-width=".4" opacity=".7"/>'
                + "".join(f'<path d="M{x + dx:.1f},{y:.1f} q{dx * .15:.1f},{-s * .5:.1f} {dx * .35:.1f},{-s * h:.1f}" fill="none" stroke="#5f6b3c" stroke-width=".45"/>'
                          for dx, h in ((-s * .5, .7), (-s * .2, 1.0), (s * .1, .85), (s * .4, .65)))
                + f'<ellipse cx="{x - s * .2 + s * .0:.1f}" cy="{y - s * .95:.1f}" rx=".45" ry="{s * .14:.1f}" fill="#6b4f33"/>')
    if kind == "wave":
        return f'<path d="M{x - s:.1f},{y:.1f} q{s * .25:.1f},{-s * .35:.1f} {s * .5:.1f},0 t{s * .5:.1f},0 t{s * .5:.1f},0" fill="none" stroke="#5c7f86" stroke-width=".5" opacity=".6"/>'
    return ""


def icon(kind, x, y, s, status):
    """Settlement icon; (x, y) is the centre of its base line, s its width."""
    ruined = status == "ruins"
    wall = "#cfc4ad" if ruined else "#efe2c2"
    roof = "#8d8577" if ruined else "#a2412b"
    st = f'stroke="{INK}" stroke-width="{max(s / 40, .45):.2f}" stroke-linejoin="round"'
    u = s / 10
    def rect(x0, y0, w, h, fill=wall):
        return f'<rect x="{x0:.2f}" y="{y0:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{fill}" {st}/>'
    def crenel(x0, y0, w, n=3):
        if ruined:
            return f'<path d="M{x0:.2f},{y0:.2f} l{w * .3:.2f},{-u * .6:.2f} l{w * .2:.2f},{u * .9:.2f} l{w * .25:.2f},{-u * .4:.2f}" fill="none" {st}/>'
        cw = w / (2 * n - 1)
        return "".join(rect(x0 + i * 2 * cw, y0 - u * .7, cw, u * .7) for i in range(n))
    def roof_tri(x0, y0, w, h):
        if ruined:
            return ""
        return f'<path d="M{x0:.2f},{y0:.2f} L{x0 + w / 2:.2f},{y0 - h:.2f} L{x0 + w:.2f},{y0:.2f}Z" fill="{roof}" {st}/>'
    def flag(x0, y0, h, col="#a2412b"):
        if ruined:
            return ""
        return (f'<path d="M{x0:.2f},{y0:.2f} v{-h:.2f}" {st} fill="none"/>'
                f'<path d="M{x0:.2f},{y0 - h:.2f} l{u * 2:.2f},{u * .6:.2f} l{-u * 2:.2f},{u * .6:.2f}Z" fill="{col}" {st}/>')
    def house(x0, w, h, ry=0):
        return rect(x0, y - h - ry, w, h) + roof_tri(x0 - u * .2, y - h - ry, w + u * .4, h * .7) + \
            f'<rect x="{x0 + w * .4:.2f}" y="{y - h * .45 - ry:.2f}" width="{w * .2:.2f}" height="{h * .45:.2f}" fill="{INK}" opacity=".6"/>'
    o = []
    if kind == "citadel":
        o += [rect(x - 3.5 * u, y - 5 * u, 7 * u, 5 * u), crenel(x - 3.5 * u, y - 5 * u, 7 * u, 4),
              rect(x - 5 * u, y - 7 * u, 2 * u, 7 * u), roof_tri(x - 5.3 * u, y - 7 * u, 2.6 * u, 2.4 * u),
              rect(x + 3 * u, y - 7 * u, 2 * u, 7 * u), roof_tri(x + 2.7 * u, y - 7 * u, 2.6 * u, 2.4 * u),
              rect(x - 1.2 * u, y - 9 * u, 2.4 * u, 4 * u), roof_tri(x - 1.6 * u, y - 9 * u, 3.2 * u, 3 * u),
              flag(x, y - 12 * u, 2.5 * u, "#c9a227"),
              f'<path d="M{x - u:.2f},{y:.2f} v{-1.8 * u:.2f} a{u:.2f},{u:.2f} 0 0 1 {2 * u:.2f},0 v{1.8 * u:.2f}" fill="{INK}" opacity=".7"/>']
    elif kind == "castle":
        o += [rect(x - 3.5 * u, y - 4.5 * u, 7 * u, 4.5 * u), crenel(x - 3.5 * u, y - 4.5 * u, 7 * u, 4),
              rect(x - 5 * u, y - 6.5 * u, 2.2 * u, 6.5 * u), crenel(x - 5 * u, y - 6.5 * u, 2.2 * u, 2),
              rect(x + 2.8 * u, y - 6.5 * u, 2.2 * u, 6.5 * u), crenel(x + 2.8 * u, y - 6.5 * u, 2.2 * u, 2),
              flag(x + 3.9 * u, y - 7.2 * u, 2.4 * u),
              f'<path d="M{x - u:.2f},{y:.2f} v{-1.6 * u:.2f} a{u:.2f},{u:.2f} 0 0 1 {2 * u:.2f},0 v{1.6 * u:.2f}" fill="{INK}" opacity=".7"/>']
        if ruined:
            o += [f'<path d="M{x - 2 * u:.2f},{y - 3.5 * u:.2f} l{u:.2f},{u * 1.2:.2f} l{-u * .5:.2f},{u:.2f}" fill="none" {st}/>',
                  f'<path d="M{x + 4.6 * u:.2f},{y:.2f} l{u:.2f},{-u * .5:.2f} l{u * .8:.2f},{u * .5:.2f}Z" fill="{wall}" {st}/>']
    elif kind == "town":
        o += [house(x - 4.5 * u, 3 * u, 3 * u), house(x - 1.2 * u, 3 * u, 4.5 * u), house(x + 2 * u, 2.6 * u, 2.6 * u),
              rect(x - .2 * u, y - 7.5 * u, 1.2 * u, 3 * u), roof_tri(x - .5 * u, y - 7.5 * u, 1.8 * u, 2 * u)]
    elif kind == "village":
        o += [house(x - 3.5 * u, 3.2 * u, 3 * u), house(x + .3 * u, 3 * u, 2.6 * u)]
    elif kind == "forge":
        o += [rect(x - 4 * u, y - 4 * u, 8 * u, 4 * u), roof_tri(x - 4.4 * u, y - 4 * u, 8.8 * u, 2.4 * u),
              rect(x + 1.5 * u, y - 8 * u, 1.6 * u, 4 * u, "#8d6e55"),
              f'<path d="M{x + 2.3 * u:.2f},{y - 8.3 * u:.2f} q{-u:.2f},{-u:.2f} 0,{-2 * u:.2f} q{u:.2f},{-u:.2f} {-.4 * u:.2f},{-2 * u:.2f}" fill="none" stroke="#7a6a5a" stroke-width="{u * .5:.2f}" opacity=".6"/>',
              f'<rect x="{x - 2.5 * u:.2f}" y="{y - 2.6 * u:.2f}" width="{2.4 * u:.2f}" height="{2.6 * u:.2f}" fill="#e0712c" {st}/>']
    elif kind == "mine":  # a hardware backend: a mine driven into the hillside
        o += [f'<path d="M{x - 5.5 * u:.2f},{y:.2f} Q{x - 4.6 * u:.2f},{y - 4.6 * u:.2f} {x - 1.2 * u:.2f},{y - 6.4 * u:.2f} '
              f'Q{x + 1.6 * u:.2f},{y - 7.4 * u:.2f} {x + 3.6 * u:.2f},{y - 5 * u:.2f} Q{x + 5.4 * u:.2f},{y - 2.6 * u:.2f} {x + 5.8 * u:.2f},{y:.2f}Z" fill="#b3a58c" {st}/>',
              f'<path d="M{x - 3.6 * u:.2f},{y - 3.4 * u:.2f} l{.9 * u:.2f},{-.4 * u:.2f} M{x + 2.6 * u:.2f},{y - 4.6 * u:.2f} l{1 * u:.2f},{.5 * u:.2f} '
              f'M{x - .8 * u:.2f},{y - 5.6 * u:.2f} l{1.1 * u:.2f},{-.2 * u:.2f}" stroke="#8f8068" stroke-width="{.3 * u:.2f}"/>',
              f'<path d="M{x - 1.6 * u:.2f},{y:.2f} v{-2.4 * u:.2f} a{1.6 * u:.2f},{1.6 * u:.2f} 0 0 1 {3.2 * u:.2f},0 v{2.4 * u:.2f}Z" fill="#2e231a" {st}/>',
              f'<path d="M{x - 1.9 * u:.2f},{y:.2f} v{-3.2 * u:.2f} h{3.8 * u:.2f} v{3.2 * u:.2f}" fill="none" stroke="#8a5a32" stroke-width="{.55 * u:.2f}"/>',
              f'<path d="M{x - 2.4 * u:.2f},{y - 3.3 * u:.2f} h{4.8 * u:.2f}" stroke="#8a5a32" stroke-width="{.7 * u:.2f}"/>',
              f'<path d="M{x + 1.8 * u:.2f},{y + .2 * u:.2f} L{x + 5.4 * u:.2f},{y + .2 * u:.2f}" stroke="{INK}" stroke-width="{.25 * u:.2f}"/>',
              f'<path d="M{x + 2.6 * u:.2f},{y - .3 * u:.2f} h{2.2 * u:.2f} l{-.3 * u:.2f},{-1.1 * u:.2f} h{-1.6 * u:.2f}Z" fill="#8d5a3a" {st}/>',
              f'<path d="M{x + 2.8 * u:.2f},{y - 1.3 * u:.2f} q{.8 * u:.2f},{-.7 * u:.2f} {1.6 * u:.2f},0" fill="#6b6b70"/>']
    elif kind == "port":
        o += [house(x - 4 * u, 3.2 * u, 3.4 * u), rect(x - .5 * u, y - 7 * u, 1.6 * u, 7 * u),
              f'<circle cx="{x + .3 * u:.2f}" cy="{y - 7.6 * u:.2f}" r="{u * .8:.2f}" fill="#f2c14e" {st}/>',
              f'<path d="M{x + 1.5 * u:.2f},{y - .3 * u:.2f} h{3.5 * u:.2f}" {st}/>',
              f'<path d="M{x + 2 * u:.2f},{y + .6 * u:.2f} h{2.8 * u:.2f} l{-.5 * u:.2f},{.8 * u:.2f} h{-1.8 * u:.2f}Z M{x + 3.4 * u:.2f},{y + .6 * u:.2f} v{-2.4 * u:.2f} l{1.2 * u:.2f},{1.8 * u:.2f}Z" fill="{wall}" {st}/>']
    elif kind == "bridge":
        o += [f'<path d="M{x - 5 * u:.2f},{y:.2f} Q{x:.2f},{y - 4 * u:.2f} {x + 5 * u:.2f},{y:.2f}" fill="none" stroke="{INK}" stroke-width="{u * .9:.2f}"/>',
              f'<path d="M{x - 5 * u:.2f},{y:.2f} Q{x:.2f},{y - 4 * u:.2f} {x + 5 * u:.2f},{y:.2f}" fill="none" stroke="{wall}" stroke-width="{u * .5:.2f}"/>',
              f'<path d="M{x - 3 * u:.2f},{y + .2 * u:.2f} q{1.5 * u:.2f},{-2 * u:.2f} {3 * u:.2f},0 M{x:.2f},{y + .2 * u:.2f} q{1.5 * u:.2f},{-2 * u:.2f} {3 * u:.2f},0" fill="none" {st}/>',
              f'<path d="M{x - 5.5 * u:.2f},{y + 1.2 * u:.2f} q{1.5 * u:.2f},{-.6 * u:.2f} {3 * u:.2f},0 t{3 * u:.2f},0 t{3 * u:.2f},0 t{2 * u:.2f},0" fill="none" stroke="#5c7f86" stroke-width="{u * .3:.2f}"/>']
    elif kind == "wizard":  # one only: the project where it all began, a wizard's tower, its lamp still lit
        blue, gold = "#34507a", "#e8c24a"
        o += [f'<path d="M{x - 4.2 * u:.2f},{y:.2f} q{1 * u:.2f},{-1.4 * u:.2f} {4.2 * u:.2f},{-1.5 * u:.2f} q{3.2 * u:.2f},{.1 * u:.2f} {4.2 * u:.2f},{1.5 * u:.2f}Z" fill="#b3a58c" {st}/>',
              f'<path d="M{x - 2.2 * u:.2f},{y - 1 * u:.2f} L{x - 1.7 * u:.2f},{y - 10.2 * u:.2f} L{x + 1.7 * u:.2f},{y - 10.2 * u:.2f} L{x + 2.2 * u:.2f},{y - 1 * u:.2f}Z" fill="{wall}" {st}/>',
              f'<path d="M{x - 2 * u:.2f},{y - 4 * u:.2f} h{4 * u:.2f} M{x - 1.9 * u:.2f},{y - 7 * u:.2f} h{3.8 * u:.2f}" stroke="{INK}" stroke-width="{.2 * u:.2f}" opacity=".45"/>',
              f'<path d="M{x - .6 * u:.2f},{y - 1 * u:.2f} v{-1.6 * u:.2f} a{.6 * u:.2f},{.6 * u:.2f} 0 0 1 {1.2 * u:.2f},0 v{1.6 * u:.2f}Z" fill="#5a4636" {st}/>',
              f'<circle cx="{x:.2f}" cy="{y - 8.4 * u:.2f}" r="{1.3 * u:.2f}" fill="#f6dd6a" opacity=".45"/>',
              f'<path d="M{x - .5 * u:.2f},{y - 7.8 * u:.2f} v{-.9 * u:.2f} a{.5 * u:.2f},{.5 * u:.2f} 0 0 1 {1 * u:.2f},0 v{.9 * u:.2f}Z" fill="#f6dd6a" {st}/>',
              f'<path d="M{x - .4 * u:.2f},{y - 4.8 * u:.2f} v{-.7 * u:.2f} a{.4 * u:.2f},{.4 * u:.2f} 0 0 1 {.8 * u:.2f},0 v{.7 * u:.2f}Z" fill="#5a4636"/>',
              rect(x - 2.4 * u, y - 10.9 * u, 4.8 * u, .7 * u),
              f'<path d="M{x - 2.7 * u:.2f},{y - 10.9 * u:.2f} Q{x - .6 * u:.2f},{y - 13 * u:.2f} {x - .1 * u:.2f},{y - 17.2 * u:.2f} '
              f'Q{x + .6 * u:.2f},{y - 15.6 * u:.2f} {x + 1.6 * u:.2f},{y - 16.2 * u:.2f} Q{x + .6 * u:.2f},{y - 14.4 * u:.2f} {x + .9 * u:.2f},{y - 13.4 * u:.2f} '
              f'Q{x + 1.6 * u:.2f},{y - 12 * u:.2f} {x + 2.7 * u:.2f},{y - 10.9 * u:.2f}Z" fill="{blue}" {st}/>']
        for sx_, sy_, r_ in ((-.9, -11.8, .32), (.6, -12.6, .26), (-.2, -14.2, .24), (1.3, -11.5, .22)):
            o.append(f'<path d="M{x + sx_ * u:.2f},{y + (sy_ - r_ * 1.6) * u:.2f} l{r_ * .5 * u:.2f},{r_ * 1.1 * u:.2f} l{r_ * 1.1 * u:.2f},{r_ * .5 * u:.2f} '
                     f'l{-r_ * 1.1 * u:.2f},{r_ * .5 * u:.2f} l{-r_ * .5 * u:.2f},{r_ * 1.1 * u:.2f} l{-r_ * .5 * u:.2f},{-r_ * 1.1 * u:.2f} '
                     f'l{-r_ * 1.1 * u:.2f},{-r_ * .5 * u:.2f} l{r_ * 1.1 * u:.2f},{-r_ * .5 * u:.2f}Z" fill="{gold}"/>')
    elif kind == "harbor":  # where sea lanes leave for an outside ecosystem
        o += [f'<path d="M{x - 6 * u:.2f},{y + .9 * u:.2f} q{1.5 * u:.2f},{-.7 * u:.2f} {3 * u:.2f},0 t{3 * u:.2f},0 t{3 * u:.2f},0 t{3 * u:.2f},0" fill="none" stroke="#2f8fa3" stroke-width="{u * .35:.2f}"/>',
              house(x - 5.2 * u, 3.4 * u, 3.4 * u),
              rect(x - 1.6 * u, y - 1.1 * u, 7 * u, .8 * u, "#a07b55")] + \
             [f'<path d="M{x + px * u:.2f},{y - .3 * u:.2f} v{1.4 * u:.2f}" {st}/>' for px in (-1, 1.6, 4.2)] + \
             [f'<path d="M{x + 1 * u:.2f},{y - 2.6 * u:.2f} h{4.6 * u:.2f} l{-.8 * u:.2f},{1.2 * u:.2f} h{-3 * u:.2f}Z" fill="#8d5a3a" {st}/>',
              f'<path d="M{x + 3.3 * u:.2f},{y - 2.6 * u:.2f} v{-5.2 * u:.2f}" {st}/>',
              f'<path d="M{x + 3.5 * u:.2f},{y - 7.6 * u:.2f} q{2.4 * u:.2f},{2 * u:.2f} 0,{4.4 * u:.2f}Z" fill="{wall}" {st}/>',
              f'<path d="M{x + 3.1 * u:.2f},{y - 7.2 * u:.2f} q{-2 * u:.2f},{1.8 * u:.2f} 0,{4 * u:.2f}Z" fill="{wall}" {st}/>',
              f'<path d="M{x + 3.3 * u:.2f},{y - 7.8 * u:.2f} l{1.4 * u:.2f},{.4 * u:.2f} l{-1.4 * u:.2f},{.4 * u:.2f}" fill="#a2412b"/>']
    elif kind == "arena":
        o += [f'<ellipse cx="{x:.2f}" cy="{y - 2 * u:.2f}" rx="{4.5 * u:.2f}" ry="{2.2 * u:.2f}" fill="{wall}" {st}/>',
              f'<ellipse cx="{x:.2f}" cy="{y - 2.6 * u:.2f}" rx="{3 * u:.2f}" ry="{1.2 * u:.2f}" fill="#d9c08e" {st}/>',
              f'<path d="M{x - 4.5 * u:.2f},{y - 2 * u:.2f} v{1.5 * u:.2f} a{4.5 * u:.2f},{2.2 * u:.2f} 0 0 0 {9 * u:.2f},0 v{-1.5 * u:.2f}" fill="{wall}" {st}/>'] + \
             [f'<path d="M{x + dx * u:.2f},{y + .1 * u - abs(dx) * .12 * u:.2f} v{-1.2 * u:.2f}" {st}/>' for dx in (-3, -1.5, 0, 1.5, 3)] + \
             [flag(x - 4.5 * u, y - 2.2 * u, 2.2 * u), flag(x + 4.5 * u, y - 2.2 * u, 2.2 * u)]
    elif kind == "tower":
        o += [f'<path d="M{x - 1.6 * u:.2f},{y:.2f} L{x - 1.2 * u:.2f},{y - 6.5 * u:.2f} H{x + 1.2 * u:.2f} L{x + 1.6 * u:.2f},{y:.2f}Z" fill="{wall}" {st}/>',
              f'<path d="M{x - 1.9 * u:.2f},{y - 6.5 * u:.2f} L{x:.2f},{y - 10 * u:.2f} L{x + 1.9 * u:.2f},{y - 6.5 * u:.2f}Z" fill="#4c5f8c" {st}/>',
              f'<circle cx="{x:.2f}" cy="{y - 10.4 * u:.2f}" r="{.4 * u:.2f}" fill="#f2c14e"/>',
              f'<rect x="{x - .4 * u:.2f}" y="{y - 4.6 * u:.2f}" width="{.8 * u:.2f}" height="{1.2 * u:.2f}" fill="#f2c14e" {st}/>']
    if status == "legacy" and kind != "wizard":
        o.insert(0, f'<ellipse cx="{x:.2f}" cy="{y - 3 * u:.2f}" rx="{6.8 * u:.2f}" ry="{5.4 * u:.2f}" fill="none" stroke="#c9a227" stroke-width="{u * .45:.2f}" stroke-dasharray="{u:.2f} {u * .6:.2f}"/>')
        o.append(f'<path d="M{x - 1.2 * u:.2f},{y - 9.2 * u:.2f} h{2.4 * u:.2f} v{1.4 * u:.2f} q0,{1.4 * u:.2f} {-1.2 * u:.2f},{2 * u:.2f} q{-1.2 * u:.2f},{-.6 * u:.2f} {-1.2 * u:.2f},{-2 * u:.2f}Z" fill="#c9a227" {st}/>')
    if status in ("ruins", "dormant"):
        o.insert(0, f'<g opacity="{.75 if status == "dormant" else 1}">')
        o.append("</g>")
    return "".join(o)


# ───────────────────────────── poster ─────────────────────────────

def font_faces():
    """Embed the fonts so the SVG looks the same in any browser or editor."""
    fam = {"CinzelDecorative-Bold.ttf": ("Cinzel Decorative", "normal", "bold"),
           "IMFeENsc28P.ttf": ("IM FELL English SC", "normal", "normal"),
           "IMFeENit28P.ttf": ("IM FELL English", "italic", "normal"),
           "IMFeENrm28P.ttf": ("IM FELL English", "normal", "normal")}
    d = Path(__file__).resolve().parent.parent / "fonts"
    return "".join(f"@font-face{{font-family:'{n}';font-style:{st};font-weight:{wt};"
                   f"src:url(data:font/ttf;base64,{base64.b64encode((d / f).read_bytes()).decode()}) format('truetype')}}"
                   for f, (n, st, wt) in fam.items())


def text(x, y, s, size, cls="", anchor="middle", extra=""):
    if "halo" in cls.split():
        # cairo ignores paint-order, so draw the halo as its own element underneath
        c = cls.replace("halo", "").strip()
        return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size:.2f}" text-anchor="{anchor}" class="{c}" {extra} '
                f'stroke="#f3e6c4" stroke-width="{max(size * .22, .8):.2f}" stroke-linejoin="round" fill="#f3e6c4">{escape(s)}</text>'
                + text(x, y, s, size, c, anchor, extra))
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size:.2f}" text-anchor="{anchor}" class="{cls}" {extra}>{escape(s)}</text>'


def wrap(s, n):
    words, lines, cur = s.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > n and cur:
            lines.append(cur); cur = w
        else:
            cur = (cur + " " + w).strip()
    return lines + ([cur] if cur else [])


def render(cfg, pk, g, full, pos, rat, W, H, seed=7):
    rng = np.random.default_rng(seed)
    cross = {n: p for n, p in pos.items() if n.startswith("X:")}   # crossroads are laid out with the towns
    pos = {n: p for n, p in pos.items() if n in pk}
    cont, regions, wastes, ash = land(cfg, pk, pos, rat, W, H, rng, cross.values())
    rat = place_region_names(cfg, pk, pos, rat, regions)
    bg, ov = textures(W, H, rng, 1.0)
    kat = {k: tuple(c.get("at") or DEFAULT_KINGDOM_AT.get(k, (W / 2, 40))) for k, c in cfg["kingdoms"].items()}
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{W}mm" height="{H}mm" viewBox="0 0 {W} {H}">',
         "<style>" + font_faces() + """
         text{font-family:'IM FELL English','IM Fell English',serif;fill:#3b2a1a}
         .sc{font-family:'IM FELL English SC','IM Fell English SC',serif}
         .deco{font-family:'Cinzel Decorative',serif;font-weight:bold}
         .it{font-style:italic}
         </style>""",
         f'<image x="0" y="0" width="{W}" height="{H}" preserveAspectRatio="none" xlink:href="data:image/png;base64,{bg}"/>',
         "<defs>" + "".join(f'<radialGradient id="heat{i}"><stop offset="0" stop-color="{c}" stop-opacity="{.95 if i else .7}"/>'
                            f'<stop offset=".55" stop-color="{c}" stop-opacity="{.75 if i else .45}"/>'
                            f'<stop offset="1" stop-color="{c}" stop-opacity="0"/></radialGradient>' for i, c in enumerate(HEAT)) + "</defs>"]
    # sea
    sea = Polygon([(25, 25), (W - 25, 25), (W - 25, H - 25), (25, H - 25)]).difference(cont)
    o.append(f'<path d="{path_d(sea)}" fill="#a9c6c4" opacity=".55" fill-rule="evenodd"/>')
    for i, d in enumerate((4, 9, 15)):
        ring = cont.buffer(d).boundary
        o.append(f'<path d="{path_d(cont.buffer(d))}" fill="none" stroke="#4f6f74" stroke-width="{.5 - i * .12:.2f}" opacity="{.5 - i * .12:.2f}"/>')
    sea_inner = sea.buffer(-22)
    for _ in range(260):
        x, y = rng.uniform(40, W - 40), rng.uniform(40, H - 40)
        if sea_inner.contains(Point(x, y)):
            o.append(glyph("wave", x, y, rng.uniform(3, 5), rng))
    # regions
    for r, geom in regions.items():
        fill, _ = TERRAIN[cfg["regions"][r]["terrain"]]
        o.append(f'<path d="{path_d(geom)}" fill="{fill}" opacity=".78" fill-rule="evenodd"/>')
    for k, geom in ash.items():
        o.append(f'<path d="{path_d(geom)}" fill="#8f8068" opacity=".75" fill-rule="evenodd"/>')
    borders = unary_union([geom.boundary for geom in list(regions.values()) + list(ash.values())]).difference(cont.boundary.buffer(1.5))
    o.append(f'<path d="{path_d_lines(borders)}" fill="none" stroke="#8a3b2a" stroke-width=".9" stroke-dasharray="4 2 1 2" opacity=".65"/>')
    o.append(f'<path d="{path_d(cont)}" fill="none" stroke="{INK}" stroke-width="1.4"/>')
    sub_labels, marshes, label_boxes = [], [], []
    for sname, sc in cfg.get("subregions", {}).items():
        members = [n for n in pos if pk[n]["sub"] == sname]
        if not members:
            continue
        blobs, others = [], []
        for n in pos:
            x, y = pos[n]; p = pk[n]; sz = TIER_SIZE[p["tier"]]
            hw = max(label_w(p), sz) / 2 + 4
            box_ = Polygon([(x - hw, y - sz - 4), (x + hw, y - sz - 4), (x + hw, y + TIER_FONT[p["tier"]] + 8), (x - hw, y + TIER_FONT[p["tier"]] + 8)])
            (blobs if p["sub"] == sname else others).append(box_)
        # a subregion is a convex piece of its region: the region cut by one
        # straight border per neighbouring town, halfway between that town and
        # the members' hull. It runs out to the region's coast and borders
        # wherever no other town is in the way, so it is never an enclave.
        reg = regions[sc["region"]]
        rx, ry = rat[sc["region"]]
        rw = measure(cfg["regions"][sc["region"]]["label"].upper(), 13, "deco", 2.5) / 2
        name_box = Polygon([(rx - rw, ry - 14), (rx + rw, ry - 14), (rx + rw, ry + 11), (rx - rw, ry + 11)])
        area = convex_cell(unary_union(blobs), [b_ for b_, n in zip(others, [n for n in pos if pk[n]["sub"] != sname])
                                                 if pk[n]["region"] == sc["region"]] + [name_box], reg)
        if area.is_empty:
            continue
        inner = area.boundary.difference(reg.boundary.buffer(1.2))
        if sc.get("terrain") == "marsh":
            marshes.append(area)
            o.append(f'<path d="{path_d(area)}" fill="#9fae86" opacity=".55" stroke="none"/>')
        o.append(f'<path d="{path_d(area)}" fill="{INK}" fill-opacity=".05" stroke="none"/>')
        o.append(f'<path d="{path_d_lines(inner)}" fill="none" stroke="{INK}" stroke-width=".7" stroke-dasharray="1.2 1.6" stroke-opacity=".7"/>')
        # label inside the subregion where it collides with no town: try top, bottom, then corners
        minx, miny, maxx, maxy = area.bounds
        tw = measure(sc["label"], 8, "it", 0.4) + 4
        foot = []
        for n in pos:   # town, label and note footprints
            x, y = pos[n]; p = pk[n]; sz = TIER_SIZE[p["tier"]]; hw = max(label_w(p), note_w(p), sz) / 2 + 3
            foot.append(Polygon([(x - hw, y - max(sz, icon_h(p)) - 4), (x + hw, y - max(sz, icon_h(p)) - 4), (x + hw, y + TIER_FONT[p["tier"]] + 16), (x - hw, y + TIER_FONT[p["tier"]] + 16)]))
        for r_, (x, y) in rat.items():   # region names and their blurbs
            hw = measure(cfg["regions"][r_]["label"].upper(), 13, "deco", 2.5) / 2 + 6
            foot.append(Polygon([(x - hw, y - 22), (x + hw, y - 22), (x + hw, y + 16), (x - hw, y + 16)]))
        towns = unary_union(foot + [cont.boundary.buffer(14)])
        cands = [(x, y) for x in np.linspace(minx + tw / 2 - 20, maxx - tw / 2 + 20, 31) for y in np.linspace(miny - 4, maxy + 8, 40)]
        box = lambda c: Polygon([(c[0] - tw / 2, c[1] - 6.5), (c[0] + tw / 2, c[1] - 6.5), (c[0] + tw / 2, c[1] + 2), (c[0] - tw / 2, c[1] + 2)])
        lx, ly = min(cands, key=lambda c: 3 * box(c).intersection(towns).area + 0.5 * box(c).difference(area).area
                     + 3 * box(c).difference(reg).area + 0.01 * abs(c[1] - miny))
        sub_labels.append(text(lx, ly, sc["label"], 8, "it halo", extra='letter-spacing=".4"'))
        label_boxes.append((lx - tw / 2, ly - 6.5, lx + tw / 2, ly + 2))
    # keep-out zones for decoration
    keep = []
    for n, (x, y) in pos.items():
        p = pk[n]; s = TIER_SIZE[p["tier"]]; lw = max(label_w(p), s) / 2 + 6
        keep.append(Polygon([(x - lw, y - s - 6), (x + lw, y - s - 6), (x + lw, y + TIER_FONT[p["tier"]] + 22), (x - lw, y + TIER_FONT[p["tier"]] + 22)]))
    for r, (x, y) in rat.items():
        lw = measure(cfg["regions"][r]["label"].upper(), 13, "deco", 2.5) / 2 + 6
        keep.append(Polygon([(x - lw, y - 18), (x + lw, y - 18), (x + lw, y + 14), (x - lw, y + 14)]))
    keep = unary_union(keep)
    for r, (x, y) in rat.items():
        lw = max(measure(cfg["regions"][r]["label"].upper(), 13, "deco", 2.5), measure(cfg["regions"][r].get("blurb", ""), 7, "it")) / 2
        label_boxes.append((x - lw, y - 13, x + lw, y + 12))
    # region and subregion names written over a town: counted, so the layout that avoids it wins
    hit = lambda a, b: a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]
    STATS["names"] = sum(any(hit(lb, tb) for tb in town_boxes(pk[n], *pos[n])) for n in pos for lb in label_boxes)
    # harbors for the outside ecosystems towns fly the banner of; a landmark stands on its own headland
    kh = kingdom_harbors({k for p in pk.values() for k, _ in p["banners"]}, kat, cont, keep)
    marks = {b[2:] for _, b in g.edges() if b.startswith("K:")}
    for k in marks:
        kh[k] = (wastes[k][0], wastes[k][1] + 12)
    keep = unary_union([keep] + [Polygon([(kh[k][0] - 32, kh[k][1] - 55), (kh[k][0] + 40, kh[k][1] - 55), (kh[k][0] + 40, kh[k][1] + 22), (kh[k][0] - 32, kh[k][1] + 22)]) for k in marks])
    # roads: over the terrain, under everything else
    svg, lines, forks = draw_roads(cfg, pk, g, full, pos, {k: kh[k] for k in marks}, cont, regions, label_boxes, W, H, rng)
    o.append(svg)
    keep = unary_union([keep] + lines)
    # terrain decorations, drawn from the same relief the roads followed
    import shapely
    height, woods, gnx, gstep = STATS["land"]
    at = lambda arr, x, y: arr[np.rint(y / gstep).astype(int) * gnx + np.rint(x / gstep).astype(int)]
    marsh = unary_union(marshes) if marshes else Polygon()
    for r, geom in regions.items():
        terrain = cfg["regions"][r]["terrain"]
        hill = {"mountains": "mountain", "volcanic": "volcano", "desert": "dune"}.get(terrain, "hill")
        minx, miny, maxx, maxy = geom.bounds
        xs, ys = np.meshgrid(np.arange(minx, maxx, 6.5), np.arange(miny, maxy, 6.5))
        xs = (xs + rng.uniform(-2.5, 2.5, xs.shape)).ravel(); ys = (ys + rng.uniform(-2.5, 2.5, ys.shape)).ravel()
        ok = shapely.contains_xy(geom.buffer(-6), xs, ys) & ~shapely.contains_xy(keep, xs, ys) & ~shapely.contains_xy(marsh, xs, ys)
        xs, ys = xs[ok], ys[ok]
        h, w = at(height, xs, ys), at(woods, xs, ys)
        u = rng.random(len(xs))
        kinds = np.where(u < np.clip((h - .22) / .5, 0, 1) ** 1.4, 1, np.where(u < .9 * np.clip(w, 0, 1), 2,
                         np.where(u < (.06 if terrain in ("grassland", "coast") else 0), 3, 0)))
        placed, cell = [], {}
        for i in np.argsort(-h):   # the high ground first
            k = kinds[i]
            if not k:
                continue
            x, y = xs[i], ys[i]
            gap = {1: 9 + 6 * h[i], 2: 5.5, 3: 9}[k]
            key = (int(x // 15), int(y // 15))
            if any((x - a) ** 2 + (y - b) ** 2 < gap ** 2 for dx in (-1, 0, 1) for dy in (-1, 0, 1) for a, b in cell.get((key[0] + dx, key[1] + dy), ())):
                continue
            cell.setdefault(key, []).append((x, y))
            placed.append((x, y, k, h[i]))
        for x, y, k, hh in sorted(placed, key=lambda p: p[1]):
            if k == 1:
                kind = hill if not (hill == "volcano" and rng.random() < .65) else "mountain"
                size = {"mountain": 4 + 7 * hh, "volcano": 5 + 5 * hh, "dune": 4 + 4 * hh, "hill": 3.5 + 4 * hh}[kind]
                o.append(glyph(kind, x, y, size, rng))
            elif k == 2:
                o.append(glyph("tree", x, y, rng.uniform(3, 4.5), rng))
            else:
                o.append(glyph("grass", x, y, rng.uniform(3, 4.2), rng))
    for m in marshes:   # pools and reed beds
        minx, miny, maxx, maxy = m.bounds
        inner, placed = m.buffer(-4), []
        for _ in range(int(m.area / 25)):
            x, y = rng.uniform(minx, maxx), rng.uniform(miny, maxy)
            pt = Point(x, y)
            if not inner.contains(pt) or keep.contains(pt) or any((x - a) ** 2 + (y - b) ** 2 < 90 for a, b in placed):
                continue
            placed.append((x, y))
        for i, (x, y) in enumerate(sorted(placed, key=lambda p: p[1])):
            o.append(glyph("pool" if i % 3 == 0 else "reeds", x, y, rng.uniform(3.5, 5.5), rng))
    o += sub_labels
    # region names
    for r, (x, y) in rat.items():
        c = cfg["regions"][r]
        o.append(text(x, y, c["label"].upper(), 13, "deco halo", extra='letter-spacing="2.5"'))
        o.append(text(x, y + 9, c.get("blurb", ""), 7, "it halo"))
    # harbors: where each outside ecosystem is reached by sea
    for k, (x, y) in kh.items():
        c = cfg["kingdoms"][k]
        sx, sy = kat[k]   # a ship sailing off toward it
        sub = ", ".join(c["match"][:3]) + ("…" if len(c["match"]) > 3 else "")
        if k in marks:
            # a burning mountain the roads lead to, not a harbor
            o.append(f'<g transform="translate({x:.1f} {y:.1f}) scale(1.5) translate({-x:.1f} {-y:.1f})">{volcano(x, y)}</g>')
            o.append(text(x, y + 13, c["label"], 9, "sc halo"))
            o.append(text(x, y + 19, ", ".join(c["match"][:3]), 4.6, "it halo"))
            continue
        col = banner_color(cfg, k)
        o.append(stroke(curve((x, y), (sx, sy), rng, .06), "sea"))
        o.append(icon("harbor", x, y + 3, 24, "active") + banners([(k, False)], cfg, x - 7.5, y + 3, 11, 4.4))
        o.append(f'<path d="M{sx - 5:.1f},{sy:.1f} h10 l-2,2.6 h-6Z" fill="#8d5a3a" stroke="{INK}" stroke-width=".5"/>'
                 f'<path d="M{sx:.1f},{sy:.1f} v-10" stroke="{INK}" stroke-width=".5"/>'
                 f'<path d="M{sx + .3:.1f},{sy - 9.5:.1f} q5,4 0,8.6Z" fill="{col}" stroke="{INK}" stroke-width=".5"/>')
        # the destination is written out at sea, by the departing ship
        lines = wrap("To the " + c["label"].removeprefix("The "), 24)
        ly = sy + 9 if sy > y else sy - 14 - 7.5 * len(lines)
        if sx < 150 or sx > W - 150:
            # on the side edges, write the destination along the border so it stays at sea
            rot, tx = (-90, 40) if sx < W / 2 else (90, W - 40)
            o.append(f'<g transform="translate({tx:.1f},{sy:.1f}) rotate({rot})">'
                     + text(0, 0, "To the " + c["label"].removeprefix("The "), 7, "sc halo")
                     + text(0, 6, sub, 4.6, "it halo") + "</g>")
        else:
            for i, ln in enumerate(lines):
                o.append(text(sx, ly + i * 7.5, ln, 7, "sc halo"))
            o.append(text(sx, ly - 1 + len(lines) * 7.5, sub, 4.6, "it halo"))
    for x, y, k in forks:   # where roads part in open country
        o.append(signpost(x, y, 9, min(k, 3)))
    # settlements
    for n in sorted(pos, key=lambda n: pos[n][1]):
        p = pk[n]; x, y = pos[n]; s = TIER_SIZE[p["tier"]]; f = TIER_FONT[p["tier"]]
        r = s * (0.62 + 0.06 * (p["heat"] or 0))
        glow = "" if p["heat"] is None else f'<ellipse cx="{x:.1f}" cy="{y - s * .32:.1f}" rx="{r * 1.15:.1f}" ry="{r:.1f}" fill="url(#heat{p["heat"]})"/>'
        o.append(f'<a xlink:href="{escape(p["url"])}" target="_blank"><g><title>{escape(p["repo"])}: {p["per_day"]:.2f} commits/day</title>{glow}'
                 f'{banners(p["banners"], cfg, x + s * .58, y, s * BANNER_POLE.get(p["kind"], .7))}{icon(p["kind"], x, y, s, p["status"])}')
        o.append(text(x, y + f + 2, display_label(p), f, "sc halo"))
        for i, ln in enumerate(note_lines(p)):
            o.append(text(x, y + f + 7.5 + i * 4.6, ln, 4.1, "it halo", extra='opacity=".9"'))
        o.append("</g></a>")
    o += cartouche(cfg, W), legend(cfg, W, H, cfg.get("activity", {}).get("levels", [0.05, 0.2, 0.5, 1, 2])), compass(80, H - 95), footer(cfg, W, H)
    o.append(f'<image x="0" y="0" width="{W}" height="{H}" preserveAspectRatio="none" xlink:href="data:image/png;base64,{ov}"/>')
    o.append(f'<rect x="18" y="18" width="{W - 36}" height="{H - 36}" fill="none" stroke="{INK}" stroke-width="2.2"/>'
             f'<rect x="23" y="23" width="{W - 46}" height="{H - 46}" fill="none" stroke="{INK}" stroke-width=".6"/>')
    o.append("</svg>")
    return "\n".join(o)


ROAD = {  # stroke, casing, base width (mm), dash
    "highway": ("#a39684", "#4a3b2c", 2.6, None),     # cobblestone, cobbles drawn on top
    "road":    ("#ecd9ab", "#4a3b2c", 1.5, None),
    "path":    ("#7a3f22", None, 0.75, "0.1 1.7"),
    "sea":     ("#1fa3bb", "#f3e6c4", 1.0, "4 2.5"),
}
BANNERS = ["#7b4ea3", "#2c5fa8", "#4c9a2a", "#3a3a3a", "#12a3a3", "#b03a6e"]   # default colours, in the order of `kingdoms`
BANNER_POLE = {"citadel": .62, "castle": .62, "wizard": .55, "tower": .8}       # pole height by icon, in icon widths


def road_width(flow):
    """Width (mm) of a road carrying `flow` dependencies."""
    return ROAD["road"][2] * (1 + .5 * math.log2(flow))


def banner_color(cfg, k):
    return cfg["kingdoms"][k].get("color") or BANNERS[list(cfg["kingdoms"]).index(k) % len(BANNERS)]


def banners(bs, cfg, x, y, h, fw=None):
    """A pole at (x, y) flying one pennant per outside ecosystem: filled for a
    hard dependency, hollow for an optional one. bs: [(kingdom, optional?)]."""
    if not bs:
        return ""
    fw = fw or min(max(h * .34, 3.2), 5.2)
    fh = fw * .62
    h = max(h, len(bs) * (fh + .5) + 1.5)
    o = [f'<path d="M{x:.2f},{y:.2f} v{-h:.2f}" stroke="{INK}" stroke-width=".45"/>']
    for i, (k, opt) in enumerate(bs):
        fy, col = y - h + i * (fh + .5), banner_color(cfg, k)
        o.append(f'<path d="M{x:.2f},{fy:.2f} h{fw:.2f} l{-fw * .28:.2f},{fh / 2:.2f} l{fw * .28:.2f},{fh / 2:.2f} h{-fw:.2f}Z" '
                 f'fill="{"#f4e7c6" if opt else col}" stroke="{col if opt else INK}" stroke-width="{.55 if opt else .3}" stroke-linejoin="round"/>')
    return "".join(o)


def curve(p, q, rng, bend=.15):
    (x1, y1), (x2, y2) = p, q
    b = rng.uniform(-bend, bend)
    cx, cy = (x1 + x2) / 2 - (y2 - y1) * b, (y1 + y2) / 2 + (x2 - x1) * b
    return f"M{x1:.1f},{y1:.1f} Q{cx:.1f},{cy:.1f} {x2:.1f},{y2:.1f}"


def stroke(d, kind, n=1, w=None):
    col, case, w0, dash = ROAD[kind]
    w = w or w0 * (1 + 0.45 * math.log2(n))
    out = ""
    if case:
        out += f'<path d="{d}" fill="none" stroke="{case}" stroke-width="{w + 1.1:.2f}" stroke-linecap="round" opacity=".9"/>'
    out += (f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{w:.2f}" stroke-linecap="round"'
            + (f' stroke-dasharray="{dash}"' if dash else "") + "/>")
    if kind == "highway":
        out += cobbles(d, w)
    return out


def cobbles(d, w):
    """Two staggered rows of cobbles along a path."""
    return "".join(f'<path d="{d}" fill="none" stroke="#efe4c9" stroke-width="{w * .36:.2f}" stroke-dasharray="1.1 .5" '
                   f'stroke-dashoffset="{dash_off}" transform="translate(0 {off:.2f})" opacity=".95"/>'
                   for off, dash_off in ((-w * .23, 0), (w * .23, .8)))


def ribbon(line, width):
    """Outline of a road of varying width along a line, as an SVG path."""
    d = np.gradient(line, axis=0)
    nrm = np.stack([-d[:, 1], d[:, 0]], 1) / np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]
    left, right = line + nrm * width[:, None] / 2, line - nrm * width[:, None] / 2
    return "M" + " L".join(f"{x:.2f},{y:.2f}" for x, y in np.vstack([left, right[::-1]])) + "Z"


def kingdom_harbors(used, kat, cont, keep):
    """One harbor per outside ecosystem in use, on the coast where the sea lane
    to it crosses the least land, away from town labels."""
    shore = getattr(cont, "exterior", cont.boundary)
    cands = [shore.interpolate(t) for t in np.arange(0, shore.length, 4)]
    inland = cont.buffer(-3)
    out = {}
    for k in sorted(used):
        def score(c):
            lane = LineString([(c.x, c.y), kat[k]])
            return (math.dist((c.x, c.y), kat[k]) + 4 * lane.intersection(inland).length
                    + (400 if keep.distance(c) < 6 else 0)
                    + sum(300 for q in out.values() if math.dist(q, (c.x, c.y)) < 70))
        p = min(cands, key=score)
        out[k] = (p.x, p.y)
    return out


def town_boxes(p, x, y):
    """Icon box and label box (x0, y0, x1, y1) of a town drawn at (x, y)."""
    s, f = TIER_SIZE[p["tier"]], TIER_FONT[p["tier"]]
    lw = max(label_w(p), note_w(p)) / 2 + 2
    return (x - s * .55, y - icon_h(p), x + s * .55, y), (x - lw, y, x + lw, y + f + 4 + 4.6 * len(note_lines(p)))


RELIEF_COST = (1.6, .25, 6.0)   # extra cost of a road per mm: on a hill of height 1, in full woods, on a river


def draw_roads(cfg, pk, g, full, pos, marks, cont, regions, label_boxes, W, H, rng):
    """Grow, check and draw the road network for g. Returns the SVG, the roads'
    outlines (for keeping terrain decoration off them) and the forks."""
    import roads, metrics
    where, boxes = dict(pos), {}
    for n, (x, y) in pos.items():
        boxes[n] = town_boxes(pk[n], x, y)
    for k, (x, y) in marks.items():
        where["K:" + k] = (x, y)
        boxes["K:" + k] = ((x - 26, y - 40, x + 26, y), (x - 30, y, x + 30, y + 22))
    probe = roads.Network(W, H, cont, rng)
    foot = []
    for n, b in boxes.items():
        probe.add_town(n, where[n], *b)
        foot.append(probe.foot[n])
    height, woods, river, rivers = relief(cfg, g, full, where, regions, cont, foot, W, H, rng)
    net = roads.Network(W, H, cont, rng, relief=RELIEF_COST[0] * height + RELIEF_COST[1] * woods + RELIEF_COST[2] * river
                        + .15 * roads._noise(probe.ny, probe.nx, rng, 25 / probe.step).ravel())
    for n, b in boxes.items():
        net.add_town(n, where[n], *b)
    for b in label_boxes:
        net.soften(b, 6.0)
    pieces = net.route(g, where, full)
    bad = net.check()
    if bad:
        raise RuntimeError("the road network breaks the contract: " + "; ".join(bad))
    forks = net.forks(where)
    xing = roads.crossings(pieces, where, net.door_r)
    wrong = roads.trespass(pieces, boxes) + [(a, b, "the sea") for a, b in net.wet]
    m = metrics.measure(pieces, where, net.route_lengths(where))
    STATS.update(roads=g.number_of_edges(), crossings=sum(o["hard"] and u["hard"] for *_, o, u in xing), path_crossings=sum(not (o["hard"] and u["hard"]) for *_, o, u in xing),
                 trespass=len(wrong), forks=len(forks), stretches=len(pieces), metrics=m)
    for a, b, t in wrong:
        print(f"  warning: the road {a or '(junction)'} -> {b or '(junction)'} runs through {t}")
    if os.environ.get("ROADS_DEBUG"):
        name = lambda p: "+".join(sorted(f"{net.routes[r][0]}>{net.routes[r][1]}" for r in p["routes"]))
        for x, y, o_, u_ in xing:
            print(f"  crossing at {x:.0f},{y:.0f}: {name(o_)} over {name(u_)}")
    from shapely.geometry import LineString as LS
    paths, cases, fills, tops, outlines = [], [], [], [], []
    for p in sorted(pieces, key=lambda p: (p["flow"], str(p["dest"]), str(p["src"]))):
        line = p["line"]
        if len(line) < 2:
            continue
        d = "M" + " L".join(f"{x:.2f},{y:.2f}" for x, y in line)
        if not p["hard"]:
            paths.append(stroke(d, "path"))
            outlines.append(LS(line).buffer(2.5))
            continue
        w = road_width(p["flow"])
        along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
        width = np.full(len(line), w)
        if p["src"]:   # a road sets out narrow and widens toward what it leads to
            width *= .45 + .55 * np.clip(along / max(min(along[-1], 90), 1e-6), 0, 1)
        if p["next"]:  # and swells into the road it joins
            width += (road_width(p["next"]["flow"]) - width) * np.clip(1 - (along[-1] - along) / 7, 0, 1)
        p["width"], p["d"] = width, d
        kind = "highway" if p["flow"] >= 3 else "road"
        cases.append(f'<path d="{ribbon(line, width + 1.0)}" fill="{ROAD[kind][1]}"/>')
        fills.append(f'<path d="{ribbon(line, width)}" fill="{ROAD[kind][0]}" stroke="{ROAD[kind][0]}" stroke-width=".25"/>')
        if kind == "highway":
            tops.append(cobbles(d, w))
        outlines.append(LS(line).buffer(w / 2 + 2.5))
    bridges = []
    for x, y, over, under in xing:
        if over["hard"] and under["hard"]:
            bridges.append(bridge(x, y, over))
    STATS["land"] = (height, woods, probe.nx, probe.step)
    water = "".join(river_svg(l) for l in rivers)
    return water + "".join(paths + cases + fills + tops + bridges), outlines, forks


def river_svg(line):
    """A river widening toward the sea."""
    w = np.linspace(.7, 2.6, len(line))
    return (f'<path d="{ribbon(line, w + .7)}" fill="#4f6f74" opacity=".55"/>'
            f'<path d="{ribbon(line, w)}" fill="#a9c6c4"/>')


def bridge(x, y, road):
    """A stone bridge carrying `road` over another at (x, y): the two do not meet."""
    line = road["line"]
    i = int(np.argmin(np.hypot(line[:, 0] - x, line[:, 1] - y)))
    a, b = line[max(i - 2, 0)], line[min(i + 2, len(line) - 1)]
    u = (b - a) / max(np.linalg.norm(b - a), 1e-9)
    v = np.array([-u[1], u[0]])
    w = float(road["width"][i])
    c = np.array([x, y])
    P = lambda du, dv: "{:.2f},{:.2f}".format(*(c + du * u + dv * v))
    h = w / 2 + .9
    deck = f'M{P(-4.6, -h)} L{P(4.6, -h)} L{P(4.6, h)} L{P(-4.6, h)}Z'
    rails = "".join(f'M{P(-6.2, s_ * (h + 1.5))} L{P(-4.6, s_ * h)} L{P(4.6, s_ * h)} L{P(6.2, s_ * (h + 1.5))}' for s_ in (-1, 1))
    return (f'<path d="{deck}" fill="#d8cdb8"/>'
            f'<path d="M{P(-4.6, 0)} L{P(4.6, 0)}" stroke="{ROAD["highway" if road["flow"] >= 3 else "road"][0]}" stroke-width="{w:.2f}"/>'
            f'<path d="{rails}" fill="none" stroke="#4a3b2c" stroke-width=".8" stroke-linecap="round" stroke-linejoin="round"/>')


def volcano(x, y):
    """A lone burning mountain, (x, y) the centre of its foot: an ash plain,
    a dark cone with glowing lava runs and a smoke plume drifting off."""
    return (f'<ellipse cx="{x:.1f}" cy="{y:.1f}" rx="27" ry="7" fill="#6f6052" opacity=".35"/>'
            f'<path d="M{x - 17:.1f},{y:.1f} L{x - 4:.1f},{y - 26:.1f} L{x + 3:.1f},{y - 26:.1f} L{x + 17:.1f},{y + 1:.1f} Z" '
            f'fill="#5a4636" stroke="{INK}" stroke-width=".7" stroke-linejoin="round"/>'
            f'<path d="M{x + 3:.1f},{y - 26:.1f} L{x + 17:.1f},{y + 1:.1f} L{x + 6:.1f},{y + 1:.1f}Z" fill="#2e231a" opacity=".45"/>'
            f'<path d="M{x - 4:.1f},{y - 26:.1f} Q{x - .5:.1f},{y - 23:.1f} {x + 3:.1f},{y - 26:.1f}" fill="#e2622a" stroke="#c02a26" stroke-width=".5"/>'
            f'<path d="M{x - 1.5:.1f},{y - 24.5:.1f} q-1.5,6 -4,9 q-2,4 -5,9 M{x + 1:.1f},{y - 24.5:.1f} q1,7 3.5,12 q1.5,3 4,8" '
            f'fill="none" stroke="#ef9433" stroke-width="1.1" stroke-linecap="round"/>'
            f'<path d="M{x - 1.5:.1f},{y - 24.5:.1f} q-1.5,6 -4,9 q-2,4 -5,9 M{x + 1:.1f},{y - 24.5:.1f} q1,7 3.5,12 q1.5,3 4,8" '
            f'fill="none" stroke="#f6dd6a" stroke-width=".4" stroke-linecap="round"/>'
            + "".join(f'<circle cx="{x + dx:.1f}" cy="{y - 28 - dy:.1f}" r="{r:.1f}" fill="#6f6660" opacity="{op}"/>'
                      for dx, dy, r, op in ((0, 0, 3, .75), (2, 4, 3.6, .65), (5, 8, 4.2, .55), (9, 11, 4.6, .45), (14, 13, 4.8, .35), (19, 14, 4.6, .25)))
            + f'<ellipse cx="{x:.1f}" cy="{y - 26:.1f}" rx="7" ry="3" fill="#e2622a" opacity=".35"/>')


def convex_cell(core, obstacles, clip):
    """The convex cell around core cut off from each obstacle by the line halfway
    between them, perpendicular to their shortest gap, clipped to clip."""
    from shapely.ops import nearest_points
    hull = core.convex_hull
    minx, miny, maxx, maxy = clip.bounds
    cell = Polygon([(minx - 10, miny - 10), (maxx + 10, miny - 10), (maxx + 10, maxy + 10), (minx - 10, maxy + 10)])
    for ob in obstacles:
        if ob.intersects(hull):
            ob = ob.difference(hull.buffer(.5))
            if ob.is_empty:
                continue
        a, b = nearest_points(hull, ob)
        n = np.array([b.x - a.x, b.y - a.y]); L = np.linalg.norm(n)
        if L < 1e-6:
            continue
        n /= L
        m = np.array([(a.x + b.x) / 2, (a.y + b.y) / 2])
        t = np.array([-n[1], n[0]]) * 3000
        half = Polygon([m + t, m + t - n * 3000, m - t - n * 3000, m - t])
        cell = cell.intersection(half)
    area = cell.intersection(clip)
    if area.geom_type != "Polygon":
        parts = [g for g in getattr(area, "geoms", []) if g.geom_type == "Polygon"]
        area = max(parts, key=lambda g: g.intersection(hull).area + g.area * 1e-6) if parts else Polygon()
    return area


def signpost(x, y, h=16, boards=3):
    """RPG crossroads sign: a wooden pole on a stone base with arrow boards
    pointing different ways. (x, y) is where the roads meet."""
    wood, dark, board = "#8a5a32", "#4a3b2c", "#e9cf9b"
    bw, bh = h * .42, h * .13
    o = [f'<ellipse cx="{x:.1f}" cy="{y:.1f}" rx="{h * .22:.1f}" ry="{h * .08:.1f}" fill="#b8ad9b" stroke="{dark}" stroke-width=".5"/>',
         f'<rect x="{x - h * .045:.2f}" y="{y - h:.2f}" width="{h * .09:.2f}" height="{h:.2f}" fill="{wood}" stroke="{dark}" stroke-width=".45"/>',
         f'<path d="M{x - h * .07:.2f},{y - h:.2f} l{h * .07:.2f},{-h * .08:.2f} l{h * .07:.2f},{h * .08:.2f}Z" fill="{wood}" stroke="{dark}" stroke-width=".4"/>']
    for i in range(boards):
        by = y - h * (.88 - i * .24)
        sgn = 1 if i % 2 == 0 else -1
        tilt = (-4, 5, -2)[i % 3]
        x0 = x + sgn * h * .03
        tip = x0 + sgn * bw
        o.append(f'<path d="M{x0:.2f},{by:.2f} L{tip - sgn * bh * .6:.2f},{by:.2f} L{tip:.2f},{by + bh / 2:.2f} '
                 f'L{tip - sgn * bh * .6:.2f},{by + bh:.2f} L{x0:.2f},{by + bh:.2f}Z" fill="{board}" stroke="{dark}" '
                 f'stroke-width=".45" transform="rotate({tilt} {x:.2f} {by + bh / 2:.2f})"/>')
        o.append(f'<path d="M{x0 + sgn * bw * .15:.2f},{by + bh / 2:.2f} h{sgn * bw * .5:.2f}" stroke="{dark}" '
                 f'stroke-width=".3" opacity=".6" transform="rotate({tilt} {x:.2f} {by + bh / 2:.2f})"/>')
    return "".join(o)


def path_d_lines(geom):
    parts = getattr(geom, "geoms", [geom])
    out = []
    for g in parts:
        if isinstance(g, LineString) and len(g.coords) > 1:
            out.append("M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in g.coords))
    return " ".join(out)


def cartouche(cfg, W):
    tw = max(measure(cfg["title"], 25, "deco"), measure(cfg.get("subtitle", ""), 10, "it"))
    w, h = max(tw + 80, 300), 92   # 40 mm of parchment on each side of the title
    x, y = W / 2 - w / 2, 32
    return (f'<g><path d="M{x},{y + 10} q0,-10 10,-10 h{w - 20} q10,0 10,10 v{h - 20} q0,10 -10,10 h{-(w - 20)} q-10,0 -10,-10Z" '
            f'fill="#f4e7c6" stroke="{INK}" stroke-width="1.4"/>'
            f'<path d="M{x + 6},{y + 14} q0,-8 8,-8 h{w - 28} q8,0 8,8 v{h - 28} q0,8 -8,8 h{-(w - 28)} q-8,0 -8,-8Z" fill="none" stroke="{INK}" stroke-width=".5"/>'
            + text(W / 2, y + 42, cfg["title"], 25, "deco") + text(W / 2, y + 62, cfg.get("subtitle", ""), 10, "it")
            + text(W / 2, y + 77, "Towns are packages · roads carry dependencies · regions are domains", 6, "sc", extra='opacity=".8"')
            + "</g>")


def legend(cfg, W, H, levels=(0.05, 0.2, 0.5, 1, 2)):
    x0, y0, w, h = W - 330, H - 254, 300, 224
    o = [f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="4" fill="#f4e7c6" stroke="{INK}" stroke-width="1" opacity=".95"/>',
         text(x0 + w / 2, y0 + 12, "LEGEND", 8, "deco", extra='letter-spacing="1.5"')]
    for i, (k, lab) in enumerate(KIND_NAMES.items()):
        cx, cy = x0 + 18 + (i // 5) * 150, y0 + 26 + (i % 5) * 15.5
        o.append(icon(k, cx, cy + 4, 11 if k != "citadel" else 9, "active"))
        o.append(text(cx + 12, cy + 2, lab, 4.6, anchor="start"))
    # roads
    ry, dy, c1, c2 = y0 + 105, 9.2, x0 + 10, x0 + 160
    label = lambda cx, k, s: text(cx + 27, ry + k * dy + 1.5, s, 4.4, anchor="start")
    line = np.stack([np.linspace(c1, c1 + 22, 12), np.full(12, ry)], 1)
    taper = road_width(1) * np.linspace(.45, 1, 12)
    o.append(f'<path d="{ribbon(line, taper + 1)}" fill="{ROAD["road"][1]}"/><path d="{ribbon(line, taper)}" fill="{ROAD["road"][0]}"/>'
             + label(c1, 0, "Road: from a package to one it depends on,"))
    o.append(text(c1 + 27, ry + 6.2, "widening toward that one", 4.4, anchor="start"))
    o.append(stroke(f"M{c1},{ry + 1.5 * dy} h22", "highway", w=road_width(4)) + label(c1, 1.5, "King's road: shared by three or more"))
    o.append(stroke(f"M{c1},{ry + 2.5 * dy} h22", "path") + label(c1, 2.5, "Footpath: an optional dependency"))
    o.append(stroke(f"M{c1},{ry + 3.5 * dy} h22", "sea") + label(c1, 3.5, "Sea lane to an outside ecosystem"))
    for d in (f"M{c2},{ry - 3} q9,0 13,3 h9", f"M{c2},{ry + 3} q9,0 13,-3 h9"):
        o.append(stroke(d, "road", w=1.3))
    o.append(label(c2, 0, "Roads join and part on the way; follow one") + text(c2 + 27, ry + 6.2, "onward and you reach a dependency", 4.4, anchor="start"))
    by = ry + 1.5 * dy
    o.append(stroke(f"M{c2 + 11},{by - 4.5} v9", "road") + stroke(f"M{c2},{by} h22", "road")
             + bridge(c2 + 11, by, dict(line=np.array([[c2, by], [c2 + 22., by]]), width=np.full(2, road_width(1)), flow=1))
             + label(c2, 1.5, "Bridge: two roads cross and do not meet"))
    o.append(signpost(c2 + 11, ry + 2.5 * dy + 3, 8, 2) + label(c2, 2.5, "Fork: all who come this way need each place ahead"))
    o.append(icon("harbor", c2 + 11, ry + 3.5 * dy + 3, 12, "active") + label(c2, 3.5, "Harbor of an outside ecosystem"))
    # banners
    by = ry + 4.5 * dy + 3
    used = [k for k, c in cfg["kingdoms"].items() if not c.get("landmark")]
    o.append(text(x0 + 10, by, "Banners: the outside ecosystems a town builds on (hollow: optional)", 4.6, "it", anchor="start"))
    for i, k in enumerate(used):
        cx, cy = x0 + 12 + (i % 3) * 97, by + 10 + (i // 3) * 7.5
        short = cfg["kingdoms"][k]["label"].removeprefix("The ").removeprefix("Kingdom of ").removeprefix("Empire of ")
        o.append(banners([(k, False)], cfg, cx, cy, 5.5, 4.4) + text(cx + 7, cy - 1.6, short, 4.4, anchor="start"))
    ly = by + 12 + 7.5 * ((len(used) + 2) // 3)
    o.append(icon("castle", x0 + 20, ly + 5, 11, "ruins") + text(x0 + 32, ly + 2, "Ruins: no longer developed", 4.6, anchor="start"))
    o.append(icon("wizard", x0 + 170, ly + 7, 9, "active") + text(x0 + 182, ly + 2, "The Wizard's Tower: where it all began", 4.6, anchor="start"))
    hy = ly + 15
    o.append(text(x0 + w / 2, hy, "Hearth fire: commits per day, last 6 months (or since founding)", 4.8, "it"))
    bounds = ["0"] + [f"{t:g}" for t in levels]
    sw = (w - 30) / len(HEAT)
    for i, c in enumerate(HEAT):
        cx = x0 + 15 + sw * (i + .5)
        o.append(f'<ellipse cx="{cx:.1f}" cy="{hy + 9:.1f}" rx="{sw * .42:.1f}" ry="5" fill="url(#heat{i})"/>')
        lab = f"< {levels[0]:g}" if i == 0 else f"≥ {levels[-1]:g}" if i == len(HEAT) - 1 else f"{bounds[i]}–{bounds[i + 1]}"
        o.append(text(cx, hy + 19, lab, 4.2))
    return "".join(o)


def compass(x, y, r=38):
    o = [f'<g transform="translate({x},{y})">', f'<circle r="{r}" fill="none" stroke="{INK}" stroke-width=".6"/>',
         f'<circle r="{r - 4}" fill="none" stroke="{INK}" stroke-width=".3"/>']
    for a, L in [(0, r), (90, r), (180, r), (270, r), (45, r * .6), (135, r * .6), (225, r * .6), (315, r * .6)]:
        t = math.radians(a - 90); w = math.radians(12 if L == r else 16)
        px, py = L * math.cos(t), L * math.sin(t)
        lx, ly = r * .16 * math.cos(t - math.pi / 2), r * .16 * math.sin(t - math.pi / 2)
        o.append(f'<path d="M0,0 L{lx:.1f},{ly:.1f} L{px:.1f},{py:.1f}Z" fill="{INK}"/><path d="M0,0 L{-lx:.1f},{-ly:.1f} L{px:.1f},{py:.1f}Z" fill="#f4e7c6" stroke="{INK}" stroke-width=".4"/>')
    for a, s in [(0, "N"), (90, "E"), (180, "S"), (270, "W")]:
        t = math.radians(a - 90)
        o.append(text((r + 7) * math.cos(t), (r + 7) * math.sin(t) + 3, s, 8, "deco"))
    o.append("</g>")
    return "".join(o)


def footer(cfg, W, H):
    srcs = ", ".join(f"github.com/{s}" for s in cfg["sources"]["orgs"])
    return text(W / 2, H - 30, f"Charted {datetime.date.today():%d %B %Y} from {srcs} · github.com/exanauts/ecosystem-map", 5, "it", extra='opacity=".8"')


def add_links(pdf_path, pk, pos, H):
    """cairosvg drops <a> links, so add a PDF link annotation over each town."""
    from pypdf import PdfReader, PdfWriter
    from pypdf.annotations import Link
    k = 72 / 25.4
    w = PdfWriter(clone_from=PdfReader(pdf_path))
    for n, (x, y) in pos.items():
        p = pk[n]; sz, f = TIER_SIZE[p["tier"]], TIER_FONT[p["tier"]]
        hw = max(sz * 0.6, label_w(p) / 2)
        x0, x1, top, bot = x - hw, x + hw, y - sz * 0.8, y + f + 4
        w.add_annotation(0, Link(rect=(x0 * k, (H - bot) * k, x1 * k, (H - top) * k), url=p["url"]))
    w.write(pdf_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="data/ecosystem.yaml")
    ap.add_argument("--inventory", default="data/inventory.json")
    ap.add_argument("--out", default="build")
    ap.add_argument("--png-dpi", type=float, default=40)
    ap.add_argument("--no-pdf", action="store_true")
    ap.add_argument("--no-slots", action="store_true", help="keep the default region and kingdom slots")
    ap.add_argument("--iters", type=int, default=12000, help="layout effort: annealing iterations per stage")
    ap.add_argument("--tries", type=int, default=12, help="how many of the best layouts to route before choosing")
    ap.add_argument("--layout", help="reuse the town positions of a layout.json instead of searching")
    a = ap.parse_args()
    cfg, pk, g, full = load(a.config, a.inventory)
    W, H = SIZES[cfg.get("poster", {}).get("size", "A0")]
    if cfg.get("poster", {}).get("orientation") == "portrait":
        W, H = H, W
    out = Path(a.out); out.mkdir(exist_ok=True)
    def settle(rpos, kpos):
        for kind, at in (("regions", rpos), ("kingdoms", kpos)):
            for k, p in at.items():
                cfg[kind][k]["at"] = list(p)

    if a.layout:
        lay = json.load(open(a.layout))
        pos = {n: tuple(p) for n, p in {**lay["packages"], **lay["crossroads"]}.items()}
        rat = {r: tuple(p) for r, p in lay["regions"].items()}
        settle(rat, lay["kingdoms"])
        svg = render(cfg, pk, g, full, pos, rat, W, H)
    else:
        # the layout search scores straight lines between towns; the roads as actually routed decide
        import metrics
        best = None
        for pos, rat, kpos in layouts(cfg, pk, g, full, W, H, iters=a.iters, slots=not a.no_slots, keep=a.tries):
            settle(rat, kpos)
            try:
                svg = render(cfg, pk, g, full, pos, rat, W, H)
            except RuntimeError as e:   # the network broke the contract: not this layout
                print(f"  candidate dropped: {e}")
                continue
            m = STATS["metrics"]
            score = (STATS["crossings"] + .5 * STATS["path_crossings"] + 5 * STATS["trespass"] + 4 * STATS["names"]
                     + 40 * m["side14"] + 15 * m["side32"] + 10 * m["straight"] + max(m["longest"] - 350, 0) / 50)
            print(f"  candidate {score:.1f}: {STATS['crossings']} bridges, {STATS['path_crossings']} footpath crossings, {STATS['trespass']} through towns, {STATS['names']} names over towns; {metrics.report(m)}")
            if best is None or score < best[0]:
                best = (score, svg, pos, rat, kpos, dict(STATS))
        if best is None:
            sys.exit("no layout gave a road network that keeps the contract")
        _, svg, pos, rat, kpos, stats = best
        settle(rat, kpos)
        STATS.update(stats)
        json.dump({"packages": {n: p for n, p in pos.items() if n in pk}, "crossroads": {n: p for n, p in pos.items() if n not in pk},
                   "regions": rat, "kingdoms": kpos}, open(out / "layout.json", "w"), indent=1)
    (out / "map.svg").write_text(svg)
    import cairosvg
    cairosvg.svg2png(bytestring=svg.encode(), write_to=str(out / "map.png"), dpi=a.png_dpi)
    if not a.no_pdf:
        cairosvg.svg2pdf(bytestring=svg.encode(), write_to=str(out / "map.pdf"))
        add_links(out / "map.pdf", pk, {n: p for n, p in pos.items() if n in pk}, H)
    print(f"{len(pk)} packages, {STATS['roads']} roads: {STATS['crossings']} bridges, {STATS['path_crossings']} footpath crossings, "
          f"{STATS['trespass']} roads through a town they do not serve, {STATS['forks']} forks -> {out}/map.svg")
    import metrics
    print("  " + metrics.report(STATS["metrics"]))


if __name__ == "__main__":
    main()
