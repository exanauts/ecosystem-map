#!/usr/bin/env python3
"""Render data/ecosystem.yaml + data/inventory.json into an A0 poster.

    python tools/render.py [--out build] [--png-dpi 40]

Writes build/map.svg, build/map.pdf, build/map.png and build/layout.json.
Units are millimetres throughout. Layout is a deterministic force simulation;
pin any package or region with `at: [x, y]` in ecosystem.yaml.
"""
import argparse, base64, datetime, io, json, math, os, random, sys

from html import escape
from pathlib import Path

import networkx as nx
import numpy as np
import yaml
from shapely.geometry import MultiPoint, Point, Polygon, MultiPolygon, LineString
from shapely.ops import unary_union, voronoi_diagram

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
KIND_NAMES = {"citadel": "Capital: a core package", "castle": "Solver", "town": "Package",
              "village": "Small package", "forge": "Linear solver / kernels", "mine": "Hardware backend: a mine",
              "port": "File format or language gateway", "arena": "Benchmark set", "bridge": "Interface to another ecosystem",
              "tower": "Tool or research add-on"}


STATS = {}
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
    import sys; sys.path.insert(0, str(Path(__file__).parent))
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
    g = nx.DiGraph()
    g.add_nodes_from(pk)
    g.add_nodes_from("K:" + k for k in cfg["kingdoms"])
    weak = set()
    for n in pk:
        strong = {alias.get(d, d) for d in inv[n]["deps"]} | {"K:" + km[d] for d in inv[n]["deps"] if d in km}
        for d in inv[n]["deps"] + inv[n]["weakdeps"]:
            d = alias.get(d, d)
            if d in pk and d != n:
                g.add_edge(n, d)
                if d not in strong:
                    weak.add((n, d))
            elif d in km:
                g.add_edge(n, "K:" + km[d])
                if "K:" + km[d] not in strong:
                    weak.add((n, "K:" + km[d]))
    if not nx.is_directed_acyclic_graph(g):
        g.remove_edges_from(nx.find_cycle(g))
    full = g.copy()
    g = nx.transitive_reduction(g)
    g.graph["weak"] = weak
    return cfg, pk, g, full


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


def layout(cfg, pk, g, W, H, seed=7):
    rng = np.random.default_rng(seed)
    rat = {r: tuple(c.get("at") or DEFAULT_REGION_AT.get(r, (W / 2, H / 2))) for r, c in cfg["regions"].items()}
    names = sorted(pk)
    idx = {n: i for i, n in enumerate(names)}
    X = np.array([rat[pk[n]["region"]] for n in names], float) + rng.normal(0, 25, (len(names), 2))
    pinned = np.array([pk[n]["at"] is not None for n in names])
    for n in names:
        if pk[n]["at"]:
            X[idx[n]] = pk[n]["at"]
    cen = np.array([rat[pk[n]["region"]] for n in names], float)
    # footprint box around each town: icon above the anchor, label and note below
    top, bot, hw = [], [], []
    for n in names:
        p = pk[n]; sz, f = TIER_SIZE[p["tier"]], TIER_FONT[p["tier"]]
        top.append(sz * 0.8 + 4); bot.append(f + 17)
        hw.append(max(sz * 0.75, label_w(p) / 2, note_w(p) / 2) + 9)
    top, bot, hw = map(np.array, (top, bot, hw))
    off = (bot - top) / 2   # box centre relative to anchor
    hh = (top + bot) / 2
    for r, (x, y) in rat.items():  # region names repel towns too
        names.append("R:" + r); idx["R:" + r] = len(names) - 1
        X = np.vstack([X, [x, y]]); cen = np.vstack([cen, [x, y]]); pinned = np.append(pinned, True)
        hw = np.append(hw, measure(cfg["regions"][r]["label"].upper(), 13, "deco", 2.5) / 2 + 8); hh = np.append(hh, 15); off = np.append(off, -1)
    # poster furniture (legend, compass) as fixed obstacles: (cx, cy, half-w, half-h)
    for i, (x, y, a, b) in enumerate([(W - 182, H - 144, 175, 134), (80, H - 95, 60, 60)]):
        names.append(f"F:{i}"); idx[f"F:{i}"] = len(names) - 1
        X = np.vstack([X, [x, y]]); cen = np.vstack([cen, [x, y]]); pinned = np.append(pinned, True)
        hw = np.append(hw, a); hh = np.append(hh, b); off = np.append(off, 0)
    subs = [np.array([idx[n] for n in names if n in pk and pk[n]["sub"] == sname])
            for sname in sorted({pk[n]["sub"] for n in pk if pk[n]["sub"]})]
    und = g.to_undirected()
    E = [(idx[a], idx[b], pk[a]["region"] == pk[b]["region"]) for a, b in und.edges() if a in idx and b in idx]
    for it in range(2500):
        F = np.zeros_like(X)
        C = X + np.c_[np.zeros(len(X)), off]
        d = C[:, None, :] - C[None, :, :]
        ox = hw[:, None] + hw[None, :] - np.abs(d[..., 0])
        oy = hh[:, None] + hh[None, :] - np.abs(d[..., 1])
        ov = (ox > 0) & (oy > 0)
        np.fill_diagonal(ov, False)
        push_x = np.where(ov & (ox < oy * 1.6), np.sign(d[..., 0] + 1e-9) * ox, 0)
        push_y = np.where(ov & ~(ox < oy * 1.6), np.sign(d[..., 1] + 1e-9) * oy, 0)
        wgt = np.where(pinned[None, :], 0.6, 0.25)
        F[:, 0] += (wgt * push_x).sum(1)
        F[:, 1] += (wgt * push_y).sum(1)
        if it > 1700:  # final phase: only resolve overlaps
            F[pinned] = 0
            X += np.clip(F, -6, 6)
            X[~pinned, 0] = np.clip(X[~pinned, 0], *BOUNDS_X(W))
            X[~pinned, 1] = np.clip(X[~pinned, 1], *BOUNDS_Y(H))
            continue
        for i, j, same in E:
            v = X[j] - X[i]
            k = 0.004 if same else 0.0005
            F[i] += k * v
            F[j] -= k * v
        F += 0.006 * (cen - X)
        for members in subs:
            F[members] += 0.03 * (X[members].mean(0) - X[members])
        F[pinned] = 0
        X += np.clip(F, -6, 6)
        X[~pinned, 0] = np.clip(X[~pinned, 0], *BOUNDS_X(W))
        X[~pinned, 1] = np.clip(X[~pinned, 1], *BOUNDS_Y(H))
    C = X + np.c_[np.zeros(len(X)), off]
    d = np.abs(C[:, None, :] - C[None, :, :])
    ov = np.clip(hw[:, None] + hw[None, :] - d[..., 0], 0, None) * np.clip(hh[:, None] + hh[None, :] - d[..., 1], 0, None)
    np.fill_diagonal(ov, 0)
    k = len(pk)
    obstacles = np.c_[X[k:], hh[k:] - off[k:], hh[k:] + off[k:], hw[k:]]   # x, y, top, bot, hw
    boxes = (top, bot, hw[:k], obstacles)
    return {n: (float(X[idx[n], 0]), float(X[idx[n], 1])) for n in names if n in pk}, rat, float(ov.sum() / 2), boxes


def best_layout(cfg, pk, g, W, H, tries=4, iters=6000):
    """Region/kingdom slot search, then force layout + annealing from several
    seeds; keeps the drawing with the fewest road crossings (then least overlap)."""
    import crossings as cx
    sk = cx.Skeleton(pk, g)
    rslots = {r: tuple(c.get("at") or DEFAULT_REGION_AT.get(r, (W / 2, H / 2))) for r, c in cfg["regions"].items()}
    kslots = {k: tuple(c.get("at") or DEFAULT_KINGDOM_AT.get(k, (W / 2, 40))) for k, c in cfg["kingdoms"].items()}
    if cfg.get("optimize_slots", True):
        rpos, kpos, s = cx.assign_slots(sk, pk, g, rslots, kslots,
                                        pinned_r=[r for r, c in cfg["regions"].items() if c.get("at")],
                                        pinned_k=[k for k, c in cfg["kingdoms"].items() if c.get("at")])
        for r, p in rpos.items():
            cfg["regions"][r]["at"] = list(p)
        for k, p in kpos.items():
            cfg["kingdoms"][k]["at"] = list(p)
        print(f"slots: region-level crossings {s}")
    kat = {k: tuple(c["at"]) for k, c in cfg["kingdoms"].items() if "at" in c}
    kat = {k: kat.get(k, kslots[k]) for k in cfg["kingdoms"]}
    seeds = [cfg["layout_seed"]] if "layout_seed" in cfg else range(1, tries + 1)
    best = None
    for seed in seeds:
        pos, rat, ov, boxes = layout(cfg, pk, g, W, H, seed)
        X = np.array([pos[n] for n in sk.names])
        before = sk.count(X, rat, kat)
        if iters:
            X, after = cx.anneal(sk, X, rat, kat, boxes, (BOUNDS_X(W), BOUNDS_Y(H)), np.random.default_rng(seed), iters)
        else:
            after = before
        X = cx.declutter(X, boxes, (BOUNDS_X(W), BOUNDS_Y(H)))
        after = sk.count(X, rat, kat)
        pos = {n: (float(X[i, 0]), float(X[i, 1])) for i, n in enumerate(sk.names)}
        print(f"  seed {seed}: skeleton crossings {before} -> {after}")
        if best is None or after < best[0]:
            best = (after, pos, rat, seed)
    print(f"layout seed {best[3]}, skeleton crossings {best[0]}")
    return best[1], best[2]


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
        foot.append(Polygon([(x - hw, y - sz - 4), (x + hw, y - sz - 4), (x + hw, y + TIER_FONT[p["tier"]] + 16), (x - hw, y + TIER_FONT[p["tier"]] + 16)]))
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


def land(cfg, pk, pos, rat, W, H, rng):
    blobs, pts, lab = [], [], []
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
    cont = unary_union(blobs).buffer(30).buffer(-25)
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


def render(cfg, pk, g, pos, rat, W, H, seed=7):
    rng = np.random.default_rng(seed)
    cont, regions, wastes, ash = land(cfg, pk, pos, rat, W, H, rng)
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
    sub_labels, marshes = [], []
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
            foot.append(Polygon([(x - hw, y - sz - 4), (x + hw, y - sz - 4), (x + hw, y + TIER_FONT[p["tier"]] + 16), (x - hw, y + TIER_FONT[p["tier"]] + 16)]))
        for r_, (x, y) in rat.items():   # region names and their blurbs
            hw = measure(cfg["regions"][r_]["label"].upper(), 13, "deco", 2.5) / 2 + 6
            foot.append(Polygon([(x - hw, y - 22), (x + hw, y - 22), (x + hw, y + 16), (x - hw, y + 16)]))
        towns = unary_union(foot + [cont.boundary.buffer(14)])
        cands = [(x, y) for x in np.linspace(minx + tw / 2 - 20, maxx - tw / 2 + 20, 31) for y in np.linspace(miny - 4, maxy + 8, 40)]
        box = lambda c: Polygon([(c[0] - tw / 2, c[1] - 6.5), (c[0] + tw / 2, c[1] - 6.5), (c[0] + tw / 2, c[1] + 2), (c[0] - tw / 2, c[1] + 2)])
        lx, ly = min(cands, key=lambda c: 3 * box(c).intersection(towns).area + 0.5 * box(c).difference(area).area
                     + 3 * box(c).difference(reg).area + 0.01 * abs(c[1] - miny))
        sub_labels.append(text(lx, ly, sc["label"], 8, "it halo", extra='letter-spacing=".4"'))
    # keep-out zones for decoration
    keep = []
    for n, (x, y) in pos.items():
        p = pk[n]; s = TIER_SIZE[p["tier"]]; lw = max(label_w(p), s) / 2 + 6
        keep.append(Polygon([(x - lw, y - s - 6), (x + lw, y - s - 6), (x + lw, y + TIER_FONT[p["tier"]] + 22), (x - lw, y + TIER_FONT[p["tier"]] + 22)]))
    for r, (x, y) in rat.items():
        lw = measure(cfg["regions"][r]["label"].upper(), 13, "deco", 2.5) / 2 + 6
        keep.append(Polygon([(x - lw, y - 18), (x + lw, y - 18), (x + lw, y + 14), (x - lw, y + 14)]))
    keep = unary_union(keep)
    # roads (drawn under decorations' keep-outs but over terrain)
    kh = kingdom_harbors(g, kat, cont, keep)
    marks = {k for k, c in cfg["kingdoms"].items() if c.get("landmark") and k in kh}
    for k in marks:   # a landmark stands on its own headland
        kh[k] = (wastes[k][0], wastes[k][1] + 12)
    keep = unary_union([keep] + [Polygon([(kh[k][0] - 32, kh[k][1] - 55), (kh[k][0] + 40, kh[k][1] - 55), (kh[k][0] + 40, kh[k][1] + 22), (kh[k][0] - 32, kh[k][1] + 22)]) for k in marks])
    o.append(draw_roads(pk, g, pos, kat, rng, kh, regions, marks))
    # terrain decorations
    for r, geom in regions.items():
        _, gk = TERRAIN[cfg["regions"][r]["terrain"]]
        inner = geom.buffer(-6)
        minx, miny, maxx, maxy = geom.bounds
        placed = []
        density = {"mountain": 1 / 650, "volcano": 1 / 1400, "tree": 1 / 260, "dune": 1 / 700, "grass": 1 / 500}[gk]
        for _ in range(int(geom.area * density * 3)):
            x, y = rng.uniform(minx, maxx), rng.uniform(miny, maxy)
            pt = Point(x, y)
            if not inner.contains(pt) or keep.contains(pt) or any(m.contains(pt) for m in marshes) or any((x - a) ** 2 + (y - b) ** 2 < 120 for a, b in placed):
                continue
            placed.append((x, y))
            if len(placed) > geom.area * density:
                break
        kind = gk
        for x, y in sorted(placed, key=lambda p: p[1]):
            k = kind
            if kind == "volcano" and rng.random() < .6:
                k = "mountain"
            if cfg["regions"][r]["terrain"] == "coast" and rng.random() < .3:
                k = "tree"
            o.append(glyph(k, x, y, {"mountain": rng.uniform(5, 9), "volcano": rng.uniform(6, 9)}.get(k, rng.uniform(3, 4.5)), rng))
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
        o.append(icon("harbor", x, y + 3, 24, "active"))
        o.append(f'<path d="M{sx - 5:.1f},{sy:.1f} h10 l-2,2.6 h-6Z" fill="#8d5a3a" stroke="{INK}" stroke-width=".5"/>'
                 f'<path d="M{sx:.1f},{sy:.1f} v-10 M{sx + .3:.1f},{sy - 9.5:.1f} q5,4 0,8.6Z" fill="#efe2c2" stroke="{INK}" stroke-width=".5"/>')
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
    # settlements
    for n in sorted(pos, key=lambda n: pos[n][1]):
        p = pk[n]; x, y = pos[n]; s = TIER_SIZE[p["tier"]]; f = TIER_FONT[p["tier"]]
        r = s * (0.62 + 0.06 * (p["heat"] or 0))
        glow = "" if p["heat"] is None else f'<ellipse cx="{x:.1f}" cy="{y - s * .32:.1f}" rx="{r * 1.15:.1f}" ry="{r:.1f}" fill="url(#heat{p["heat"]})"/>'
        o.append(f'<a xlink:href="{escape(p["url"])}" target="_blank"><g><title>{escape(p["repo"])}: {p["per_day"]:.2f} commits/day</title>{glow}{icon(p["kind"], x, y, s, p["status"])}')
        o.append(text(x, y + f + 2, display_label(p), f, "sc halo"))
        for i, ln in enumerate(note_lines(p)):
            o.append(text(x, y + f + 7.5 + i * 4.6, ln, 4.1, "it halo", extra='opacity=".9"'))
        o.append("</g></a>")
    o += cartouche(cfg, W), legend(W, H, cfg.get("activity", {}).get("levels", [0.05, 0.2, 0.5, 1, 2])), compass(80, H - 95), footer(cfg, W, H)
    o.append(f'<image x="0" y="0" width="{W}" height="{H}" preserveAspectRatio="none" xlink:href="data:image/png;base64,{ov}"/>')
    o.append(f'<rect x="18" y="18" width="{W - 36}" height="{H - 36}" fill="none" stroke="{INK}" stroke-width="2.2"/>'
             f'<rect x="23" y="23" width="{W - 46}" height="{H - 46}" fill="none" stroke="{INK}" stroke-width=".6"/>')
    o.append("</svg>")
    return "\n".join(o)


ROAD = {  # stroke, casing, base width (mm), dash
    "highway": ("#a39684", "#4a3b2c", 2.6, None),     # cobblestone, cobbles drawn on top
    "feeder":  ("#b5793f", None, 1.2, "5 1.1 2.2 1.1"),  # dirt path with worn ruts
    "local":   ("#e8662e", "#fbf1d6", 1.2, "3.2 1.6"),
    "path":    ("#e8662e", None, 0.7, "0.6 1.6"),
    "sea":     ("#1fa3bb", "#f3e6c4", 1.0, "4 2.5"),
}


def curve(p, q, rng, bend=.15, lines=None):
    (x1, y1), (x2, y2) = p, q
    b = rng.uniform(-bend, bend)
    cx, cy = (x1 + x2) / 2 - (y2 - y1) * b, (y1 + y2) / 2 + (x2 - x1) * b
    if lines is not None:
        t = np.linspace(0, 1, 40)[:, None]
        pts = (1 - t) ** 2 * np.array(p) + 2 * (1 - t) * t * np.array([cx, cy]) + t ** 2 * np.array(q)
        lines.append(LineString(pts))
    return f"M{x1:.1f},{y1:.1f} Q{cx:.1f},{cy:.1f} {x2:.1f},{y2:.1f}"


def stroke(d, kind, n=1):
    col, case, w, dash = ROAD[kind]
    w = w * (1 + 0.45 * math.log2(n))
    out = ""
    if case:
        out += f'<path d="{d}" fill="none" stroke="{case}" stroke-width="{w + 1.1:.2f}" stroke-linecap="round" opacity=".9"/>'
    out += (f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{w:.2f}" stroke-linecap="round"'
            + (f' stroke-dasharray="{dash}"' if dash else "") + "/>")
    if kind == "highway":  # two staggered rows of cobbles
        cw = w * .42
        for off, dash_off in ((-w * .23, 0), (w * .23, .8)):
            out += (f'<path d="{d}" fill="none" stroke="#efe4c9" stroke-width="{cw:.2f}" stroke-dasharray="1.1 .5" '
                    f'stroke-dashoffset="{dash_off}" transform="translate(0 {off:.2f})" opacity=".95"/>')
    if kind == "feeder":   # dusty edge
        out = f'<path d="{d}" fill="none" stroke="#e2c38f" stroke-width="{w + .9:.2f}" stroke-linecap="round" opacity=".7"/>' + out
    return out


def kingdom_harbors(g, kat, cont, keep):
    """One harbor per outside ecosystem, on the coast where the sea lane to it
    crosses the least land, away from town labels."""
    used = {b[2:] for _, b in g.edges() if b.startswith("K:")}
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


def road_network(pk, g, pos, kh, regions):
    """Roads as a network, not one line per dependency. Inside a region the
    towns, its border gates and its harbor are joined by a Euclidean minimum
    spanning tree (planar, so its roads never cross), with a direct road added
    only where the tree makes a dependency take a long detour. Between regions
    traffic passes through one gate per pair of neighbouring regions. Every
    dependency is routed over this network, and a road's class and width come
    from the traffic it carries."""
    weak = g.graph.get("weak", set())
    rs = sorted(regions)
    towns_of = {r: [n for n in pos if pk[n]["region"] == r] for r in rs}
    centre = {r: np.mean([pos[n] for n in towns_of[r]], axis=0) if towns_of[r] else
              np.array(regions[r].representative_point().coords[0]) for r in rs}
    adj = nx.Graph()
    adj.add_nodes_from(rs)
    for i, u in enumerate(rs):
        for v in rs[i + 1:]:
            if regions[u].buffer(1.5).intersection(regions[v].buffer(1.5)).area > 30:
                adj.add_edge(u, v, w=math.dist(centre[u], centre[v]))
    harbor_region = {k: min(rs, key=lambda r: regions[r].distance(Point(p))) for k, p in (kh or {}).items()}
    gates = {}
    def gate(u, v):
        key = tuple(sorted((u, v)))
        if key not in gates:
            border = regions[u].buffer(.8).intersection(regions[v].buffer(.8)).centroid if False else \
                regions[u].boundary.intersection(regions[v].buffer(1.5))
            mid = Point(*((centre[u] + centre[v]) / 2))
            p = border.interpolate(border.project(mid)) if not border.is_empty else mid
            gates[key] = (p.x, p.y)
        return "G:" + "|".join(key)
    demand = {r: [] for r in rs}   # region -> [(s, t, cross, weak)]
    def travel(a, ra, end, rb, w):
        route = nx.shortest_path(adj, ra, rb, weight="w") if nx.has_path(adj, ra, rb) else [ra, rb]
        stops = [a] + [gate(u, v) for u, v in zip(route, route[1:])] + [end]
        for r, s, t in zip(route, stops, stops[1:]):
            demand[r].append((s, t, True, w))
    sea = []
    for a, b in g.edges():
        ra, w = pk[a]["region"], (a, b) in weak
        if b.startswith("K:"):
            k = b[2:]
            travel(a, ra, "B:" + k, harbor_region[k], w)
            sea.append(k)
        elif pk[b]["region"] == ra:
            demand[ra].append((a, b, False, w))
        else:
            travel(a, ra, b, pk[b]["region"], w)
    def where(n):
        if n.startswith("B:"):
            return kh[n[2:]]
        if n.startswith("G:"):
            return gates[tuple(n[2:].split("|"))]
        return pos[n]
    edges = {}   # (a, b) sorted -> [cross uses, local uses, strong uses]
    for r in rs:
        dem = [d for d in demand[r] if d[0] != d[1]]
        terms = sorted({x for s, t, *_ in dem for x in (s, t)})
        if len(terms) < 2:
            continue
        reg = regions[r].buffer(3)
        G = nx.Graph()
        for i, u in enumerate(terms):
            for v in terms[i + 1:]:
                seg = LineString([where(u), where(v)])
                # a road that leaves its region costs more, so the tree hugs the land
                G.add_edge(u, v, w=seg.length * (1 + 4 * seg.difference(reg).length / max(seg.length, 1e-6)))
        T = nx.minimum_spanning_tree(G, weight="w")
        segs = {tuple(sorted(e)): LineString([where(e[0]), where(e[1])]) for e in T.edges()}
        # shortcuts for long detours, only where they cross no road and stay on the land
        for s, t, *_ in sorted(dem, key=lambda d: -nx.shortest_path_length(T, d[0], d[1], weight="w")
                                / max(math.dist(where(d[0]), where(d[1])), 1)):
            direct = math.dist(where(s), where(t))
            if nx.shortest_path_length(T, s, t, weight="w") < 2.2 * direct:
                continue
            seg = LineString([where(s), where(t)])
            if seg.difference(reg).length > 1 or any(
                    seg.crosses(o) and seg.intersection(o).distance(Point(where(s))) > .5
                    and seg.intersection(o).distance(Point(where(t))) > .5 for o in segs.values()):
                continue
            T.add_edge(s, t, w=seg.length)
            segs[tuple(sorted((s, t)))] = seg
        for s, t, cross, w in dem:
            path = nx.shortest_path(T, s, t, weight="w")
            for u, v in zip(path, path[1:]):
                e = edges.setdefault(tuple(sorted((u, v))), [0, 0, 0])
                e[0 if cross else 1] += 1
                e[2] += not w
    return edges, gates, where, sorted(set(sea))


def draw_roads(pk, g, pos, kat, rng, kh, regions, marks=()):
    edges, gates, where, sea = road_network(pk, g, pos, kh, regions)
    layers = {"sea": [], "highway": [], "feeder": [], "local": [], "path": []}
    lines = []
    for k in sea:
        if k in marks:
            continue
        layers["sea"].append(stroke(curve(kh[k], kat[k], rng, .06), "sea"))
    for (a, b), (cross, local, strong) in sorted(edges.items()):
        kind = ("highway" if cross >= 3 else "feeder") if cross else ("local" if strong else "path")
        layers[kind].append(stroke(curve(where(a), where(b), rng, .05, lines), kind, max(1, cross - 1) if kind == "highway" else 1))
    # the network is planar by construction; count what is left so a regression shows
    nodes = [Point(where(n)) for e in edges for n in e]
    STATS["crossings"] = 0
    junctions = []
    for i, l1 in enumerate(lines):
        for l2 in lines[i + 1:]:
            x = l1.intersection(l2)
            for pt in getattr(x, "geoms", [x]):
                if pt.geom_type == "Point" and all(pt.distance(nd) > 6 for nd in nodes):
                    STATS["crossings"] += 1
                    junctions.append(pt)
    marks = "".join(signpost(j.x, j.y, 8, 2) for j in junctions)
    used = {n for e in edges for n in e if n.startswith("G:")}
    marks += "".join(gate_icon(*gates[tuple(n[2:].split("|"))]) for n in sorted(used))
    return "".join("".join(layers[k]) for k in ("sea", "path", "local", "feeder", "highway")) + marks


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


def gate_icon(x, y):
    """Border gate: a stone arch where a highway crosses into the next region."""
    return (f'<path d="M{x - 4.5:.1f},{y + 2.5:.1f} v-5 a4.5,4.5 0 0 1 9,0 v5 h-2.4 v-4.6 a2.1,2.1 0 0 0 -4.2,0 v4.6Z" '
            f'fill="#d9cfbd" stroke="#4a3b2c" stroke-width=".6" stroke-linejoin="round"/>'
            f'<path d="M{x - 5.2:.1f},{y - 2.6:.1f} h10.4" stroke="#4a3b2c" stroke-width=".6"/>')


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


def legend(W, H, levels=(0.05, 0.2, 0.5, 1, 2)):
    x0, y0, w, h = W - 330, H - 254, 300, 224
    o = [f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="4" fill="#f4e7c6" stroke="{INK}" stroke-width="1" opacity=".95"/>',
         text(x0 + w / 2, y0 + 12, "LEGEND", 8, "deco", extra='letter-spacing="1.5"')]
    kinds = list(KIND_NAMES.items())
    for i, (k, lab) in enumerate(kinds):
        cx, cy = x0 + 18 + (i // 5) * 150, y0 + 30 + (i % 5) * 19
        o.append(icon(k, cx, cy + 4, 12 if k != "citadel" else 10, "active"))
        o.append(text(cx + 12, cy + 2, lab, 4.6, anchor="start"))
    ly = y0 + 128
    for i, (kind, lab) in enumerate([("highway", "Highway: the main way between regions"), ("local", "Road: within a region"),
                                     ("feeder", "Track: lighter traffic between regions"), ("path", "Footpath: optional extension (weak dep)"),
                                     ("sea", "Sea lane: from a harbor to an outside ecosystem")]):
        cx, cy = x0 + 10 + (i % 2) * 150, ly - 6 + (i // 2) * 9
        o.append(stroke(f"M{cx},{cy} h22", kind, 2 if kind in ("highway", "sea") else 1) + text(cx + 26, cy + 1.5, lab, 4.4, anchor="start"))
    o.append(text(x0 + 186, ly + 13, "Follow the roads from a town to reach", 4.4, anchor="start")
             + text(x0 + 186, ly + 18, "everything it depends on", 4.4, anchor="start"))
    o.append(icon("harbor", x0 + 21, ly + 25, 13, "active") + text(x0 + 36, ly + 23, "Harbor: the way to an outside ecosystem", 4.4, anchor="start"))
    o.append(gate_icon(x0 + 171, ly + 21) + text(x0 + 186, ly + 23, "Gate: where a road crosses a border", 4.4, anchor="start"))
    ly += 30
    o.append(icon("castle", x0 + 20, ly + 21, 11, "ruins") + text(x0 + 32, ly + 18, "Ruins: no longer developed", 4.6, anchor="start"))
    o.append(icon("wizard", x0 + 170, ly + 21, 11, "active") + text(x0 + 182, ly + 18, "The Wizard's Tower: where it all began", 4.6, anchor="start"))
    hy = ly + 36
    o.append(text(x0 + w / 2, hy, "Hearth fire: commits per day, last 6 months (or since founding)", 4.8, "it"))
    bounds = ["0"] + [f"{t:g}" for t in levels]
    sw = (w - 30) / len(HEAT)
    for i, c in enumerate(HEAT):
        cx = x0 + 15 + sw * (i + .5)
        o.append(f'<ellipse cx="{cx:.1f}" cy="{hy + 10:.1f}" rx="{sw * .42:.1f}" ry="5" fill="url(#heat{i})"/>')
        lab = f"< {levels[0]:g}" if i == 0 else f"≥ {levels[-1]:g}" if i == len(HEAT) - 1 else f"{bounds[i]}–{bounds[i + 1]}"
        o.append(text(cx, hy + 21, lab, 4.2))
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
    ap.add_argument("--iters", type=int, default=12000, help="annealing iterations per seed (0 = off)")
    a = ap.parse_args()
    cfg, pk, g, _ = load(a.config, a.inventory)
    W, H = SIZES[cfg.get("poster", {}).get("size", "A0")]
    if cfg.get("poster", {}).get("orientation") == "portrait":
        W, H = H, W
    if a.no_slots:
        cfg["optimize_slots"] = False
    pos, rat = best_layout(cfg, pk, g, W, H, tries=8 if not a.iters else 4, iters=a.iters)
    out = Path(a.out); out.mkdir(exist_ok=True)
    json.dump({"packages": pos, "regions": rat}, open(out / "layout.json", "w"), indent=1)
    svg = render(cfg, pk, g, pos, rat, W, H)
    (out / "map.svg").write_text(svg)
    import cairosvg
    cairosvg.svg2png(bytestring=svg.encode(), write_to=str(out / "map.png"), dpi=a.png_dpi)
    if not a.no_pdf:
        cairosvg.svg2pdf(bytestring=svg.encode(), write_to=str(out / "map.pdf"))
        add_links(out / "map.pdf", pk, pos, H)
    print(f"{len(pk)} packages, {g.number_of_edges()} roads, {STATS.get('crossings')} road crossings drawn -> {out}/map.svg")


if __name__ == "__main__":
    main()
