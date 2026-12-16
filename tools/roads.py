"""Roads: which dependencies become roads, and how they run over the land.

The contract of the map is: you can travel from town A to town B along the
roads, always onward and never doubling back at a junction, exactly when A
depends on B. Three steps keep that true without drawing one line per
dependency:

  1. reduce (render.reduce_deps): a dependency that a longer route already
     implies gets no road of its own.
  2. crossroads (here): when several towns depend on the same two or three
     towns, their roads meet at a signposted crossroads and part there, instead
     of running side by side and crossing each other.
  3. route (here): every road is laid over the finished land around towns and
     labels. Roads to the same destination join on the way like tributaries, so
     a junction only ever merges traffic bound for one place.
"""
import heapq, itertools, math

import networkx as nx
import numpy as np


# ───────────────────────── crossroads ─────────────────────────

def crossroads(g, full, max_fan=3):
    """Bundle roads through crossroads. Returns the road graph: g with nodes
    "X:1", "X:2", ... added, each standing for a set S of towns that all depend
    on every town of a set D (directly, or through hard dependencies); the roads
    S×D are replaced by S -> X and X -> D. Greedy, largest saving of roads first."""
    weak = set(g.graph.get("weak", ()))
    reach = {n: nx.descendants(full, n) for n in full}
    hard0 = nx.DiGraph(e for e in full.edges() if e not in full.graph.get("weak", ()))
    hard0.add_nodes_from(full)
    leads = {n: nx.descendants(hard0, n) | set(full.successors(n)) for n in full}
    r = g.copy()
    towns = sorted(n for n in g if not n.startswith("K:"))
    made = 0
    while True:
        best = None
        dests = [d for d in towns if r.in_degree(d) >= 2]
        for size in range(2, max_fan + 1):
            for D in itertools.combinations(dests, size):
                if any(a in reach[b] for a, b in itertools.permutations(D, 2)):
                    continue   # one of them already leads to the other
                S = [s for s in towns if s not in D and all(d in leads[s] for d in D) and any(r.has_edge(s, d) for d in D)]
                if len(S) < 2 or any(sum(r.has_edge(s, d) for s in S) < 2 for d in D):
                    continue
                saved = sum(r.has_edge(s, d) for s in S for d in D) - len(S) - len(D)
                key = (saved, -size, len(S))
                if saved >= 1 and (best is None or key > best[0]):
                    best = (key, S, D)
        if best is None:
            break
        made += 1
        x, (_, S, D) = f"X:{made}", best
        for s in S:
            old = [(s, d) for d in D if r.has_edge(s, d)]
            r.add_edge(s, x)
            if all(e in weak for e in old):
                weak.add((s, x))
            r.remove_edges_from(old)
        for d in D:
            r.add_edge(x, d)
        reach[x] = set(D).union(*(reach[d] for d in D))
        for s in r:
            if s != x and (s in S or reach.get(s, set()) & set(S)):
                reach[s] = reach[s] | {x}
        # a road to the crossroads is itself implied if another route leads there
        hard = nx.DiGraph(e for e in r.edges() if e not in weak)
        for s in S:
            via = hard if (s, x) not in weak else r
            if any(c != x and via.has_node(c) and nx.has_path(via, c, x) for c in list(via.successors(s)) if via.has_node(s)):
                r.remove_edge(s, x)
    r.graph["weak"] = {e for e in weak if r.has_edge(*e)}
    return r


# ───────────────────────── routing ─────────────────────────

BLOCK = 1e6      # cost of a cell no road may enter (the sea)
WALL = 120.0     # cost factor inside the footprint of a town the road does not serve
MERGE = 0.7      # cost factor along a road already built to the same destination;
#                  a side road joins it at about acos(MERGE) = 45 degrees
CROSS = 14.0     # cost (mm) of entering a cell beside a road to elsewhere; a crossing passes three
KIN = 90.0       # the same for a road that shares a town with this one: the two meet there and need never cross


class Roads:
    """Lays every road of the road graph over a grid of the land.

    Each road is a cheapest path from the town to what it depends on. All roads
    to one destination form a tree: a later road may end on an earlier one and
    share it from there, which is the only kind of junction. Joining is not
    allowed on the first stretch out of another town, so a junction never sits
    at a town's door and reads as a road through it."""

    def __init__(self, W, H, land, rng, step=2.5):
        import shapely
        self.step, self.nx, self.ny = step, int(W / step) + 2, int(H / step) + 2
        gx, gy = np.meshgrid(np.arange(self.nx) * step, np.arange(self.ny) * step)
        self.gx, self.gy = gx.ravel(), gy.ravel()
        inside = lambda geom: shapely.contains_xy(geom, self.gx, self.gy)
        # gentle hills make roads wander a little, as roads do
        base = 1 + .35 * _noise(self.ny, self.nx, rng, 60 / step).ravel()
        base[~inside(land.buffer(-10))] *= 1.6     # keep off the shore
        base[~inside(land.buffer(-3.5))] = BLOCK
        self.edge = ((gx == 0) | (gy == 0) | (gx == gx.max()) | (gy == gy.max())).ravel()
        base[self.edge] = BLOCK
        self.wet = set()                           # roads that found no way by land
        self.raw = base
        self.walls = base.copy()                   # raw, plus every footprint walled off
        self.foot, self.text, self.at = {}, {}, {}

    def cells(self, box, pad=0.0):
        x0, y0, x1, y1 = box
        return np.where((self.gx >= x0 - pad) & (self.gx <= x1 + pad) & (self.gy >= y0 - pad) & (self.gy <= y1 + pad))[0]

    def cell(self, p):
        return int(round(p[1] / self.step)) * self.nx + int(round(p[0] / self.step))

    def add_town(self, name, at, icon, text=None):
        """A town at anchor `at` with its icon box and label box (x0, y0, x1, y1).
        Roads to other places keep out of both; its own roads avoid its label."""
        self.at[name] = at
        boxes = [icon] + ([text] if text else [])
        self.foot[name] = np.unique(np.concatenate([self.cells(b, 2.0) for b in boxes]))
        self.text[name] = self.cells(text, 1.0) if text else np.array([], int)
        halo = np.unique(np.concatenate([self.cells(b, 8.0) for b in boxes]))
        ok = self.walls[halo] < BLOCK
        self.walls[halo[ok]] = np.maximum(self.walls[halo[ok]], self.raw[halo[ok]] * 1.5)
        ok = self.raw[self.foot[name]] < BLOCK
        self.walls[self.foot[name][ok]] = self.raw[self.foot[name][ok]] * WALL

    def soften(self, box, factor):
        """Make an area (a region's name, say) dearer to cross."""
        c = self.cells(box)
        for a in (self.raw, self.walls):
            a[c] = np.where(a[c] < BLOCK, a[c] * factor, a[c])

    # ── one road ──

    def _field(self, s, d):
        """Cost field for a road between towns s and d."""
        cost = self.walls.copy()
        for t in (s, d):
            f = self.foot[t]
            cost[f] = self.raw[f]
            cost[f] = np.where(cost[f] >= BLOCK, 3.0, cost[f])   # a town on the shore still has a way out
            cost[self.text[t]] = np.minimum(cost[self.text[t]] * 4, BLOCK / 2)
        return cost

    def _astar(self, cost, pen, src, term, goal):
        """Cheapest path from src to a cell of term (cell -> remaining cost)."""
        nx, step, diag = self.nx, self.step, self.step * math.sqrt(2)
        gi, gj = goal % nx, goal // nx
        moves = ((1, step), (-1, step), (nx, step), (-nx, step), (nx + 1, diag), (nx - 1, diag), (-nx + 1, diag), (-nx - 1, diag))
        h = lambda c: MERGE * step * math.hypot(c % nx - gi, c // nx - gj)
        g, came, done = {src: 0.0}, {}, set()
        heap = [(h(src), 0.0, src)]
        best, end = math.inf, None
        while heap:
            f, gc, c = heapq.heappop(heap)
            if f >= best:
                break
            if c in done:
                continue
            done.add(c)
            t = term.get(c)
            if t is not None:
                if gc + t < best:
                    best, end = gc + t, c
                continue
            cc = cost[c]
            for dc, dist in moves:
                v = c + dc
                cv = cost[v]
                if cv >= BLOCK:
                    continue
                ng = gc + dist * .5 * (cc + cv) + pen[v]
                if ng < g.get(v, math.inf):
                    g[v] = ng
                    came[v] = c
                    heapq.heappush(heap, (ng + h(v), ng, v))
        if end is None:
            return None, None
        path = [end]
        while path[-1] != src:
            path.append(came[path[-1]])
        return path[::-1], [g[c] for c in path[::-1]]

    # ── all roads ──

    def _penalty(self, t, s, d, where):
        """What it costs a road from s in the tree t (to d) to enter each cell,
        on account of the other roads laid so far."""
        pen = np.zeros(len(self.raw))
        # roads to elsewhere: dear to touch, so crossings are few and square
        pen[(self.core - t.core) > 0] += CROSS
        if t.private:   # nor along this destination's own roads where joining is not allowed
            pen[self._dilate(sorted(t.private), 1)] += CROSS
        kin = [o.paths[x] for o in self.trees.values() if o is not t for x in (s, d) if x in o.paths]
        kin += list(self.trees[s].paths.values()) if s in self.trees else []
        if kin:
            pen[self._dilate(np.concatenate(kin), 1)] += KIN
        for p in (where[s], where[d]) if s else (where[d],):   # all roads of a town meet at its door
            pen[np.hypot(self.gx - p[0], self.gy - p[1]) <= 14] = 0
        return pen

    def _dilate(self, cells, r):
        return np.unique((np.asarray(cells)[:, None] + np.array(
            [dj * self.nx + di for dj in range(-r, r + 1) for di in range(-r, r + 1)])[None, :]).ravel())

    def route(self, g, where, passes=3):
        """Route every road of g (towns, crossroads "X:", landmarks "K:") between
        the anchors `where`. Returns the trees: destination -> Tree."""
        weak = g.graph.get("weak", set())
        N = self.nx * self.ny
        self.core, self.wide = np.zeros(N, np.int16), np.zeros(N, np.int16)   # roads per cell, a little and well widened
        trees = self.trees = {}
        dests = sorted((d for d in g if g.in_degree(d)), key=lambda d: (-g.in_degree(d), d))

        def build(d):
            t = trees[d] = Tree(d, self.cell(where[d]), N)
            srcs = sorted(g.predecessors(d), key=lambda s: (-math.dist(where[s], where[d]), s))
            for s in srcs:
                cost = self._field(s, d)
                cost = np.where(((self.wide - t.wide) > 0) & (cost < BLOCK), cost * 1.3, cost)   # and kept at a distance
                pen = self._penalty(t, s, d, where)
                src = self.cell(where[s])
                term = {c: MERGE * t.togo[c] for c in t.open}
                term[t.root] = 0.0
                term.pop(src, None)
                path, gs = self._astar(cost.tolist(), pen.tolist(), src, term, t.root)
                if path is None:   # cut off by water (a neck of land too thin for a road): ford it
                    self.wet.add((s, d))
                    cost[(cost >= BLOCK) & ~self.edge] = 400.0
                    path, gs = self._astar(cost.tolist(), pen.tolist(), src, term, t.root)
                t.add(s, path, gs, self, (s, d) in weak)
                for arr, r, mine in ((self.core, 1, t.core), (self.wide, 3, t.wide)):
                    new = self._dilate(path, r)
                    new = new[mine[new] == 0]
                    mine[new] = 1
                    arr[new] += 1

        for it in range(passes):
            for d in dests:
                if d in trees:   # pull the tree up and lay it again, now that the others are known
                    self.core -= trees[d].core
                    self.wide -= trees[d].wide
                    del trees[d]
                build(d)
        return trees


    # ── geometry ──

    def geometry(self, trees, where):
        """Turn the cell paths into smooth lines. Returns every piece of every
        tree (see Tree.pieces) with "line": an (n, 2) array of points."""
        out = []
        for d, t in trees.items():
            ps = t.pieces()
            for p in ps:
                pts = [(self.gx[c], self.gy[c]) for c in p["cells"]]
                if p["src"]:
                    pts[0] = where[p["src"]]
                if p["next"] is None:
                    pts[-1] = where[d]
                # straightening must not cut across another road, so those stay dear here too
                field = self._field(p["src"] or d, d) + self._penalty(t, p["src"], d, where) / self.step
                p["ctrl"] = self._pull(np.array(pts, float), field)
            for p in ps:   # towns the piece must keep out of
                p["out"] = np.zeros(len(self.raw), bool)
                for n, f in self.foot.items():
                    if n not in (p["src"], d):
                        p["out"][f] = True
            for _ in range(4):
                for p in ps:
                    c = list(p["ctrl"]) + ([p["next"]["ctrl"][1]] if p["next"] else [])
                    p["line"] = _spline(np.array(c), p["src"] is None, p["next"] is not None)
                # rounding a corner cuts it, at worst into a town the path went around:
                # more points on such a piece make the curve keep closer to the path
                cut = [p for p in ps if p["out"][np.rint(p["line"][:, 1] / self.step).astype(int) * self.nx
                                                 + np.rint(p["line"][:, 0] / self.step).astype(int)].any()]
                if not cut:
                    break
                for p in cut:
                    c = p["ctrl"]
                    p["ctrl"] = np.concatenate([np.stack([c[:-1], (c[:-1] + c[1:]) / 2], 1).reshape(-1, 2), c[-1:]])
            for p in ps:
                del p["out"]
            out += ps
        return out

    def _cost(self, a, b, field):
        """Cost of the straight line a-b over a cost field."""
        n = max(int(math.dist(a, b) / (self.step / 2)), 1)
        t = (np.arange(n) + .5) / n
        x, y = a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])
        c = np.rint(y / self.step).astype(int) * self.nx + np.rint(x / self.step).astype(int)
        return float(field[c].sum() * math.dist(a, b) / n)

    def _pull(self, pts, field):
        """Pull a grid path taut: replace runs of cells by straight lines wherever
        that costs no more, so a road is not bent by the grid."""
        cum = np.concatenate([[0], np.cumsum([self._cost(pts[i], pts[i + 1], field) for i in range(len(pts) - 1)])])
        keep, i = [0], 0
        while i < len(pts) - 1:
            j = len(pts) - 1
            while j > i + 1 and self._cost(pts[i], pts[j], field) > 1.02 * (cum[j] - cum[i]) + .5:
                j = i + max((j - i) * 2 // 3, 1)
            keep.append(j)
            i = j
        return pts[keep]


def _spline(c, from_mid, to_mid, ds=2.0):
    """Quadratic B-spline through the control polygon c, sampled about every
    ds. It starts at c[0], or with from_mid at the middle of the first leg, and
    with to_mid it ends at the middle of the last leg. A side road given the
    main road's next point as its last control thus runs into it at a tangent."""
    mid = lambda i: (c[i] + c[i + 1]) / 2
    out = [mid(0) if from_mid else c[0]]
    for i in range(1, len(c) - 1):
        a, b = mid(i - 1), mid(i)
        if i == 1 and not from_mid:
            out.append(a)
        n = max(int((np.linalg.norm(c[i] - a) + np.linalg.norm(b - c[i])) / ds), 2)
        t = (np.arange(1, n + 1) / n)[:, None]
        out += list((1 - t) ** 2 * a + 2 * (1 - t) * t * c[i] + t ** 2 * b)
    if not to_mid:
        out.append(c[-1])
    out = np.array(out)
    keep = np.concatenate([[True], np.linalg.norm(np.diff(out, axis=0), axis=1) > 1e-6])
    return out[keep]


def crossings(pieces, where):
    """Where two roads cross without meeting: [(x, y, over piece, under piece)].
    The road carrying more goes over. All roads of a town meet at its door, and
    the pieces of one tree at their junctions: neither is a crossing."""
    from shapely.geometry import LineString, Point
    lines = [LineString(p["line"]) for p in pieces]
    ends = [{p["src"], p["dest"]} - {None} for p in pieces]
    found = []
    for i, a in enumerate(pieces):
        for j in range(i + 1, len(pieces)):
            b = pieces[j]
            if not lines[i].intersects(lines[j]):
                continue
            x = lines[i].intersection(lines[j])
            doors = [Point(where[t]) for t in ends[i] & ends[j]]
            for pt in getattr(x, "geoms", [x]):
                pt = pt.representative_point() if pt.geom_type != "Point" else pt
                if any(pt.distance(d) < 14 for d in doors):
                    continue
                if a["dest"] == b["dest"] and min(pt.distance(Point(l.coords[k])) for l in (lines[i], lines[j]) for k in (0, -1)) < 4:
                    continue
                over, under = (a, b) if (a["hard"], a["flow"]) >= (b["hard"], b["flow"]) else (b, a)
                found.append((pt.x, pt.y, over, under))
    out = []   # two branches run together into a junction: what crosses there crosses once
    for f in sorted(found, key=lambda f: (-f[2]["hard"], -f[2]["flow"], f[0], f[1])):
        if not any(math.dist(f[:2], o[:2]) < 5 and {f[2]["dest"], f[3]["dest"]} == {o[2]["dest"], o[3]["dest"]} for o in out):
            out.append(f)
    return out


def trespass(pieces, boxes):
    """Roads running through a town they do not serve: [(source or None,
    destination, town)]. boxes: town -> [(x0, y0, x1, y1), ...]."""
    out = []
    for p in pieces:
        x, y = p["line"][:, 0], p["line"][:, 1]
        for t, bs in boxes.items():
            if t in (p["src"], p["dest"]):
                continue
            if any(((x > x0) & (x < x1) & (y > y0) & (y < y1)).any() for x0, y0, x1, y1 in bs):
                out.append((p["src"], p["dest"], t))
    return out


class Tree:
    """All roads to one destination. Each source has its own path of cells,
    which ends at the destination or on a cell of an earlier path."""

    def __init__(self, dest, root, n):
        self.dest, self.root = dest, root
        self.paths, self.tail, self.weak = {}, {}, {}   # source -> cells; -> (source, index) it joins, or None; -> weak?
        self.open, self.togo = {}, {}                   # cell where a road may join -> (source, index); -> cost left
        self.private = set()                            # cells of first stretches, where none may
        self.core, self.wide = np.zeros(n, np.int16), np.zeros(n, np.int16)   # its cells, a little and well widened

    def add(self, s, path, gs, grid, weak):
        end = path[-1]
        self.paths[s], self.tail[s], self.weak[s] = path, self.open.get(end), weak
        total = gs[-1] + self.togo.get(end, 0.0)
        length = (len(path) - 1) * grid.step
        for i, c in enumerate(path[:-1]):
            if i * grid.step >= max(22.0, .3 * length) and c not in self.private:
                self.open.setdefault(c, (s, i))
                self.togo.setdefault(c, total - gs[i])
            elif c not in self.open:   # the first stretch out of a town is its own
                self.private.add(c)

    def pieces(self):
        """The tree cut at its junctions: a list of dicts with the piece's cells,
        how many roads it carries (flow), whether any of them is a hard
        dependency, its source if it starts at a town, and the piece it runs into."""
        cuts = {s: {0, len(p) - 1} for s, p in self.paths.items()}
        for s, tl in self.tail.items():
            if tl:
                cuts[tl[0]].add(tl[1])
        out = {}
        for s, p in self.paths.items():
            ks = sorted(cuts[s])
            for a, b in zip(ks, ks[1:]):
                out[(s, a)] = dict(cells=p[a:b + 1], flow=0, hard=False, src=s if a == 0 else None, dest=self.dest,
                                   next=(s, b) if b < len(p) - 1 else self.tail[s])
        for s in self.paths:
            k = (s, 0)
            while k:
                out[k]["flow"] += 1
                out[k]["hard"] |= not self.weak[s]
                k = out[k]["next"]
        for k, v in out.items():
            v["next"] = out[v["next"]] if v["next"] else None
        return list(out.values())


def _noise(h, w, rng, scale):
    """Smooth value noise in 0..1, features about `scale` cells across."""
    out = np.zeros((h, w))
    for o, amp in ((1, .65), (2, .35)):
        gh, gw = int(h / scale * o) + 2, int(w / scale * o) + 2
        grid = rng.random((gh, gw))
        ys, xs = np.linspace(0, gh - 1.001, h), np.linspace(0, gw - 1.001, w)
        y0, x0 = ys.astype(int), xs.astype(int)
        fy, fx = (ys - y0)[:, None], (xs - x0)[None, :]
        fy, fx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)
        a = grid[y0][:, x0] * (1 - fx) + grid[y0][:, x0 + 1] * fx
        b = grid[y0 + 1][:, x0] * (1 - fx) + grid[y0 + 1][:, x0 + 1] * fx
        out += amp * (a * (1 - fy) + b * fy)
    return out
