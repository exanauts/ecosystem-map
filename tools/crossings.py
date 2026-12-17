"""Layout optimization for the map: few road crossings, no road through a town.

The drawn roads are routed over the finished land (tools/roads.py), which is
too slow to redo inside an optimizer, so the layout is scored on their
straight-line skeleton: one segment per road, from a town to the town,
crossroads or landmark it leads to.

  * a crossing is a proper intersection of two segments that share no end;
  * a road runs through a town when its segment cuts the footprint (icon,
    label and note) of a town at neither end.

`arrange` anneals many layouts side by side in one numpy batch. The renderer
uses it twice: on every assignment of regions to anchor slots, since that
decides most crossings and no cheap proxy predicts it, and then on the best
few assignments from several starts each.
"""
import itertools, math

import networkx as nx
import numpy as np

# what each blemish of a layout costs, in crossings
SWAP = .3   # share of moves that swap two towns
# a crossing is worth about 125 mm of road; length counts more than proportionally (LONG), so one
# 500 mm road costs far more than two of 250 mm; roads that may not share pay for every mm they run
# close and parallel, roads that may share earn a little where they align (they will become one)
COST = dict(cross=2.0, length=.003, fork=.4, through=1.0, radius=.01, region=.02, sub=1.0, overlap=.03, obstacle=.15,
            parallel=.005, together=.002)
LONG = 600.0   # mm: a road this long costs twice its length
NEAR = 40.0    # mm: how close counts as side by side


# ───────────────────────── geometry ─────────────────────────

# ───────────────────────── skeleton ─────────────────────────

class Skeleton:
    """Precomputed edge lists so evaluating a layout is a few numpy calls.

    Points are the towns (sorted by name), then the crossroads, then the
    landmarks reached by road; the first two groups move, landmarks are fixed."""

    def __init__(self, pk, g, full=None):
        self.names = sorted(pk)
        self.cross = sorted(n for n in g if n.startswith("X:"))
        self.kings = sorted({b[2:] for _, b in g.edges() if b.startswith("K:")})
        self.idx = {n: i for i, n in enumerate(self.names + self.cross + ["K:" + k for k in self.kings])}
        self.n, self.m = len(self.names), len(self.names) + len(self.cross)
        self.region = [pk[n]["region"] for n in self.names]
        subs = {}
        for i, n in enumerate(self.names):
            if pk[n].get("sub"):
                subs.setdefault(pk[n]["sub"], []).append(i)
        self.subs = [np.array(v) for v in subs.values() if len(v) > 1]
        self.sub_others = [np.array([i for i in range(self.n) if self.region[i] == self.region[m[0]] and i not in set(m)], int)
                           for m in self.subs]
        self.regions = sorted(set(self.region))
        weak = g.graph.get("weak", set())
        edges = sorted((self.idx[a], self.idx[b], (a, b) in weak) for a, b in g.edges())
        self.a = np.array([e[0] for e in edges], int)
        self.b = np.array([e[1] for e in edges], int)
        self.w = np.array([.5 if e[2] else 1. for e in edges])   # a footpath weighs half a road
        ids = np.stack([self.a, self.b], 1)
        self.share = (ids[:, None, :, None] == ids[None, :, None, :]).any((2, 3))   # pairs with a common end
        # pairs that may share a stretch of road (see roads.Network.compatible): side by side, they become one
        full = full if full is not None else g
        fw = full.graph.get("weak", set())
        hardg = nx.DiGraph(e for e in full.edges() if e not in fw)
        hardg.add_nodes_from(full)
        dany = {n: nx.descendants(full, n) for n in full}
        dhard = {n: nx.descendants(hardg, n) for n in full}
        E = len(edges)
        names = self.names + self.cross + ["K:" + k for k in self.kings]
        self.compat = np.zeros((E, E), bool)
        for i, (a1, b1, w1) in enumerate(edges):
            for j, (a2, b2, w2) in enumerate(edges):
                s1, d1, s2, d2 = names[a1], names[b1], names[a2], names[b2]
                dep = dhard if not (w1 or w2) else dany
                self.compat[i, j] = i != j and s1 != d2 and s2 != d1 and (d1 == d2 or d2 in dep.get(s1, ())) and (d1 == d2 or d1 in dep.get(s2, ()))
        self.pw = (self.w[:, None] * self.w[None, :] * np.where(self.compat, -COST["together"], COST["parallel"])
                   * ~(self.share & ~self.compat)).astype(np.float32)
        # what a crossing weighs: a footpath is a thin dotted line, crossing one is less of a blot
        # two roads that may share need not cross where their straight lines do: the routed roads join and part instead
        self.xw = (self.w[:, None] * self.w[None, :] * ~self.share * np.where(self.compat, .15, 1.)).astype(np.float32)
        # roads at one town that would run on top of each other: two roads out of it, or one in and one
        # out (roads into it merge, that is fine). At a crossroads in and out must be on opposite sides.
        # Rows of (town, far end of one road, far end of the other, largest cosine of the angle allowed).
        fork = []
        for v in range(self.m):
            inc = [(e, self.b[e] == v) for e in np.where((self.a == v) | (self.b == v))[0]]
            for i, (e1, in1) in enumerate(inc):
                for e2, in2 in inc[i + 1:]:
                    if not (in1 and in2):
                        far = lambda e: self.a[e] if self.b[e] == v else self.b[e]
                        fork.append((v, far(e1), far(e2), .1 if v >= self.n and in1 != in2 else .77))
        self.fork = np.array(fork).reshape(-1, 4)
        self.neigh = [np.array(sorted({self.idx[x] for x in list(g.successors(c)) + list(g.predecessors(c))}), int) for c in self.cross]


# ───────────────────────── trunks ─────────────────────────

def crossroads(g, full, max_fan=3):
    """A stand-in for trunks in the layout search, where roads are straight lines.
    Bundle roads through crossroads. Returns the road graph: g with nodes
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



# ───────────────────────── annealing ─────────────────────────

def arrange(sk, anchors, kat, boxes, bounds, rng, iters, fixed=None, start=None, T0=2.0, T1=0.04, size=(1.0, 1.0)):
    """Anneal many layouts at once (one numpy batch), moving one point at a
    time and re-scoring only what that point touches. A layout costs its road
    crossings, plus roads passing through a foreign town's footprint, footprints
    overlapping, towns straying from their region or subregion, and road length.

    Real footprints fill most of a region, and annealing them at full size
    jams before the roads untangle. So footprints start small and grow:
    `size` is their scale at the start and from 70% of the run on.

    anchors: (B, regions, 2), one arrangement of the regions per layout;
    kat: (B, landmarks, 2); boxes: (top, bot, hw) per moving point and fixed
    obstacle rows (x, y, top, bot, hw), shared or one set per layout;
    fixed: {point index: (x, y)}.
    Returns the points (B, m, 2) and each layout's cost and crossings."""
    n, m, B = sk.n, sk.m, len(anchors)
    f32 = lambda a: np.asarray(a, np.float32)
    top, bot, hw0, obstacles = map(f32, boxes)
    anchors, kat = f32(anchors), f32(kat)
    off, hh0 = (bot - top) / 2, (top + bot) / 2
    (xmin, xmax), (ymin, ymax) = bounds
    reg = np.array([sk.regions.index(r) for r in sk.region])
    cen = anchors[:, reg]                                               # B,n,2
    area = 4 * hw0[:n] * hh0[:n]
    room = lambda ids: math.sqrt(1.7 * area[ids].sum() / math.pi) + 8   # radius of a disc that holds these footprints loosely
    rrad = f32([room(reg == r) for r in range(len(sk.regions))])        # per region
    rad = rrad[reg]
    Y = f32(np.concatenate([cen + rng.normal(0, 35, (B, n, 2)), np.zeros((B, m - n, 2)), kat], 1))
    for i, nb in enumerate(sk.neigh):
        Y[:, n + i] = Y[:, nb[nb < n]].mean(1)
    if start is not None:
        Y[:, :m] = start
    for i, p in (fixed or {}).items():
        Y[:, i] = p
    inc = [np.where((sk.a == i) | (sk.b == i))[0] for i in range(m)]
    ends = [(np.arange(n)[None, :] == sk.a[es][:, None]) | (np.arange(n)[None, :] == sk.b[es][:, None]) for es in inc]
    rest = [np.setdiff1d(np.arange(len(sk.a)), es) for es in inc]
    sub_of = {i: k for k, mem in enumerate(sk.subs) for i in mem}
    sub_reg = [reg[mem[0]] for mem in sk.subs]
    sub_rad = [room(mem) for mem in sk.subs]
    sq, w = hh0[:n] / hw0[:n], f32(sk.w)
    obstacles = obstacles.reshape(-1, obstacles.shape[-2], 5)           # per layout, or shared
    ox_, oy_, ot_, ob_, oh_ = (obstacles[..., j] for j in range(5))
    oc, ohh = oy_ + (ob_ - ot_) / 2, (ot_ + ob_) / 2
    hw, hh = hw0, hh0

    def seg_dist(px, py, ax, ay, bx, by):
        """Distance from points p to segments a-b (broadcast, by component)."""
        dx, dy = bx - ax, by - ay
        t = np.clip(((px - ax) * dx + (py - ay) * dy) / np.maximum(dx * dx + dy * dy, 1e-9), 0, 1)
        return np.hypot(ax + t * dx - px, ay + t * dy - py)

    def hits(es):
        """Proper intersections of the roads es with every road: (B, k, E)."""
        ax, ay, bx, by = Y[:, sk.a[es], 0, None], Y[:, sk.a[es], 1, None], Y[:, sk.b[es], 0, None], Y[:, sk.b[es], 1, None]
        cx_, cy_, dx_, dy_ = Y[:, None, sk.a, 0], Y[:, None, sk.a, 1], Y[:, None, sk.b, 0], Y[:, None, sk.b, 1]
        ux, uy, vx, vy = bx - ax, by - ay, dx_ - cx_, dy_ - cy_
        h = (ux * (cy_ - ay) - uy * (cx_ - ax)) * (ux * (dy_ - ay) - uy * (dx_ - ax)) < 0
        h &= (vx * (ay - cy_) - vy * (ax - cx_)) * (vx * (by - cy_) - vy * (bx - cx_)) < 0
        return h * sk.xw[es]

    def side(es, ax, ay, bx, by, L):
        """Roads es against every road: close, parallel running, priced by sk.pw."""
        cx_, cy_, dx_, dy_ = Y[:, None, sk.a, 0], Y[:, None, sk.a, 1], Y[:, None, sk.b, 0], Y[:, None, sk.b, 1]
        ux, uy = (bx - ax)[..., None], (by - ay)[..., None]
        vx, vy = dx_ - cx_, dy_ - cy_
        Lu, Lv = L[..., None], np.hypot(vx, vy)
        cos2 = (ux * vx + uy * vy) ** 2 / np.maximum(Lu * Lu * Lv * Lv, 1e-6)
        close = 0
        for t in (.2, .5, .8):   # how near the other road runs to this one, sampled along it
            d = seg_dist(cx_ + t * vx, cy_ + t * vy, ax[..., None], ay[..., None], bx[..., None], by[..., None])
            close = close + np.clip(1 - d / NEAR, 0, None) / 3
        return (sk.pw[es] * cos2 * close * np.minimum(Lu, Lv)).sum((1, 2))

    fv, f1, f2 = (sk.fork[:, j].astype(int) for j in range(3))
    fc = f32(sk.fork[:, 3])
    fork_of = [np.where((fv == i) | (f1 == i) | (f2 == i))[0] for i in range(m)]

    def beyond(k, ids):
        """Subregion k must lie on the outer side of its region, so it can reach
        the coast or a border: how far the towns ids (others of the region) lie
        beyond it, seen from the region's anchor."""
        mem = sk.subs[k]
        a0 = anchors[:, sub_reg[k]]
        c0 = Y[:, mem].mean(1)
        u = c0 - a0
        u = u / np.maximum(np.hypot(u[:, 0], u[:, 1]), 1e-6)[:, None]                                    # B,2
        depth = ((Y[:, mem] - a0[:, None]) * u[:, None]).sum(2).min(1)
        reach = np.hypot(Y[:, mem, 0] - c0[:, None, 0], Y[:, mem, 1] - c0[:, None, 1]).max(1)
        o = Y[:, ids] - a0[:, None]
        lat = np.abs(o[..., 0] * -u[:, None, 1] + o[..., 1] * u[:, None, 0] - ((c0 - a0) * np.stack([-u[:, 1], u[:, 0]], 1)).sum(1)[:, None])
        return (np.clip((o * u[:, None]).sum(2) - depth[:, None] + 10, 0, None) ** 2 * (lat < reach[:, None] + 20)).sum(1)

    def local(i):
        """Every cost term that moving point i changes: (cost, crossings)."""
        es = inc[i]
        x = COST["cross"] * hits(es).sum((1, 2))
        ax, ay, bx, by = Y[:, sk.a[es], 0], Y[:, sk.a[es], 1], Y[:, sk.b[es], 0], Y[:, sk.b[es], 1]      # B,k
        L = np.hypot(ax - bx, ay - by)
        c = x + COST["length"] * (L * (1 + L / LONG) * w[es]).sum(1)
        c += side(es, ax, ay, bx, by, L)
        k = fork_of[i]   # roads out of one town too close in direction to tell apart
        ux, uy, vx, vy = Y[:, f1[k], 0] - Y[:, fv[k], 0], Y[:, f1[k], 1] - Y[:, fv[k], 1], Y[:, f2[k], 0] - Y[:, fv[k], 0], Y[:, f2[k], 1] - Y[:, fv[k], 1]
        cos = (ux * vx + uy * vy) / np.maximum(np.hypot(ux, uy) * np.hypot(vx, vy), 1e-6)
        c += COST["fork"] * (np.clip((cos - fc[k]) / (1 - fc[k]), 0, None) ** 2).sum(1)
        # the roads of i through other towns' footprints: squash each footprint to a circle of radius hh
        mx, my = Y[:, None, :n, 0] * sq, Y[:, None, :n, 1] + off[:n]                                     # B,1,n
        d = seg_dist(mx, my, ax[:, :, None] * sq, ay[:, :, None], bx[:, :, None] * sq, by[:, :, None])   # B,k,n
        c += COST["through"] * (np.clip(1 - d / hh[:n], 0, None) * ~ends[i]).sum((1, 2))
        X_, Y_ = Y[:, i, 0], Y[:, i, 1] + off[i]
        if i < n:   # and the other roads through the footprint of i
            r = rest[i]
            d = seg_dist((X_ * sq[i])[:, None], Y_[:, None], Y[:, sk.a[r], 0] * sq[i], Y[:, sk.a[r], 1], Y[:, sk.b[r], 0] * sq[i], Y[:, sk.b[r], 1])
            c += COST["through"] * np.clip(1 - d / hh[i], 0, None).sum(1)
            # in its region: around the anchor, and nearer to it than to any other, allowing for the regions' sizes
            own = np.hypot(Y[:, i, 0] - cen[:, i, 0], Y[:, i, 1] - cen[:, i, 1])
            c += COST["radius"] * np.clip(own - rad[i], 0, None) ** 2
            da = np.hypot(Y[:, i, None, 0] - anchors[..., 0], Y[:, i, None, 1] - anchors[..., 1]) - rrad
            da[:, reg[i]] = 1e9
            c += COST["region"] * np.clip(own - rad[i] - da.min(1) + 25, 0, None) ** 2
            for k, mem in enumerate(sk.subs):                           # subregions hold together, others keep out
                if sub_of.get(i) == k:
                    c0 = Y[:, mem].mean(1)
                    dm = np.hypot(Y[:, mem, 0] - c0[:, None, 0], Y[:, mem, 1] - c0[:, None, 1])
                    do = np.hypot(Y[:, sk.sub_others[k], 0] - c0[:, None, 0], Y[:, sk.sub_others[k], 1] - c0[:, None, 1])
                    c += COST["sub"] * .0125 * (np.clip(dm - sub_rad[k], 0, None) ** 2).sum(1)
                    c += COST["sub"] * .05 * (np.clip(dm.max(1)[:, None] + 18 - do, 0, None) ** 2).sum(1)
                    c += COST["sub"] * .025 * beyond(k, sk.sub_others[k])
                    # ... which needs it well off the middle of the region, or "outer side" means nothing
                    a0 = anchors[:, sub_reg[k]]
                    c += COST["sub"] * .0125 * len(mem) * np.clip(.55 * rrad[sub_reg[k]] - np.hypot(c0[:, 0] - a0[:, 0], c0[:, 1] - a0[:, 1]), 0, None) ** 2
                elif reg[i] == sub_reg[k]:
                    c0 = Y[:, mem].mean(1)
                    reach = np.hypot(Y[:, mem, 0] - c0[:, None, 0], Y[:, mem, 1] - c0[:, None, 1]).max(1)
                    c += COST["sub"] * .05 * np.clip(reach + 18 - np.hypot(Y[:, i, 0] - c0[:, 0], Y[:, i, 1] - c0[:, 1]), 0, None) ** 2
                    c += COST["sub"] * .025 * beyond(k, [i])
        # footprints apart, and off the region names and poster furniture
        ox = hw[i] + hw[None, :] - np.abs(X_[:, None] - Y[:, :m, 0])
        oy = hh[i] + hh[None, :] - np.abs(Y_[:, None] - (Y[:, :m, 1] + off))
        ov = np.clip(np.minimum(ox, oy), 0, None)
        ov[:, i] = 0
        c += COST["overlap"] * (ov ** 2).sum(1)
        ov = np.clip(np.minimum(hw[i] + oh_ - np.abs(X_[:, None] - ox_), hh[i] + ohh - np.abs(Y_[:, None] - oc)), 0, None)
        c += COST["obstacle"] * (ov ** 2).sum(1)
        return c, x

    def total():
        cross = (hits(np.arange(len(sk.a))) > 0).sum((1, 2)) // 2
        cost = COST["cross"] * hits(np.arange(len(sk.a))).sum((1, 2)) / 2
        for i in range(m):   # every other term is seen from both of its ends
            c, x = local(i)
            cost += (c - x) / 2
        return cost, cross

    free = [i for i in range(m) if i not in (fixed or {})]
    mates = [np.array([j for j in free if j < n and j != i and reg[j] == reg[i]], int) if i < n else [] for i in range(m)]
    for it in range(iters):
        f = it / iters
        Tb = np.full(B, T0 * (T1 / T0) ** f)
        grow = size[0] + (size[1] - size[0]) * min(f / .7, 1)
        hw, hh = hw0 * grow, hh0 * grow
        i = free[rng.integers(len(free))]
        if i < n and len(mates[i]) and rng.random() < SWAP:
            # two towns of a region change places: the one move that untangles roads in a full region,
            # where a town cannot leave its spot because every other spot is taken
            j = mates[i][rng.integers(len(mates[i]))]
            oi, oj = Y[:, i].copy(), Y[:, j].copy()
            c0 = local(i)[0] + local(j)[0]
            Y[:, i], Y[:, j] = oj, oi
            c1 = local(i)[0] + local(j)[0]
            back = ~((c1 < c0) | (rng.random(B) < np.exp(np.minimum((c0 - c1) / Tb, 0))))
            Y[back, i], Y[back, j] = oi[back], oj[back]
            continue
        old = Y[:, i].copy()
        c0, _ = local(i)
        step = old + f32(rng.normal(0, 1, (B, 2)) * (3 + 14 * np.minimum(Tb, 2))[:, None])
        if i < n:   # now and then, anywhere in the region
            jump = rng.random(B) < .15
            step[jump] = (cen[:, i] + f32(rng.normal(0, .45 * rad[i], (B, 2))))[jump]
        step[:, 0] = np.clip(step[:, 0], xmin, xmax); step[:, 1] = np.clip(step[:, 1], ymin, ymax)
        Y[:, i] = step
        c1, _ = local(i)
        back = ~((c1 < c0) | (rng.random(B) < np.exp(np.minimum((c0 - c1) / Tb, 0))))
        Y[back, i] = old[back]
    hw, hh = hw0 * size[1], hh0 * size[1]
    cost, cross = total()
    return Y[:, :m].astype(float), cost, cross


def kingdom_slots(rpos, kingdom_slots, users, pinned=()):
    """Each outside ecosystem takes the sea slot nearest the towns that use it
    (`users`: kingdom -> {region: weight}); exact, by trying every assignment."""
    kings = sorted(k for k in kingdom_slots if k not in pinned)
    free = [kingdom_slots[k] for k in kings]
    C = np.array([[sum(w * math.dist(p, rpos[r]) for r, w in users.get(k, {}).items()) for p in free] for k in kings])
    perms = np.array(list(itertools.permutations(range(len(free)))))
    best = perms[C[np.arange(len(kings)), perms].sum(1).argmin()] if len(kings) else []
    return dict({k: kingdom_slots[k] for k in pinned}, **{k: free[j] for k, j in zip(kings, best)})


def declutter(X, boxes, bounds, iters=400, gap=3.0, obstacles_too=False, fixed=()):
    """Push apart town footprints that still touch after annealing.

    Each overlapping pair moves apart along the axis of least penetration;
    obstacles (rows past the towns) stay put. Moves are small, so the road
    skeleton and its crossings are essentially unchanged.
    """
    X = X.copy()
    n = len(X)
    top, bot, hw, obstacles = boxes
    (xmin, xmax), (ymin, ymax) = bounds
    for _ in range(iters):
        Y = np.vstack([X, obstacles[:, :2]])
        T = np.concatenate([top, obstacles[:, 2]])
        B = np.concatenate([bot, obstacles[:, 3]])
        H = np.concatenate([hw, obstacles[:, 4]])
        moved = False
        D = np.zeros_like(X)
        for i in range(n):
            for j in range(i + 1, len(Y) if obstacles_too else n):
                ox = min(Y[i, 0] + H[i], Y[j, 0] + H[j]) - max(Y[i, 0] - H[i], Y[j, 0] - H[j]) + gap
                oy = min(Y[i, 1] + B[i], Y[j, 1] + B[j]) - max(Y[i, 1] - T[i], Y[j, 1] - T[j]) + gap
                if ox <= 0 or oy <= 0:
                    continue
                moved = True
                if ox < oy:
                    v = np.array([np.sign(Y[i, 0] - Y[j, 0]) or 1.0, 0.0]) * ox
                else:
                    v = np.array([0.0, np.sign(Y[i, 1] - Y[j, 1]) or 1.0]) * oy
                if j < n:
                    D[i] += v / 4; D[j] -= v / 4
                else:
                    D[i] += v / 2
        if not moved:
            break
        D[list(fixed)] = 0
        X += np.clip(D, -4, 4)
        X[:, 0] = np.clip(X[:, 0], xmin, xmax)
        X[:, 1] = np.clip(X[:, 1], ymin, ymax)
    return X
