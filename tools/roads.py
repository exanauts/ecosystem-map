"""Roads: how the dependencies become a road network over the land.

The contract of the map is: you can travel from town A to town B along the
roads, always onward and never doubling back at a junction, exactly when A
depends on B. Roads that travel by a footpath somewhere only promise an
optional dependency.

  1. reduce (render.reduce_deps): a dependency that a longer route already
     implies gets no road of its own.
  2. grow (Network.route): every remaining dependency is a traveller from its
     town to the town it needs. Travellers are routed again and again over the
     land, like footpaths worn across a meadow. A track another traveller may
     share is cheap to walk on; one it may not share is dear to walk beside,
     the more so the closer and the more parallel, and cheap to cross squarely.
  3. the sharing rule: a stretch of road may carry several travellers when
     every town that can reach the stretch depends on every town it leads to.
     Merges toward one town, stems out of one town that fork later, footpath
     spurs off a road and trunks shared by a group of towns are all cases of
     it. A fork in open country carries a signpost.
  4. check (Network.check): the drawn network is walked from every town and
     what it reaches is compared with the dependency data. A false or missing
     route stops the render.
"""
import heapq, math

import networkx as nx
import numpy as np

BLOCK = 1e6      # cost of a cell no road may enter (the sea)
WALL = 120.0     # cost factor inside the footprint of a town the road does not serve
MERGE = 0.6      # cost factor along a track the traveller may share; a side road joins at about acos(MERGE) = 53 degrees
CROSS = 20.0      # cost (mm) of each cell beside a track it may not share: a square crossing passes about three
APART = (2.2, 16.0)   # per mm, running exactly parallel on a track it may not share; Gaussian falloff (mm): about 40 mm of reach
BESIDE = (1.2, 9.0)   # the same for a track it may share, at short range: join it, do not run beside it
DOOR = 18.0      # all roads of a town meet within this of it; no junction lies closer to a town
SMOOTH = 6.0     # mm: the drawn line is the walked track, smoothed (a bend radius of roughly twice this)

AXES = ((1, 0), (0, 1), (1, 1), (-1, 1))   # move directions up to sign; the third and fourth are diagonals


class Network:
    """The grid the roads are grown on, and the network grown on it.

    Each cell a traveller walks is a node. Where travellers share, they share
    the node; a crossing is two nodes in one cell. Cells near a town are the
    town itself, so all roads of a town meet at its door."""

    def __init__(self, W, H, land, rng, step=2.5, relief=None):
        import shapely
        self.step, self.nx, self.ny = step, int(W / step) + 2, int(H / step) + 2
        gx, gy = np.meshgrid(np.arange(self.nx) * step, np.arange(self.ny) * step)
        self.gx, self.gy = gx.ravel(), gy.ravel()
        inside = lambda geom: shapely.contains_xy(geom, self.gx, self.gy)
        if relief is None:   # gentle noise, so roads wander a little
            relief = .35 * _noise(self.ny, self.nx, rng, 60 / step).ravel()
        base = 1 + np.asarray(relief, float).ravel()
        base[~inside(land.buffer(-10))] *= 1.6     # keep off the shore
        base[~inside(land.buffer(-3.5))] = BLOCK
        self.edge = ((gx == 0) | (gy == 0) | (gx == gx.max()) | (gy == gy.max())).ravel()
        base[self.edge] = BLOCK
        self.wet = set()                           # roads that found no way by land
        self.raw = base
        self.walls = base.copy()                   # raw, plus every footprint walled off
        self.foot, self.text, self.at, self.door_r = {}, {}, {}, {}

    def cells(self, box, pad=0.0):
        x0, y0, x1, y1 = box
        return np.where((self.gx >= x0 - pad) & (self.gx <= x1 + pad) & (self.gy >= y0 - pad) & (self.gy <= y1 + pad))[0]

    def cell(self, p):
        return int(round(p[1] / self.step)) * self.nx + int(round(p[0] / self.step))

    def xy(self, c):
        return (float(self.gx[c]), float(self.gy[c]))

    def add_town(self, name, at, icon, text=None):
        """A town at anchor `at` with its icon box and label box (x0, y0, x1, y1).
        Roads to other places keep out of both; its own roads avoid its label."""
        self.at[name] = at
        self.door_r[name] = max(DOOR, .6 * (icon[2] - icon[0]) + 4)   # a big town has a wide door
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

    def _field(self, s, d):
        """Cost field for a road between towns s and d."""
        cost = self.walls.copy()
        for t in (s, d):
            f = self.foot[t]
            cost[f] = self.raw[f]
            cost[f] = np.where(cost[f] >= BLOCK, 3.0, cost[f])   # a town on the shore still has a way out
            cost[f] = np.where(cost[f] < BLOCK, cost[f] * 3, cost[f])   # its roads come to its door, not over its roof
            cost[self.text[t]] = np.minimum(cost[self.text[t]] * 4, BLOCK / 2)
        return cost

    def _near(self, p, r):
        return np.hypot(self.gx - p[0], self.gy - p[1]) <= r

    # ───────────── dependencies ─────────────

    def _deps(self, g, full):
        """Bit masks: what each town depends on, at all and by hard dependencies
        alone, and the reverse (who depends on it)."""
        names = sorted(set(full) | set(g))
        self.bit = {n: 1 << i for i, n in enumerate(names)}
        self.names = names
        fw = full.graph.get("weak", set())
        hard = nx.DiGraph(e for e in full.edges() if e not in fw)
        hard.add_nodes_from(full)
        mask = lambda ns: sum(self.bit[x] for x in ns)
        self.any = {n: mask(nx.descendants(full, n)) if n in full else 0 for n in names}
        self.hard = {n: mask(nx.descendants(hard, n)) if n in hard else 0 for n in names}
        self.need_any = {n: mask(nx.ancestors(full, n)) if n in full else 0 for n in names}
        self.need_hard = {n: mask(nx.ancestors(hard, n)) if n in hard else 0 for n in names}

    def compatible(self, a, b):
        """May travellers a and b ever share a stretch: does each one's town
        depend on the other's destination (by hard dependencies, if both are hard)?"""
        (s1, d1, h1), (s2, d2, h2) = a, b
        dep = self.hard if h1 and h2 else self.any
        return (d2 == d1 or self.bit[d2] & dep[s1]) and (d1 == d2 or self.bit[d1] & dep[s2]) and s1 != d2 and s2 != d1

    # ───────────── the network ─────────────

    def _reach(self):
        """For every node of the network: the towns it reaches and that reach it,
        over any road and over roads alone. Nodes: town names and group ids."""
        succ, pred = {}, {}
        for p in self.path:
            if p is None:
                continue
            for a, b in zip(p, p[1:]):
                succ.setdefault(a, set()).add(b)
                pred.setdefault(b, set()).add(a)
                succ.setdefault(b, set()); pred.setdefault(a, set())
        nodes = list(succ)
        indeg = {n: len(pred[n]) for n in nodes}
        order, stack = [], [n for n in nodes if indeg[n] == 0]
        while stack:
            n = stack.pop()
            order.append(n)
            for m in succ[n]:
                indeg[m] -= 1
                if indeg[m] == 0:
                    stack.append(m)
        if len(order) < len(nodes):   # a cycle: go by strongly connected components
            G = nx.DiGraph([(a, b) for a in succ for b in succ[a]])
            G.add_nodes_from(nodes)
            C = nx.condensation(G)
            comp = C.graph["mapping"]
            order = [n for c in nx.topological_sort(C) for n in C.nodes[c]["members"]]
        else:
            comp = None
        own = lambda n: self.bit.get(n, 0) if isinstance(n, str) else 0
        is_hard = lambda n: isinstance(n, str) or self.ghard(n)
        Da, Dh, Ua, Uh = {}, {}, {}, {}
        for _ in range(2 if comp else 1):   # a cycle needs a second sweep
            for n in reversed(order):
                a, h = own(n), own(n)
                for m in succ[n]:
                    a |= Da.get(m, 0)
                    if is_hard(m):
                        h |= Dh.get(m, 0)
                Da[n], Dh[n] = a, (h if is_hard(n) else 0)
                Dh.setdefault(("if", n), 0)
                Dh[("if", n)] = h
            for n in order:
                a, h = own(n), own(n)
                for m in pred[n]:
                    a |= Ua.get(m, 0)
                    if is_hard(m):
                        h |= Uh.get(m, 0)
                Ua[n], Uh[n] = a, (h if is_hard(n) else 0)
                Uh[("if", n)] = h
        return Da, Dh, Ua, Uh, succ, pred

    def ghard(self, gid):
        return any(self.routes[r][2] for r in self.groutes[gid])

    def violations(self, D=None):
        """False routes in the network: (town, town it reaches, 'road' or 'any')."""
        Da, Dh = (D or self._reach())[:2]
        out = []
        for t in self.names:
            if t not in Da:
                continue
            for kind, got, ok in (("any", Da[t], self.any[t]), ("road", Dh[t], self.hard[t])):
                bad = got & ~(ok | self.bit[t])
                if bad:
                    out += [(t, n, kind) for n in self.names if bad & self.bit[n]]
        return out

    def check(self):
        """The contract, checked on the drawn network: no false route, no missing one."""
        D = self._reach()
        bad = [f"{a} reaches {b}" + (" by road" if k == "road" else "") + " but does not depend on it" + (" by a hard dependency" if k == "road" else "")
               for a, b, k in self.violations(D)]
        Da, Dh = D[:2]
        for s, d, h in self.routes:
            if not Da.get(s, 0) & self.bit[d] or (h and not Dh.get(s, 0) & self.bit[d]):
                bad.append(f"{s} depends on {d} but cannot reach it" + (" by road" if h else ""))
        return bad

    # ───────────── travellers ─────────────

    def _image(self, r):
        """Track of traveller r as a tensor image: (cells, t t^T components)."""
        cells = np.array(self.cells_of[r])
        p = np.stack([self.gx[cells], self.gy[cells]], 1)
        d = np.gradient(p, axis=0) if len(p) > 1 else np.zeros_like(p)
        d /= np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]
        return cells, d[:, 0] * d[:, 0], d[:, 0] * d[:, 1], d[:, 1] * d[:, 1]

    def _spacing(self, r):
        """Cost per mm for traveller r to move along each axis, from the tracks of
        the others: the structure tensor of nearby tracks, seen along the move."""
        from scipy.ndimage import gaussian_filter
        N = self.nx * self.ny
        out = np.zeros((4, N))
        for (k, sigma), group in ((APART, False), (BESIDE, True)):
            T = np.zeros((3, N))
            for q in range(len(self.routes)):
                if q == r or self.path[q] is None or self.compat[r][q] != group:
                    continue
                cells, *t = self.img[q]
                for j in range(3):
                    np.add.at(T[j], cells, t[j])
            if not T.any():
                continue
            sc = sigma / self.step
            T = np.stack([gaussian_filter(T[j].reshape(self.ny, self.nx), sc, truncate=3.0).ravel() for j in range(3)])
            T *= k * math.sqrt(2 * math.pi) * sc / 1.0   # a straight track at distance 0 gives k
            xx, xy, yy = T
            out[0] += xx; out[1] += yy
            out[2] += (xx + 2 * xy + yy) / 2; out[3] += (xx - 2 * xy + yy) / 2
        return out

    def _place(self, r, where, D):
        """Route traveller r over the current network. Returns its cells and the
        group each cell joins (or None)."""
        s, d, h = self.routes[r]
        Da, Dh, Ua, Uh = D[:4]
        cost = self._field(s, d)
        door = self.doors[s] | self.doors[d]
        nojoin = self.nojoin.copy()
        for t, m in self.doors.items():
            if t not in (s, d):
                nojoin |= m
        spacing = self._spacing(r)
        spacing[:, door] = 0
        cross = np.zeros(len(cost))
        join = {}
        for gid, c in self.gcell.items():
            rs = self.groutes[gid]
            ok = (gid not in self.forbid[r] and not nojoin[c] and all(self.compat[r][q] for q in rs)
                  and not Da[gid] & ~self.any[s] and not Ua[gid] & ~self.need_any[d])
            if ok and h:
                ok = not Dh[("if", gid)] & ~self.hard[s] and not Uh[("if", gid)] & ~self.need_hard[d]
            if ok:
                join[c] = self.gdir[gid] + (gid,)
            elif any(not self.compat[r][q] for q in rs):
                cross[c] = 1
            else:
                cross[c] = .5
        if cross.any():   # beside a track it may not share, and on it
            k = np.where(cross > 0)[0]
            cross2 = np.zeros(len(cost))
            for dj in (-1, 0, 1):
                for di in (-1, 0, 1):
                    np.maximum.at(cross2, np.clip(k + dj * self.nx + di, 0, len(cost) - 1), cross[k])
            cross = CROSS * cross2
            for c in join:
                cross[c] = 0
            cross[door] = 0
        src, goal = self.cell(where[s]), self.cell(where[d])
        path = self._astar(cost, spacing, cross, join, src, goal)
        if path is None:   # cut off by water (a neck of land too thin for a road): ford it
            self.wet.add((s, d))
            cost = cost.copy()
            cost[(cost >= BLOCK) & ~self.edge] = 400.0
            path = self._astar(cost, spacing, cross, join, src, goal)
        joined = []
        for i, c in enumerate(path):
            j = join.get(c)
            if j is not None:
                a, b = path[max(i - 1, 0)], path[min(i + 1, len(path) - 1)]
                mv = (self.gx[b] - self.gx[a], self.gy[b] - self.gy[a])
                n = math.hypot(*mv)
                joined.append(j[2] if n and (mv[0] * j[0] + mv[1] * j[1]) / n > .5 else None)
            else:
                joined.append(None)
        return path, joined

    def _astar(self, cost, spacing, cross, join, src, goal):
        nx_, step = self.nx, self.step
        diag = step * math.sqrt(2)
        moves = ((1, step, 0, 1, 0), (-1, step, 0, -1, 0), (nx_, step, 1, 0, 1), (-nx_, step, 1, 0, -1),
                 (nx_ + 1, diag, 2, .7071, .7071), (-nx_ - 1, diag, 2, -.7071, -.7071),
                 (nx_ - 1, diag, 3, -.7071, .7071), (-nx_ + 1, diag, 3, .7071, -.7071))
        cost, cross = cost.tolist(), cross.tolist()
        sp = [a.tolist() for a in spacing]
        gi, gj = goal % nx_, goal // nx_
        h = lambda c: MERGE * step * math.hypot(c % nx_ - gi, c // nx_ - gj)
        g, came, done = {src: 0.0}, {}, set()
        heap = [(h(src), 0.0, src)]
        while heap:
            f, gc, c = heapq.heappop(heap)
            if c == goal:
                break
            if c in done:
                continue
            done.add(c)
            cc = cost[c]
            for dc, dist, ax, ux, uy in moves:
                v = c + dc
                cv = cost[v]
                if cv >= BLOCK:
                    continue
                j = join.get(v)
                if j is not None and ux * j[0] + uy * j[1] > .5:
                    ng = gc + dist * MERGE * .5 * (cc + cv)
                else:
                    ng = gc + dist * (.5 * (cc + cv) + sp[ax][v]) + cross[v]
                if ng < g.get(v, math.inf):
                    g[v] = ng
                    came[v] = c
                    heapq.heappush(heap, (ng + h(v), ng, v))
        if goal not in came and goal != src:
            return None
        path = [goal]
        while path[-1] != src:
            path.append(came[path[-1]])
        return path[::-1]

    def _commit(self, r, path, joined, where):
        s, d, h = self.routes[r]
        far = lambda t: [math.dist(self.xy(c), where[t]) >= self.door_r.get(t, DOOR) for c in path]
        fs, fd = far(s), far(d)
        i0 = next((i for i, f in enumerate(fs) if f), len(path))
        i1 = max((i for i, f in enumerate(fd) if f), default=-1)
        nodes = [s]
        for i in range(i0, i1 + 1):
            c, j = path[i], joined[i]
            if j is not None and j in self.groutes:
                key = j
                self.groutes[j].add(r)
            else:
                key = self.next_gid
                self.next_gid += 1
                a, b = path[max(i - 1, 0)], path[min(i + 1, len(path) - 1)]
                mv = np.array([self.gx[b] - self.gx[a], self.gy[b] - self.gy[a]])
                mv /= max(np.linalg.norm(mv), 1e-9)
                self.gcell[key], self.gdir[key], self.groutes[key] = c, (float(mv[0]), float(mv[1])), {r}
            if nodes[-1] != key:
                nodes.append(key)
        if nodes[0] != s:
            nodes.insert(0, s)
        if nodes[-1] != d:
            nodes.append(d)
        self.path[r], self.cells_of[r] = nodes, path
        self.door_cells[r] = (path[:i0], path[i1 + 1:])
        self.img[r] = self._image(r)

    def _remove(self, r):
        for key in self.path[r] or ():
            if isinstance(key, str) or key not in self.groutes:
                continue
            self.groutes[key].discard(r)
            if not self.groutes[key]:
                del self.groutes[key], self.gcell[key], self.gdir[key]
        self.path[r] = self.cells_of[r] = self.img[r] = None

    def route(self, g, where, full, passes=4):
        """Grow the network for every road of g (towns and landmarks "K:")
        between the anchors `where`. Returns the drawable stretches."""
        self._deps(g, full)
        weak = g.graph.get("weak", set())
        edges = sorted(g.edges(), key=lambda e: (-math.dist(where[e[0]], where[e[1]]), e))
        self.routes = [(s, d, (s, d) not in weak) for s, d in edges]
        R = len(self.routes)
        self.compat = [[bool(self.compatible(a, b)) for b in self.routes] for a in self.routes]
        self.path, self.cells_of, self.img, self.door_cells = [None] * R, [None] * R, [None] * R, [None] * R
        self.forbid = [set() for _ in range(R)]
        self.gcell, self.gdir, self.groutes, self.next_gid = {}, {}, {}, 0
        # no junction near a town, except just outside the door of the traveller's own towns
        self.doors = {t: self._near(p, self.door_r.get(t, DOOR)) for t, p in where.items()}
        self.nojoin = np.zeros(self.nx * self.ny, bool)
        for f in self.foot.values():
            self.nojoin[f] = True
        for it in range(passes):
            for r in range(R):
                if self.path[r] is not None:   # pull the track up and lay it again, now that the others are known
                    self._remove(r)
                for attempt in range(4):
                    D = self._reach()
                    path, joined = self._place(r, where, D)
                    self._commit(r, path, joined, where)
                    if not any(j is not None for j in joined) or not self.violations():
                        break
                    # sharing there would let some town reach what it does not need: not there
                    self.forbid[r] |= {j for j in joined if j is not None}
                    self._remove(r)
                    if attempt == 2:
                        self.forbid[r] |= set(self.gcell)
        return self.stretches(where)

    # ───────────── drawing ─────────────

    def stretches(self, where):
        """The network cut where the set of travellers changes: a list of dicts
        with "line" (smoothed (n, 2) array), "flow" (travellers carried), "hard",
        "src" (the town it sets out from, if any), "dest" (the town it ends at,
        if any), "ends" (keys of its two ends), "next" (the stretch it runs into
        at a junction), "routes"."""
        succ, pred = {}, {}
        for p in self.path:
            for a, b in zip(p, p[1:]):
                succ.setdefault(a, set()).add(b)
                pred.setdefault(b, set()).add(a)
        rs = lambda n: frozenset(self.groutes[n]) if not isinstance(n, str) else None
        found, by_first = {}, {}
        self.route_stretches = [[] for _ in self.routes]
        for r, p in enumerate(self.path):
            i = 1
            while i < len(p) - 1:
                j = i
                while j + 1 < len(p) - 1 and rs(p[j + 1]) == rs(p[i]) and len(succ[p[j]]) == 1 and len(pred[p[j + 1]]) == 1:
                    j += 1
                key = tuple(p[i:j + 1])
                if key not in found:
                    found[key] = dict(nodes=key, routes=rs(p[i]))
                    by_first[key[0]] = found[key]
                self.route_stretches[r].append(found[key])
                i = j + 1
            if len(p) == 2:   # town to town without a cell between: rare
                key = tuple(p)
                found.setdefault(key, dict(nodes=(), routes=frozenset([r]), direct=key))
                self.route_stretches[r].append(found[key])
        pos = lambda n: tuple(where[n]) if isinstance(n, str) else self.xy(self.gcell[n])
        out = list(found.values())
        for st in out:
            if st.get("direct"):
                a, b = st["direct"]
                st.update(raw=[where[a], where[b]], ends=[a, b], src=a, dest=b)
            else:
                f, l = st["nodes"][0], st["nodes"][-1]
                pts = [pos(n) for n in st["nodes"]]
                start, end = ("n", f), ("n", l)
                pf, sl = pred.get(f, set()), succ.get(l, set())
                if len(pf) == 1:
                    (q,) = pf
                    start = q
                    if isinstance(q, str):   # the way out of the town's door, as walked
                        r0 = min(r for r in st["routes"] if self.routes[r][0] == q) if any(self.routes[r][0] == q for r in st["routes"]) else None
                        pts[:0] = [self.xy(c) for c in self.door_cells[r0][0]] if r0 is not None else []
                    pts.insert(0, pos(q))
                if len(sl) == 1:
                    (q,) = sl
                    end = q
                    if isinstance(q, str):
                        r1 = min(r for r in st["routes"] if self.routes[r][1] == q) if any(self.routes[r][1] == q for r in st["routes"]) else None
                        pts += [self.xy(c) for c in self.door_cells[r1][1]] if r1 is not None else []
                    pts.append(pos(q))
                if start == ("n", f):
                    start = f
                if end == ("n", l):
                    end = l
                st.update(raw=pts, ends=[start, end], src=start if isinstance(start, str) else None,
                          dest=end if isinstance(end, str) else None)
            st["flow"] = len(st["routes"])
            st["hard"] = any(self.routes[r][2] for r in st["routes"])
            st["next"] = None
        for st in out:   # a feeder runs into the stretch that starts at its junction
            e = st["ends"][1]
            if not isinstance(e, str) and e in by_first and by_first[e] is not st:
                st["next"] = by_first[e]
        for st in out:
            st["line"] = self._smooth(np.array(st["raw"], float), st)
        return out

    def _smooth(self, pts, st):
        """The walked track, resampled and smoothed with its ends held."""
        from scipy.ndimage import gaussian_filter1d
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        s = np.concatenate([[0], np.cumsum(seg)])
        if s[-1] < 1e-6:
            return pts[[0, -1]]
        n = max(int(s[-1] / 1.25), 2)
        t = np.linspace(0, s[-1], n + 1)
        q = np.stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])], 1)
        out = q
        for sigma in (SMOOTH, SMOOTH / 2, SMOOTH / 4):
            lin = q[0] + (q[-1] - q[0]) * (t / t[-1])[:, None]
            res = q - lin
            sm = np.stack([gaussian_filter1d(res[:, j], sigma / 1.25, mode="constant") for j in range(2)], 1)
            ramp = np.clip(np.minimum(t, t[-1] - t) / (2 * sigma), 0, 1)[:, None]   # hold the ends
            out = lin + res * (1 - ramp) + sm * ramp
            cells = np.rint(out[:, 1] / self.step).astype(int) * self.nx + np.rint(out[:, 0] / self.step).astype(int)
            ends = {e for e in st["ends"] if isinstance(e, str)} | {self.routes[r][k] for r in st["routes"] for k in (0, 1)}
            if not any(np.isin(cells, f).any() for n_, f in self.foot.items() if n_ not in ends):
                break
        return out

    def forks(self, where):
        """Where travellers part in open country: [(x, y, branches)]."""
        succ = {}
        for p in self.path:
            for a, b in zip(p, p[1:]):
                succ.setdefault(a, set()).add(b)
        out = []
        for n, m in succ.items():
            if isinstance(n, str) or len(m) < 2:
                continue
            p = self.xy(self.gcell[n])
            if min(math.dist(p, w) - self.door_r.get(t, DOOR) for t, w in where.items()) > 12:   # by a town, the town is the junction
                out.append(p + (len(m),))
        return out

    def route_lengths(self, where):
        """(drawn length, straight distance) of every traveller."""
        out = []
        for r, (s, d, _) in enumerate(self.routes):
            L = sum(float(np.linalg.norm(np.diff(st["line"], axis=0), axis=1).sum()) for st in self.route_stretches[r])
            out.append((L, math.dist(where[s], where[d])))
        return out


def crossings(pieces, where, doors=None):
    """Where two stretches cross without meeting: [(x, y, over, under)].
    The stretch carrying more goes over. Stretches that share an end meet
    there, and all roads of a town meet at its door: neither is a crossing."""
    from shapely.geometry import LineString, Point
    lines = [LineString(p["line"]) for p in pieces]
    found = []
    for i, a in enumerate(pieces):
        for j in range(i + 1, len(pieces)):
            b = pieces[j]
            if not lines[i].intersects(lines[j]):
                continue
            x = lines[i].intersection(lines[j])
            shared = [e for e in a["ends"] if e in b["ends"]]
            towns = [(Point(where[e]), (doors or {}).get(e, DOOR)) for e in shared if isinstance(e, str)]
            ends_xy = [Point(p["line"][k]) for p in (a, b) for k in (0, -1)]
            for pt in getattr(x, "geoms", [x]):
                pt = pt.representative_point() if pt.geom_type != "Point" else pt
                if any(pt.distance(q) < r for q, r in towns):
                    continue
                if shared and min(pt.distance(q) for q in ends_xy) < 5:
                    continue
                over, under = (a, b) if (a["hard"], a["flow"]) >= (b["hard"], b["flow"]) else (b, a)
                found.append((pt.x, pt.y, over, under))
    out = []
    for f in sorted(found, key=lambda f: (-f[2]["hard"], -f[2]["flow"], f[0], f[1])):
        if not any(math.dist(f[:2], o[:2]) < 5 for o in out):
            out.append(f)
    return out


def trespass(pieces, boxes):
    """Roads running through a town they do not serve: [(source or None,
    destination or None, town)]. boxes: town -> [(x0, y0, x1, y1), ...]."""
    out = []
    for p in pieces:
        x, y = p["line"][:, 0], p["line"][:, 1]
        for t, bs in boxes.items():
            if t in p["ends"] or t in p.get("towns", ()):
                continue
            if any(((x > x0) & (x < x1) & (y > y0) & (y < y1)).any() for x0, y0, x1, y1 in bs):
                out.append((p["src"], p["dest"], t))
    return out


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

