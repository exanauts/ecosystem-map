"""Road-crossing minimization for the map layout.

The rendered roads depend on land geometry (crossroads, gates, harbors) that is
too slow to rebuild inside an optimizer, so we optimize a skeleton of them:

  * crossroads = centroid of the towns that use it (as the renderer places it,
    before its small nudge to a free spot);
  * feeders    = town -> its region's crossroads;
  * local road = town -> town in the same region;
  * highway    = crossroads -> crossroads, one per region pair with traffic;
  * harbor road= crossroads -> a point 70 % of the way to the kingdom.

Crossings are proper intersections of two skeleton segments that share no
endpoint. Two levels:

  1. assign_slots: exact search over which region anchor slot each region gets
     and which sea slot each kingdom gets, minimizing weighted crossings of the
     region-level graph (straight lines between anchors).
  2. anneal: simulated annealing over town positions (swaps within a region and
     Gaussian moves), minimizing crossings + label overlap + region cohesion +
     road length.
"""
import itertools, math

import numpy as np


# ───────────────────────── geometry ─────────────────────────

def crossings(P, Q, ids_p, ids_q):
    """Number of proper intersections among segments P[i]-Q[i] (arrays n×2);
    segments sharing an endpoint id never count."""
    n = len(P)
    if n < 2:
        return 0
    def orient(a, b, c):
        return np.sign((b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0]))
    A, B = P[:, None, :], Q[:, None, :]
    C, D = P[None, :, :], Q[None, :, :]
    o1, o2 = orient(A, B, C), orient(A, B, D)
    o3, o4 = orient(C, D, A), orient(C, D, B)
    hit = (o1 * o2 < 0) & (o3 * o4 < 0)
    ip, iq = np.asarray(ids_p), np.asarray(ids_q)
    share = (ip[:, None] == ip[None, :]) | (ip[:, None] == iq[None, :]) | (iq[:, None] == ip[None, :]) | (iq[:, None] == iq[None, :])
    hit &= ~share
    return int(np.triu(hit, 1).sum())


# ───────────────────────── skeleton ─────────────────────────

class Skeleton:
    """Precomputed edge lists so evaluating a layout is a few numpy calls."""

    def __init__(self, pk, g):
        self.names = sorted(pk)
        self.idx = {n: i for i, n in enumerate(self.names)}
        self.region = [pk[n]["region"] for n in self.names]
        subs = {}
        for i, n in enumerate(self.names):
            if pk[n].get("sub"):
                subs.setdefault(pk[n]["sub"], []).append(i)
        self.subs = [np.array(v) for v in subs.values() if len(v) > 1]
        self.sub_others = [np.array([i for i in range(len(self.names)) if self.region[i] == self.region[m[0]] and i not in set(m)], int)
                           for m in self.subs]
        self.regions = sorted(set(self.region))
        self.local, self.cross_users = [], {r: set() for r in self.regions}
        self.pairs, self.kpairs = set(), set()
        for a, b in g.edges():
            ia, ra = self.idx[a], pk[a]["region"]
            if b.startswith("K:"):
                self.cross_users[ra].add(ia)
                self.kpairs.add((ra, b[2:]))
            elif pk[b]["region"] == ra:
                self.local.append((ia, self.idx[b]))
            else:
                ib, rb = self.idx[b], pk[b]["region"]
                self.cross_users[ra].add(ia); self.cross_users[rb].add(ib)
                self.pairs.add(tuple(sorted((ra, rb))))
        self.users = {r: sorted(u) for r, u in self.cross_users.items() if u}
        self.pairs, self.kpairs = sorted(self.pairs), sorted(self.kpairs)   # deterministic order

    def segments(self, X, rat, kat):
        """Skeleton segments for town positions X (n×2)."""
        hubs = {r: X[u].mean(0) for r, u in self.users.items()}
        for r in self.regions:
            hubs.setdefault(r, np.array(rat[r], float))
        P, Q, ip, iq = [], [], [], []
        for r, u in self.users.items():               # feeders
            for i in u:
                P.append(X[i]); Q.append(hubs[r]); ip.append(i); iq.append("H" + r)
        for i, j in self.local:                       # local roads
            P.append(X[i]); Q.append(X[j]); ip.append(i); iq.append(j)
        for ra, rb in self.pairs:                     # highways
            P.append(hubs[ra]); Q.append(hubs[rb]); ip.append("H" + ra); iq.append("H" + rb)
        for r, k in self.kpairs:                      # roads to the harbors
            h = hubs[r]; t = np.array(kat[k], float)
            P.append(h); Q.append(h + .7 * (t - h)); ip.append("H" + r); iq.append("K" + k)
        ids = {v: n for n, v in enumerate(sorted({str(x) for x in ip + iq}))}
        return np.array(P), np.array(Q), [ids[str(x)] for x in ip], [ids[str(x)] for x in iq]

    def count(self, X, rat, kat):
        return crossings(*self.segments(X, rat, kat))


# ───────────────────────── level 1: slots ─────────────────────────

def assign_slots(sk, pk, g, region_slots, kingdom_slots, pinned_r=(), pinned_k=()):
    """Exact search: which slot each region and kingdom gets, minimizing crossings
    of the region graph drawn with straight lines (weighted by traffic)."""
    w = {}
    for a, b in g.edges():
        ra = pk[a]["region"]
        key = ("K", ra, b[2:]) if b.startswith("K:") else (("R",) + tuple(sorted((ra, pk[b]["region"]))))
        if key[0] == "R" and key[1] == key[2]:
            continue
        w[key] = w.get(key, 0) + 1
    edges = list(w.items())
    regs = [r for r in sk.regions if r not in pinned_r]
    kings = sorted({k for (t, _, k) in w if t == "K"} - set(pinned_k))
    edges.sort()

    def score(rpos, kpos):
        P, Q, ip, iq, ww = [], [], [], [], []
        for (t, a, b), c in edges:
            P.append(rpos[a]); Q.append(rpos[b] if t == "R" else kpos[b])
            ip.append("R" + a); iq.append(("R" if t == "R" else "K") + b); ww.append(c)
        P, Q = np.array(P, float), np.array(Q, float)
        # weighted: a crossing of two bundles counts as w1*w2 road crossings
        n = len(P)
        tot = 0
        for i in range(n):
            for j in range(i + 1, n):
                if len({ip[i], iq[i], ip[j], iq[j]}) < 4:
                    continue
                if crossings(P[[i, j]], Q[[i, j]], [0, 1], [2, 3]):
                    tot += ww[i] * ww[j]
        return tot

    free_r = [s for r, s in region_slots.items() if r not in pinned_r]
    base_r = {r: region_slots[r] for r in pinned_r}
    free_k = [s for k, s in kingdom_slots.items() if k not in pinned_k]
    base_k = {k: kingdom_slots[k] for k in kingdom_slots if k not in kings}
    best = None
    kpos0 = dict(kingdom_slots)
    for perm in itertools.permutations(free_r, len(regs)):
        rpos = dict(base_r, **dict(zip(regs, perm)))
        s = score(rpos, kpos0)
        if best is None or s < best[0]:
            best = (s, rpos)
    rpos = best[1]
    bestk = None
    for perm in itertools.permutations(free_k, len(kings)):
        kpos = dict(base_k, **dict(zip(kings, perm)))
        s = score(rpos, kpos)
        if bestk is None or s < bestk[0]:
            bestk = (s, kpos)
    return rpos, bestk[1], bestk[0]


# ───────────────────────── level 2: annealing ─────────────────────────

def anneal(sk, X, rat, kat, boxes, bounds, rng, iters=6000, w_cross=40.0, w_over=1.0, w_coh=0.002, w_len=0.002):
    """Simulated annealing over town positions.

    boxes: (top, bot, hw) arrays per town for the label footprint, plus fixed
    obstacles given as extra rows with pinned positions (rows >= len(sk.names)).
    """
    n = len(sk.names)
    top, bot, hw, obstacles = boxes
    cen = np.array([rat[r] for r in sk.region], float)
    anchors = np.array([rat[r] for r in sk.regions], float)
    own = np.array([sk.regions.index(r) for r in sk.region])
    (xmin, xmax), (ymin, ymax) = bounds

    def overlap(X):
        Y = np.vstack([X, obstacles[:, :2]]) if len(obstacles) else X
        T = np.concatenate([top, obstacles[:, 2]]) if len(obstacles) else top
        Bt = np.concatenate([bot, obstacles[:, 3]]) if len(obstacles) else bot
        H = np.concatenate([hw, obstacles[:, 4]]) if len(obstacles) else hw
        x0, x1, y0, y1 = Y[:, 0] - H, Y[:, 0] + H, Y[:, 1] - T, Y[:, 1] + Bt
        ox = np.clip(np.minimum(x1[:, None], x1[None, :]) - np.maximum(x0[:, None], x0[None, :]), 0, None)
        oy = np.clip(np.minimum(y1[:, None], y1[None, :]) - np.maximum(y0[:, None], y0[None, :]), 0, None)
        a = ox * oy
        np.fill_diagonal(a, 0)
        a[n:, n:] = 0
        a[:n, n:] *= 5; a[n:, :n] *= 5   # covering a region name or the legend is worse
        return a.sum() / 2

    def length(X):
        P, Q, _, _ = sk.segments(X, rat, kat)
        return np.linalg.norm(P - Q, axis=1).sum()

    def cost(X):
        c = sk.count(X, rat, kat)
        d = np.linalg.norm(X - cen, axis=1)
        # a town must stay nearer its own region's anchor than any other's, or it
        # would end up drawn inside the neighbouring territory
        da = np.linalg.norm(X[:, None, :] - anchors[None, :, :], axis=2)
        da[np.arange(len(X)), own] = np.inf
        trespass = np.clip(d - da.min(1) + 25, 0, None)
        # subregion members stay together
        sub = sum((np.clip(np.linalg.norm(X[m] - X[m].mean(0), axis=1) - 30, 0, None) ** 2).sum() for m in sk.subs)
        # and no other town of their region sits among them, or the subregion splits in two
        for m, others in zip(sk.subs, sk.sub_others):
            c0 = X[m].mean(0)
            reach = np.linalg.norm(X[m] - c0, axis=1).max() + 18
            sub += 4 * (np.clip(reach - np.linalg.norm(X[others] - c0, axis=1), 0, None) ** 2).sum()
            # and the subregion lies on the outer side of its region, so it can
            # reach the coast or a border instead of being walled in: no other
            # town of the region lies beyond it, seen from the region's anchor
            if len(others):
                a0 = cen[m[0]]
                u = c0 - a0; L = np.linalg.norm(u)
                if L > 1e-6:
                    u /= L
                    depth = (X[m] - a0) @ u
                    lat = np.abs((X[others] - a0) @ np.array([-u[1], u[0]]) - (c0 - a0) @ np.array([-u[1], u[0]]))
                    beyond = (X[others] - a0) @ u - depth.min() + 10
                    sub += 2 * (np.clip(beyond, 0, None) ** 2 * (lat < reach + 20)).sum()
        return (w_cross * c + w_over * overlap(X) + w_coh * (np.clip(d - 100, 0, None) ** 2).sum() + 0.5 * sub
                + 0.2 * (trespass ** 2).sum() + w_len * length(X)), c

    cur, cur_c = cost(X)
    best, best_X, best_c = cur, X.copy(), cur_c
    by_region = {}
    for i, r in enumerate(sk.region):
        by_region.setdefault(r, []).append(i)
    T0 = 40.0
    for it in range(iters):
        T = T0 * (1 - it / iters) + 0.05
        Y = X.copy()
        if rng.random() < 0.3:
            r = sk.region[rng.integers(n)]
            ids = by_region[r]
            if len(ids) < 2:
                continue
            i, j = rng.choice(ids, 2, replace=False)
            Y[[i, j]] = Y[[j, i]]
        else:
            i = rng.integers(n)
            Y[i] += rng.normal(0, 4 + 20 * (1 - it / iters), 2)
            Y[i, 0] = np.clip(Y[i, 0], xmin, xmax); Y[i, 1] = np.clip(Y[i, 1], ymin, ymax)
        new, new_c = cost(Y)
        if new < cur or rng.random() < math.exp((cur - new) / T):
            X, cur, cur_c = Y, new, new_c
            if cur < best:
                best, best_X, best_c = cur, X.copy(), cur_c
    return best_X, best_c


def declutter(X, boxes, bounds, iters=400, gap=3.0, obstacles_too=False):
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
        Y = np.vstack([X, obstacles[:, :2]]) if len(obstacles) else X
        T = np.concatenate([top, obstacles[:, 2]]) if len(obstacles) else top
        B = np.concatenate([bot, obstacles[:, 3]]) if len(obstacles) else bot
        H = np.concatenate([hw, obstacles[:, 4]]) if len(obstacles) else hw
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
        X += np.clip(D, -4, 4)
        X[:, 0] = np.clip(X[:, 0], xmin, xmax)
        X[:, 1] = np.clip(X[:, 1], ymin, ymax)
    return X
