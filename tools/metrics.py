"""Measures of how grown the road network looks, printed on every render.

    side_by_side_14 / _32   share of road length that has another road running
                            alongside within 14 / 32 mm, heading within 20 degrees,
                            for 20 mm or more (roads meeting at a shared end,
                            a town's door or a junction, do not count there)
    straight                share of road length whose bend radius is over 300 mm
    detour                  median of route length over the straight line, minus 1
    longest                 longest stretch that carries one dependency (mm)

Pieces are dicts with "line" (an (n, 2) array) and "ends" (the two end keys:
a town's name or a junction id). Routes are (length, straight distance) pairs.
"""
import math

import numpy as np

STEP = 2.0


def _ends(p):
    """Keys of a piece's two ends: given, or its end points to the millimetre."""
    return p.get("ends") or [tuple(np.round(np.asarray(p["line"][i], float)).astype(int)) for i in (0, -1)]


def _resample(line, step=STEP):
    seg = np.linalg.norm(np.diff(line, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    if s[-1] < 1e-6:
        return line[:1], s[:1]
    t = np.arange(0, s[-1] + 1e-9, step)
    return np.stack([np.interp(t, s, line[:, 0]), np.interp(t, s, line[:, 1])], 1), t


def side_by_side(pieces, where, near, run=20.0, angle=20.0):
    """Length (mm) of road with a parallel neighbour within `near`, and the
    flagged samples per piece."""
    from scipy.spatial import cKDTree
    pts, head, owner, keys = [], [], [], []
    for k, p in enumerate(pieces):
        q, _ = _resample(np.asarray(p["line"], float))
        if len(q) < 3:
            continue
        d = np.gradient(q, axis=0)
        pts.append(q)
        head.append(np.arctan2(d[:, 1], d[:, 0]))
        owner.append(np.full(len(q), k))
        keys.append(k)
    if not pts:
        return 0.0, {}
    P, Hd, O = np.concatenate(pts), np.concatenate(head), np.concatenate(owner)
    endpt = {k: [np.asarray(p["line"][0]), np.asarray(p["line"][-1])] for k, p in enumerate(pieces)}
    tree = cKDTree(P)
    pairs = tree.query_pairs(near, output_type="ndarray")
    pairs = pairs[O[pairs[:, 0]] != O[pairs[:, 1]]]
    dh = np.abs((Hd[pairs[:, 0]] - Hd[pairs[:, 1]] + np.pi / 2) % np.pi - np.pi / 2)   # undirected
    pairs = pairs[dh < math.radians(angle)]
    towns = np.array(list(where.values()), float) if where else np.zeros((0, 2))
    flag = np.zeros(len(P), bool)
    for i, j in pairs:
        a, b = O[i], O[j]
        shared = set(_ends(pieces[a])) & set(_ends(pieces[b]))
        if shared:   # pieces that meet at a common end run close there by nature
            pa = [e for e, key in zip(endpt[a], _ends(pieces[a])) if key in shared]
            if any(np.linalg.norm(P[i] - e) < 14 or np.linalg.norm(P[j] - e) < 14 for e in pa):
                continue
        flag[i] = flag[j] = True
    if len(towns):   # at a town's door all its roads meet
        dt = cKDTree(towns).query(P)[0]
        flag &= dt > 14
    total, per = 0.0, {}
    start = 0
    for k, q in zip(keys, pts):
        f = flag[start:start + len(q)]
        start += len(q)
        # keep runs of 20 mm or more
        keep = np.zeros_like(f)
        i = 0
        while i < len(f):
            if f[i]:
                j = i
                while j < len(f) and f[j]:
                    j += 1
                if (j - i) * STEP >= run:
                    keep[i:j] = True
                i = j
            else:
                i += 1
        per[k] = keep
        total += keep.sum() * STEP
    return total, per


def straight_share(pieces, radius=300.0, half=10.0):
    """Length (mm) of road whose bend radius over a +-`half` mm window is above `radius`."""
    out = 0.0
    h = int(half / STEP)
    for p in pieces:
        q, _ = _resample(np.asarray(p["line"], float))
        if len(q) < 2 * h + 1:
            out += 0.0 if len(q) < 2 else (len(q) - 1) * STEP
            continue
        a, b, c = q[:-2 * h], q[h:-h], q[2 * h:]
        ab, bc, ca = (np.linalg.norm(x - y, axis=1) for x, y in ((a, b), (b, c), (c, a)))
        area2 = np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
        R = ab * bc * ca / np.maximum(2 * area2, 1e-9)
        out += (R > radius).sum() * STEP
    return out


def measure(pieces, where, routes):
    total = sum(float(np.linalg.norm(np.diff(np.asarray(p["line"]), axis=0), axis=1).sum()) for p in pieces)
    s14, _ = side_by_side(pieces, where, 14)
    s32, _ = side_by_side(pieces, where, 32)
    det = [L / max(d, 1e-6) - 1 for L, d in routes if d > 1]
    single = [float(np.linalg.norm(np.diff(np.asarray(p["line"]), axis=0), axis=1).sum()) for p in pieces if p.get("flow", 1) == 1]
    return dict(length=total, side14=s14 / max(total, 1), side32=s32 / max(total, 1),
                straight=straight_share(pieces) / max(total, 1), detour=float(np.median(det)) if det else 0.0,
                longest=max(single, default=0.0))


def report(m):
    return (f"road {m['length'] / 1000:.1f} m; side by side {100 * m['side14']:.0f}% within 14 mm, {100 * m['side32']:.0f}% within 32 mm; "
            f"ruler-straight {100 * m['straight']:.0f}%; median detour {100 * m['detour']:.0f}%; longest single road {m['longest']:.0f} mm")
