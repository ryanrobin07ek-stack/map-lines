"""Railway lines that do not stop in the middle of nowhere.

The layout rules keep a few long clean lines and drop second tracks and short bits, which left many lines ending mid-air in
busy places.  mend() makes a line that stops short follow the real track on until it meets another line, the square's edge,
or the real end of the track.  rejoin() keeps lines joined after they are pushed aside from roads.
"""
import math

import numpy as np
from scipy.spatial import cKDTree


def dense(p, step):
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    q = np.linspace(0, s[-1], max(2, int(s[-1] / step) + 1))
    return np.stack([np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])], 1)


def unit(v):
    n = math.hypot(v[0], v[1])
    return v / n if n > 1e-9 else np.array([1.0, 0.0])


def heading(line, at_end, back=60.0):
    """the way the line is going as it leaves the given end"""
    p = line if at_end else line[::-1]
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    a = max(s[-1] - back, 0.0)
    return unit(p[-1] - np.array([np.interp(a, s, p[:, 0]), np.interp(a, s, p[:, 1])]))


def curve(a, ha, b, hb):
    """a smooth joining line from a (going ha) to b (going hb)"""
    reach = float(np.hypot(*(b - a))) / 3.0
    t = np.linspace(0, 1, max(3, int(reach * 3 / 8.0) + 2))[:, None]
    c1, c2 = a + ha * reach, b - hb * reach
    return (1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * c1 + 3 * (1 - t) * t ** 2 * c2 + t ** 3 * b


class Track:
    """the real railway as points and what each is joined to (tracks side by side fall on the same points)"""

    def __init__(self, raw):
        ids, self.xy, self.adj = {}, [], []
        for line in raw:
            if len(line) < 2:
                continue
            last = None
            for p in dense(np.asarray(line, float), 8.0):
                key = (int(round(p[0] / 3.0)), int(round(p[1] / 3.0)))
                n = ids.get(key)
                if n is None:
                    n = ids[key] = len(self.xy)
                    self.xy.append(p)
                    self.adj.append(set())
                if last is not None and last != n:
                    self.adj[last].add(n)
                    self.adj[n].add(last)
                last = n
        self.xy = np.array(self.xy) if self.xy else np.zeros((0, 2))
        self.tree = cKDTree(self.xy) if len(self.xy) else None


def link_ahead(end, h, pts, tans, limit, cone=0.6):
    """the best point of another line ahead of this end, or None: (point, direction of travel there)"""
    if not len(pts):
        return None
    d = pts - end
    far = np.hypot(*d.T)
    ahead = (d @ h) / np.maximum(far, 1e-9)
    ok = (far < limit) & ((ahead > cone) | (far < 8.0))
    if not ok.any():
        return None
    score = np.where(ok, far * (2.0 - ahead), np.inf)
    k = int(np.argmin(score))
    t = tans[k] if tans[k] @ h >= 0 else -tans[k]
    return pts[k], t


def mend(kept, raw, hx, hy, reach=4000.0):
    if not kept:
        return kept
    lines = [np.asarray(p, float) for p in kept]
    track = Track(raw)
    if track.tree is None:
        return lines
    inside = lambda p: abs(p[0]) < hx - 4.0 and abs(p[1]) < hy - 4.0

    def others(skip):
        pts, tans = [], []
        for j, q in enumerate(lines):
            if j != skip and len(q) > 1:
                d = dense(q, 8.0)
                g = np.gradient(d, axis=0)
                pts.append(d)
                tans.append(g / np.maximum(np.hypot(*g.T), 1e-9)[:, None])
        if not pts:
            return np.zeros((0, 2)), np.zeros((0, 2)), None
        pts, tans = np.concatenate(pts), np.concatenate(tans)
        return pts, tans, cKDTree(pts)

    order = sorted(range(len(lines)), key=lambda i: -float(np.hypot(*np.diff(lines[i], axis=0).T).sum()))
    for i in order:
        for at_end in (True, False):
            line = lines[i]
            end = line[-1] if at_end else line[0]
            if not inside(end):
                continue
            pts, tans, tree = others(i)
            if tree is not None and tree.query(end)[0] < 6.0:
                continue
            h = heading(line, at_end)
            path = [end]
            dist, cur = track.tree.query(end)
            seen = {int(cur)}
            cur = int(cur)
            way, walked, beside, began, done = h, 0.0, 0.0, None, False
            while dist < 60.0 and walked < reach:
                best = None
                for n in track.adj[cur]:
                    if n in seen:
                        continue
                    step = track.xy[n] - track.xy[cur]
                    c = float(unit(step) @ way)
                    if c > 0.3 and (best is None or c > best[0]):
                        best = (c, n, step)
                if best is None:
                    break                                     # the real end of the track
                _, cur, step = best
                seen.add(cur)
                length = float(np.hypot(*step))
                walked += length
                way = unit(0.7 * way + 0.3 * unit(step))
                p = track.xy[cur]
                if float((p - path[-1]) @ way) <= 0:
                    continue
                path.append(p)
                if not inside(p):                             # carries on in the next square: stop on the edge
                    a, b = path[-2], path[-1]
                    u = 1.0
                    for axis, half in ((0, hx), (1, hy)):
                        if abs(b[axis]) > half and b[axis] != a[axis]:
                            u = min(u, max((math.copysign(half, b[axis]) - a[axis]) / (b[axis] - a[axis]), 0.0))
                    path[-1] = a + (b - a) * u
                    done = True
                    break
                if tree is not None:
                    d, k = tree.query(p)
                    if d < 6.0:
                        path.append(pts[k])
                        done = True
                        break
                    if d < 140.0:
                        if began is None:
                            began = len(path) - 1
                        beside += length
                    else:
                        beside, began = 0.0, None
                    if beside > 300.0:                        # running beside a kept line: cross over to it instead
                        path = path[:max(began, 1) + 1]
                        break
            if not done:
                tip = path[-1]
                hh = heading(np.array(path), True) if len(path) > 1 else h
                found = link_ahead(tip, hh, pts, tans, 260.0)
                if found is not None:
                    path = path + list(curve(tip, hh, found[0], found[1]))[1:]
            if len(path) > 1:
                add = np.array(path[1:])
                lines[i] = np.concatenate([line, add]) if at_end else np.concatenate([add[::-1], line])
    return lines


def rejoin(before, after, taper=150.0):
    """ends that met another line before the pushing-aside are brought back onto it"""
    dense_before = [dense(np.asarray(p, float), 5.0) for p in before]
    out = [np.asarray(p, float).copy() for p in after]
    trees = [cKDTree(p) for p in dense_before]
    for i, p in enumerate(before):
        for k in (0, -1):
            end = np.asarray(p[k], float)
            mates = [(trees[j].query(end)[0], j) for j in range(len(before)) if j != i]
            if not mates:
                continue
            d, j = min(mates)
            if d > 8.0:
                continue
            host = dense(out[j], 3.0)
            tip = out[i][k]
            delta = host[int(np.argmin(np.hypot(*(host - tip).T)))] - tip
            if np.hypot(*delta) < 0.5:
                continue
            s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(out[i], axis=0).T))])
            away = s if k == 0 else s[-1] - s
            ease = max(taper, 8.0 * float(np.hypot(*delta)))             # a long ease for a big shift: no kink
            out[i] = out[i] + delta * np.clip(1.0 - away / ease, 0.0, 1.0)[:, None]
    return out
