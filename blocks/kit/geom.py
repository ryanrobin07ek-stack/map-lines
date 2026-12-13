"""Plan geometry for roads: fillet polylines (straights joined by circular arcs) and turtle paths.
Everything is sampled to dense polylines with arc length s, heading, and left normal."""
import numpy as np, math

def _norm(v):
    n = np.linalg.norm(v); return v / n if n > 1e-12 else v

class Path:
    def __init__(self, pts, kind=None):
        self.p = np.asarray(pts, float)            # N x 2
        d = np.diff(self.p, axis=0); L = np.hypot(d[:, 0], d[:, 1])
        self.s = np.concatenate([[0], np.cumsum(L)])
        t = np.zeros_like(self.p)
        t[1:-1] = self.p[2:] - self.p[:-2]; t[0] = self.p[1] - self.p[0]; t[-1] = self.p[-1] - self.p[-2]
        n = np.linalg.norm(t, axis=1)
        if (n < 1e-9).any():                         # the line doubles back or repeats a point: no direction there
            bad = np.where(n < 1e-9)[0]
            t[bad] = d[np.clip(bad - 1, 0, len(d) - 1)]             # take the segment arriving there
            t[np.linalg.norm(t, axis=1) < 1e-9] = (1.0, 0.0)
            n = np.linalg.norm(t, axis=1)
        self.t = t / n[:, None]
        self.n = np.stack([-self.t[:, 1], self.t[:, 0]], 1)     # left normal
        self.L = self.s[-1]
    def at(self, s):
        """position, tangent at arc length s (interpolated)"""
        s = np.clip(s, 0, self.L)
        x = np.interp(s, self.s, self.p[:, 0]); y = np.interp(s, self.s, self.p[:, 1])
        tx = np.interp(s, self.s, self.t[:, 0]); ty = np.interp(s, self.s, self.t[:, 1])
        tn = np.hypot(tx, ty)
        return np.array([x, y]), np.array([tx / tn, ty / tn])
    def pose(self, s):
        p, t = self.at(s); return (p[0], p[1], math.atan2(t[1], t[0]))
    def offset(self, d):
        return Path(self.p + self.n * d)
    def resample(self, step):
        n = max(2, int(math.ceil(self.L / step)) + 1)
        ss = np.linspace(0, self.L, n)
        return Path(np.stack([np.interp(ss, self.s, self.p[:, 0]), np.interp(ss, self.s, self.p[:, 1])], 1))
    def reversed(self):
        return Path(self.p[::-1])
    def project(self, q):
        """closest arc length and signed lateral offset (left +) of point q"""
        d = self.p - q; i = int(np.argmin((d ** 2).sum(1)))
        lo, hi = max(0, i - 1), min(len(self.p) - 1, i + 1)
        best = (1e18, 0, 0)
        for a in range(lo, hi):
            p0 = self.p[a]; p1 = self.p[a + 1]; v = p1 - p0; L2 = v @ v
            u = 0 if L2 == 0 else np.clip((q - p0) @ v / L2, 0, 1)
            c = p0 + v * u; dist = np.hypot(*(q - c))
            if dist < best[0]:
                side = np.sign(v[0] * (q - p0)[1] - v[1] * (q - p0)[0])
                best = (dist, self.s[a] + u * math.sqrt(L2), side * dist)
        return best[1], best[2]

def fillet(points, radii, step=1.0):
    """polyline through points; interior corners rounded with given radii (scalar or list)."""
    P = [np.array(p, float) for p in points]
    if np.isscalar(radii): radii = [radii] * (len(P) - 2)
    out = [P[0]]
    for i in range(1, len(P) - 1):
        a, b, c = P[i - 1], P[i], P[i + 1]
        u = _norm(a - b); v = _norm(c - b)
        ang = math.acos(np.clip(u @ v, -1, 1))          # interior angle
        r = radii[i - 1]
        if r <= 0 or ang > math.pi - 1e-4:
            out.append(b); continue
        tl = r / math.tan(ang / 2)                        # tangent length
        tl = min(tl, 0.49 * np.linalg.norm(a - b) if i > 1 else 0.98 * np.linalg.norm(a - b),
                 0.49 * np.linalg.norm(c - b) if i < len(P) - 2 else 0.98 * np.linalg.norm(c - b))
        r_eff = tl * math.tan(ang / 2)
        p0 = b + u * tl; p1 = b + v * tl
        bis = _norm(u + v); ctr = b + bis * (r_eff / math.sin(ang / 2))
        a0 = math.atan2(*(p0 - ctr)[::-1]); a1 = math.atan2(*(p1 - ctr)[::-1])
        da = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
        n = max(2, int(abs(da) * r_eff / step) + 1)
        out.append(p0)
        for k in range(1, n):
            t = a0 + da * k / n; out.append(ctr + r_eff * np.array([math.cos(t), math.sin(t)]))
        out.append(p1)
    out.append(P[-1])
    # drop duplicates
    q = [out[0]]
    for p in out[1:]:
        if np.hypot(*(p - q[-1])) > 1e-6: q.append(p)
    return Path(q).resample(step)

def turtle(x, y, hdg_deg, cmds, step=1.0):
    """cmds: ('L', length) straight, ('A', radius, deg) arc (+deg = turn left / CCW)."""
    h = math.radians(hdg_deg); pts = [(x, y)]
    for c in cmds:
        if c[0] == 'L':
            n = max(1, int(c[1] / step))
            for k in range(1, n + 1):
                pts.append((x + math.cos(h) * c[1] * k / n, y + math.sin(h) * c[1] * k / n))
            x, y = pts[-1]
        else:
            r, deg = c[1], c[2]; sgn = 1 if deg > 0 else -1
            cx = x - math.sin(h) * r * sgn; cy = y + math.cos(h) * r * sgn
            a0 = math.atan2(y - cy, x - cx); da = math.radians(deg)
            n = max(2, int(abs(da) * r / step))
            for k in range(1, n + 1):
                a = a0 + da * k / n; pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
            x, y = pts[-1]; h += da
    return Path(pts).resample(step)

def join(*paths, step=1.0):
    pts = [paths[0].p]
    for q in paths[1:]:
        pts.append(q.p[1:] if np.hypot(*(q.p[0] - pts[-1][-1])) < 0.5 else q.p)
    return Path(np.vstack(pts)).resample(step)

def rot(p, deg, about=(0, 0)):
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    q = np.asarray(p, float) - about
    return np.stack([q[..., 0] * c - q[..., 1] * s, q[..., 0] * s + q[..., 1] * c], -1) + about
