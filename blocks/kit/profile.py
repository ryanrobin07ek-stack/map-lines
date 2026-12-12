"""Elevations: fixed profiles for mainlines, solved profiles for ramps under the 6.5 m rule, and a checker."""
import numpy as np, math
from scipy.spatial import cKDTree
import net
from net import XS, half_width

CLEAR = 6.5            # surface-to-surface separation for any crossing (deck over road / tunnel under road)
G_RAMP = 0.06          # max grade for ramps and flyovers
STEP = 2.0

def smoothstep_keys(keys, s):
    """piecewise: hold between keys, smootherstep transitions"""
    ks = np.array([k[0] for k in keys]); zs = np.array([k[1] for k in keys])
    z = np.interp(s, ks, zs)
    out = np.empty_like(s)
    for i, si in enumerate(s):
        j = np.searchsorted(ks, si) - 1
        j = min(max(j, 0), len(ks) - 2)
        t = (si - ks[j]) / max(ks[j + 1] - ks[j], 1e-9); t = min(max(t, 0), 1)
        t = t * t * t * (t * (t * 6 - 15) + 10)
        out[i] = zs[j] + (zs[j + 1] - zs[j]) * t
    return out

class Prof:
    def __init__(self, s, z): self.s = s; self.z = z
    def __call__(self, s): return np.interp(s, self.s, self.z)

def samples(r):
    n = max(2, int(r.path.L / STEP) + 1); s = np.linspace(0, r.path.L, n)
    return s

def overlap_events(A, B, sA, sB):
    """intervals of A's arc length (and matching B arc length) where the two pavements overlap in plan"""
    pa = np.stack([np.interp(sA, A.path.s, A.path.p[:, 0]), np.interp(sA, A.path.s, A.path.p[:, 1])], 1)
    pb = np.stack([np.interp(sB, B.path.s, B.path.p[:, 0]), np.interp(sB, B.path.s, B.path.p[:, 1])], 1)
    t = cKDTree(pb); d, j = t.query(pa)
    la, ra = half_width(A.xs); lb, rb_ = half_width(B.xs)
    if A.xs == 'tw2' or A.xs == 'dirt': ra = la
    if B.xs == 'tw2' or B.xs == 'dirt': rb_ = lb
    ta = np.stack([np.interp(sA, A.path.s, A.path.t[:, 0]), np.interp(sA, A.path.s, A.path.t[:, 1])], 1)
    tb = np.stack([np.interp(sB[j], B.path.s, B.path.t[:, 0]), np.interp(sB[j], B.path.s, B.path.t[:, 1])], 1)
    v = pb[j] - pa
    sideA = ta[:, 0] * v[:, 1] - ta[:, 1] * v[:, 0] > 0           # B lies on A's left
    sideB = tb[:, 0] * (-v[:, 1]) - tb[:, 1] * (-v[:, 0]) > 0      # A lies on B's left
    wa = np.where(sideA, la, ra); wb = np.where(sideB, lb, rb_)
    # crossing at an angle: the reach across the other road is longer; use the plain sum plus a little
    hit = d < (wa + wb) - 0.3
    ev = []; i = 0
    while i < len(hit):
        if hit[i]:
            k = i
            while k + 1 < len(hit) and hit[k + 1]: k += 1
            ev.append((sA[i], sA[k], sB[j[i:k + 1]].min(), sB[j[i:k + 1]].max(), d[i:k + 1].min()))
            i = k + 1
        else: i += 1
    return ev

JUNCTION = 260.0     # metres from a ramp end within which it may overlap its own host

def exempt(A, B, e):
    a0, a1, b0, b1, _ = e
    if B.id in getattr(A, 'at_grade', ()) or A.id in getattr(B, 'at_grade', ()): return True
    for X, Y, x0, x1 in ((A, B, a0, a1), (B, A, b0, b1)):
        if X.src and X.src[0] == Y.id and x0 < 40: return True
        if X.dst and X.dst[0] == Y.id and x1 > X.path.L - 40: return True
    if A.corridor and A.corridor == B.corridor: return True
    return False

def solve(roads, terrain=None, log=print):
    order = sorted(roads.values(), key=lambda r: (r.rank, r.id))
    done = {}
    S = {r.id: samples(r) for r in roads.values()}
    for r in order:
        s = S[r.id]
        if r.follow and terrain is not None:
            p = np.stack([np.interp(s, r.path.s, r.path.p[:, 0]), np.interp(s, r.path.s, r.path.p[:, 1])], 1)
            zt = terrain(p)
            z = grade_limit(smooth(zt, 25), s, 0.08)
            # pin the ends to their hosts
            for end, host in ((0, r.src), (-1, r.dst)):
                if host and host[0] in done:
                    zh = done[host[0]](host[1]); z = pin(z, s, end, zh, 0.07)
            r.prof = Prof(s, z); done[r.id] = r.prof; continue
        if r.rank == 0 or r.z.get('fixed'):
            r.prof = Prof(s, smoothstep_keys(r.z['keys'], s)); done[r.id] = r.prof; continue
        z0 = done[r.src[0]](r.src[1]) if r.src and r.src[0] in done else r.z['keys'][0][1]
        z1 = done[r.dst[0]](r.dst[1]) if r.dst and r.dst[0] in done else r.z['keys'][-1][1]
        cons = []
        for oid, op in done.items():
            B = roads[oid]
            for e in overlap_events(r, B, s, S[oid]):
                if exempt(r, B, e): continue
                zB = op(np.linspace(max(e[2] - 10, 0), e[3] + 10, 16))
                if oid in r.below: cons.append((e[0] - 12, e[1] + 12, None, zB.min() - CLEAR - 0.1))
                else: cons.append((e[0] - 12, e[1] + 12, zB.max() + CLEAR + 0.1, None))
        g = r.z.get('grade', G_RAMP)
        if getattr(r, 'base_keys', False): z0 = r.z['keys'][0][1]; z1 = r.z['keys'][-1][1]
        for si, zi in host_pins(r, roads, done, s): cons.append((si, si, zi, zi))
        lo = np.maximum(z0 - g * s, z1 - g * (s[-1] - s)); hi = np.minimum(z0 + g * s, z1 + g * (s[-1] - s))
        for a, b, zmin, zmax in cons:
            dist = np.where(s < a, a - s, np.where(s > b, s - b, 0))
            if zmin is not None: lo = np.maximum(lo, zmin - g * dist)
            if zmax is not None: hi = np.minimum(hi, zmax + g * dist)
        bad = lo > hi + 1e-6
        if bad.any(): log(f'  !! {r.id}: cannot meet clearance between {s[bad].min():.0f} and {s[bad].max():.0f} m')
        base = smoothstep_keys(r.z['keys'], s) if getattr(r, 'base_keys', False) else np.zeros_like(s)
        if r.follow_base is not None: base = r.follow_base(s)
        z = np.minimum(np.maximum(base, lo), np.maximum(hi, lo))
        hi2 = np.maximum(hi, lo)
        for _ in range(6):        # vertical curves, always inside the grade-limited envelope
            z = smooth(z, 18)
            z = np.minimum(np.maximum(z, lo), hi2)
            z[0] = z0; z[-1] = z1
        r.prof = Prof(s, z); done[r.id] = r.prof
        r.constraints = cons
    return done

def host_pins(r, roads, done, s):
    """(s, z) where a ramp still shares pavement with the road it leaves or joins: it must sit on that road there"""
    from net import half_width
    out = []
    for host, at_start in ((r.src, True), (r.dst, False)):
        if not host or host[0] not in done: continue
        H = roads[host[0]]; hl, hr = half_width(H.xs); rl, rr = half_width(r.xs)
        idx = np.where(s < 260)[0] if at_start else np.where(s > s[-1] - 260)[0][::-1]
        for i in idx:                       # only the stretch still joined to the host, counted from the end
            p, _ = r.path.at(s[i]); sh, lat = H.path.project(p)
            reach = (hl + rr) if lat > 0 else (hr + rl)
            if abs(lat) >= reach + 1.5: break
            beyond = (sh >= H.path.L - 0.5) if at_start else (sh <= 0.5)      # past the end of a road it continues
            if beyond and abs(s[i] - (0 if at_start else s[-1])) > 2.0: break
            out.append((float(s[i]), float(done[host[0]](sh))))
    return out

def follow_hosts(r, roads, done, s, z):
    """while a ramp still shares pavement with the road it leaves or joins, it must sit exactly on that road"""
    from net import half_width
    w = np.zeros_like(s); zh = np.zeros_like(s)
    for host, at_start in ((r.src, True), (r.dst, False)):
        if not host or host[0] not in done: continue
        H = roads[host[0]]; hl, hr = half_width(H.xs); rl, rr = half_width(r.xs)
        m = (s < 260) if at_start else (s > s[-1] - 260)
        for i in np.where(m)[0]:
            p, _ = r.path.at(s[i]); sh, lat = H.path.project(p)
            reach = (hl + rr) if lat > 0 else (hr + rl)
            wi = np.clip((reach + 2.5 - abs(lat)) / 2.5, 0, 1)
            if wi > w[i]: w[i] = wi; zh[i] = done[host[0]](sh)
    if not w.any(): return z
    # stay on the host a little longer (15 m), then ease off over the next 40 m
    k = max(1, int(15 / STEP)); wm = np.array([w[max(0, i - k):i + k + 1].max() for i in range(len(w))])
    zh = np.where(w > 0, zh, np.interp(s, s[w > 0], zh[w > 0]) if (w > 0).any() else zh)
    ws = np.clip(smooth(wm, 20), 0, 1); ws = np.maximum(ws, wm * 0 + np.where(w >= 0.999, 1.0, 0.0))
    return z * (1 - ws) + zh * ws

def floor_of(s, cons):
    f = np.full_like(s, -1e9)
    for a, b, zmin, zmax in cons:
        if zmin is not None: f = np.where((s >= a) & (s <= b), np.maximum(f, zmin), f)
    return f
def ceil_of(s, cons):
    f = np.full_like(s, 1e9)
    for a, b, zmin, zmax in cons:
        if zmax is not None: f = np.where((s >= a) & (s <= b), np.minimum(f, zmax), f)
    return f
def smooth(z, half):
    k = max(1, int(half / STEP)); w = np.ones(2 * k + 1) / (2 * k + 1)
    zp = np.concatenate([np.full(k, z[0]), z, np.full(k, z[-1])])
    return np.convolve(zp, w, 'valid')
def grade_limit(z, s, g):
    z = z.copy()
    for i in range(1, len(z)): z[i] = np.clip(z[i], z[i - 1] - g * (s[i] - s[i - 1]), z[i - 1] + g * (s[i] - s[i - 1]))
    for i in range(len(z) - 2, -1, -1): z[i] = np.clip(z[i], z[i + 1] - g * (s[i + 1] - s[i]), z[i + 1] + g * (s[i + 1] - s[i]))
    return z
def pin(z, s, end, zh, g):
    d = s - s[0] if end == 0 else s[-1] - s
    w = np.clip(1 - d / max(abs(z[end] - zh) / g, 1), 0, 1)
    return z * (1 - w) + zh * w

def check(roads):
    """every non-junction overlap must be separated by at least CLEAR"""
    S = {r.id: samples(r) for r in roads.values()}
    ids = sorted(roads); rep = []
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            A, B = roads[a], roads[b]
            for e in overlap_events(A, B, S[a], S[b]):
                if exempt(A, B, e): continue
                sa = np.linspace(e[0], e[1], 12)
                # matching points on B: nearest
                pa = np.stack([np.interp(sa, A.path.s, A.path.p[:, 0]), np.interp(sa, A.path.s, A.path.p[:, 1])], 1)
                sb = np.array([B.path.project(p)[0] for p in pa])
                dz = A.prof(sa) - B.prof(sb)
                rep.append(dict(a=a, b=b, sa=(round(e[0]), round(e[1])), min_dz=float(np.abs(dz).min()),
                                ok=bool(np.abs(dz).min() >= CLEAR - 0.02), upper=a if dz.mean() > 0 else b,
                                z=(round(float(A.prof(sa).mean()), 2), round(float(B.prof(sb).mean()), 2))))
    return rep
