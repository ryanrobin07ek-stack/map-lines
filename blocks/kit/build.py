"""Road network -> meshes -> GLB.  usage: python build.py hills|flat OUTDIR"""
import sys, os, math, json, numpy as np
from scipy.spatial import cKDTree, Delaunay
from matplotlib.path import Path as MPath
import net, profile, terrain as T, tex, glb
from glb import grid, box, prism

MEDIAN = net.MEDIAN
GREEN = (0.40, 0.50, 0.24, 1)

# ------------------------------------------------------------------------------------------------ setup
def setup(variant):
    R = net.build()
    nat = T.Natural(variant, R)
    profile.solve(R, terrain=nat, log=lambda *a: None)
    bad = [c for c in profile.check(R) if not c['ok']]
    S = T.sample_roads(R, nat)
    flare(S); noguard(S)
    gr = T.grade(R, nat, S, pads=junction_pads(S))
    return R, nat, S, gr, bad

def corner_poly(c, hw, R=None, n=10):
    """plan outline of a 4-way junction box: square arms of half width hw, rounded kerb corners of radius R"""
    import features as FE
    R = FE.R_KERB if R is None else R; E = hw + R; pts = []
    for k in range(4):
        a = k * math.pi / 2; rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        seg = [(E, -hw), (E, hw)]
        th = np.linspace(-math.pi / 2, -math.pi, n)
        seg += [(E + R * math.cos(q), E + R * math.sin(q)) for q in th[1:-1]]
        seg += [(hw, E)]
        pts += [rot @ np.array(p) for p in seg]
    return np.array(pts) + c

def spui_box(P, pad=0.0):
    import fareast as FA
    return (np.abs(P[:, 0] - FA.SP[0]) < 80 + pad) & (np.abs(P[:, 1] - FA.SP[1]) < 10 + pad)

def rings():
    """[(ring id, centre, radius, group)] for every roundabout"""
    import fareast as FA
    return [('RB', net.RC, net.RR, 'roundabout')] + list(FA.RINGS)

def ring_ids(): return {q[0] for q in rings()}

def bulb_of(d, at_end=True):
    i = -1 if at_end else 0; hw = max(d['hl'][i], d['hr'][i]); Rb = max(14.0, hw + 6.0)
    t = d['t'][i] * (1 if at_end else -1)
    return d['p'][i] + t * (Rb - 4.0), Rb, float(d['z'][i])

def junction_pads(S):
    import features as FE
    pads = [(corner_poly(c['c'], c['hw']), 0.0) for c in FE.CROSS]
    for rid, at_end in FE.BULBS:
        if rid in S:
            ctr, Rb, z = bulb_of(S[rid], at_end); a = np.linspace(0, 2 * np.pi, 33)[:-1]
            pads.append((ctr + np.stack([np.cos(a), np.sin(a)], 1) * (Rb + 3), z))
    return pads

def noguard(S):
    """no guardrails on a ramp's last 50 m into a T, a two-way road or a roundabout, nor anywhere in a signalled junction"""
    import fareast as FA
    RI = ring_ids()
    def soft(h): return h and h[0] in S and (h[0] in RI or net.XS[S[h[0]]['road'].xs]['kind'] == 'twoway' or h[0] in FA.SPUI_IDS)
    for d in S.values():
        r = d['road']; s = d['s']; ng = np.zeros(len(s), bool)
        if r.id in FA.SPUI_IDS: ng[:] = True
        if soft(r.src) or r.tee: ng |= s < 50
        if soft(r.dst) or getattr(r, 'tee_end', False): ng |= s > s[-1] - 50
        d['noguard'] = ng

def flare(S):
    """two-way arms widen by 1.8 m a side over their last 45 m into the roundabout, for a splitter island"""
    for d in S.values():
        r = d['road']
        if net.XS[r.xs]['kind'] != 'twoway':
            if r.xs == 'ramp' and (r.tee or getattr(r, 'tee_end', False)):
                d['flare'] = np.zeros_like(d['s'])
            else: continue
        u = np.zeros_like(d['s'])
        RI = ring_ids()
        if r.dst and r.dst[0] in RI: u = np.maximum(u, 1 - (d['s'][-1] - d['s']) / 45)
        if r.src and r.src[0] in RI: u = np.maximum(u, 1 - d['s'] / 45)
        u = np.clip(u, 0, 1); u = u * u * (3 - 2 * u); d['flare'] = u
        if r.xs == 'ramp': u = u * 0
        d['hl'] = d['hl'] + 1.8 * u; d['hr'] = d['hr'] + 1.8 * u
        ex = np.zeros_like(d['s'])
        for on, dist in ((r.tee, d['s']), (getattr(r, 'tee_end', False), d['s'][-1] - d['s'])):
            if not on: continue
            # rounded kerb corners: the stem widens on both sides as it meets the road it joins
            Rc = 5.0 if r.xs == 'dirt' else 7.0; q = np.clip(dist - 2.0, 0, Rc)
            ex = np.maximum(ex, Rc - np.sqrt(np.maximum(0, Rc * Rc - (Rc - q) ** 2)))
        if ex.any():
            d['hl'] = d['hl'] + ex; d['hr'] = d['hr'] + ex; d['tee_ex'] = ex

def keep_mask(d):
    """samples worth keeping for meshes: curvature, grade changes, attribute changes, at most 12 m apart"""
    s, t, z = d['s'], d['t'], d['z']; n = len(s); keep = np.zeros(n, bool); keep[0] = keep[-1] = True
    ch = np.zeros(n, bool)
    for k in ('kind', 'attL', 'attR', 'med', 'split', 'walled'):
        a = np.asarray(d[k]); c = a[1:] != a[:-1]; ch[1:] |= c; ch[:-1] |= c
    g = np.asarray(d['grp']); c = g[1:] != g[:-1]; ch[1:] |= c; ch[:-1] |= c
    for k, tol in (('hl', 0.04), ('hr', 0.04), ('dirt', 0.05)):
        a = d[k]; c = np.abs(np.diff(a)) > 1e-6; ch[1:] |= c; ch[:-1] |= c
    sh = d['shade'][:, 0]; c = np.abs(np.diff(sh)) > 1e-3; ch[1:] |= c; ch[:-1] |= c
    keep |= ch
    last = 0; dzl = np.gradient(z, s)
    for i in range(1, n):
        if keep[i]: last = i; continue
        ds = s[i] - s[last]
        ang = math.degrees(math.acos(max(-1.0, min(1.0, float(t[i] @ t[last])))))
        zl = z[last] + dzl[last] * ds
        if ds >= 12.0 or ang > 0.8 or abs(z[i] - zl) > 0.03:
            keep[i - 1 if i - 1 > last else i] = True; last = i - 1 if i - 1 > last else i
    return keep

class Index:
    """all road samples, for 'is this point on another road's pavement' queries"""
    def __init__(self, S):
        self.ids = list(S); ri = []; P = []; Tt = []; N = []; Z = []; HL = []; HR = []
        for k, rid in enumerate(self.ids):
            d = S[rid]; n = len(d['s'])
            ri.append(np.full(n, k)); P.append(d['p']); Tt.append(d['t']); N.append(d['n']); Z.append(d['z']); HL.append(d['hl']); HR.append(d['hr'])
        self.ri = np.concatenate(ri); self.P = np.concatenate(P); self.T = np.concatenate(Tt); self.N = np.concatenate(N)
        self.Z = np.concatenate(Z); self.HL = np.concatenate(HL); self.HR = np.concatenate(HR)
        self.tree = cKDTree(self.P); self.k = {rid: i for i, rid in enumerate(self.ids)}
    def on(self, Q, zq, me=None, only=None, dz=(-0.8, 0.8), margin=0.0, k=48, rad=11.0):
        """bool per query: inside another road's pavement with z - zq within dz"""
        Q = np.asarray(Q, float); zq = np.asarray(zq, float)
        d, j = self.tree.query(Q, k=k, distance_upper_bound=rad)
        v = j < len(self.P); jj = np.where(v, j, 0)
        rel = Q[:, None, :] - self.P[jj]
        al = (rel * self.T[jj]).sum(2); la = (rel * self.N[jj]).sum(2)
        dzz = self.Z[jj] - zq[:, None]
        ok = v & (np.abs(al) <= 1.3) & (la <= self.HL[jj] + margin) & (la >= -self.HR[jj] - margin) & (dzz > dz[0]) & (dzz < dz[1])
        if me is not None: ok &= self.ri[jj] != self.k[me]
        if only is not None: ok &= self.ri[jj] == self.k[only]
        return ok.any(1)

def runs_of(mask):
    """[(i0, i1)] inclusive index ranges of True runs"""
    m = np.concatenate([[False], mask, [False]]).astype(int); d = np.diff(m)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1))

TEE_POINTS = []
RAIL_POINTS = []

def region(rid, d):
    r = d['road']; g = np.full(len(d['s']), r.group, dtype=object)
    if rid.startswith('M2') or rid == 'SKY': g[:] = 'dual'
    dc = np.hypot(*(d['p'] - net.CL).T); dh = np.hypot(*(d['p'] - net.HJ).T)
    g[dc < 760] = 'cloverleaf'; g[dh < 1000] = 'stack'
    if rid in ('M1F', 'M1R'): g[np.hypot(*(d['p'] - net.RC).T) < 70] = 'roundabout'
    if rid in ('SHF', 'SHR'): g[np.hypot(*(d['p'] - net.CL).T) > 0] = 'superhighway'
    tg = 'underground_tunnel' if (rid[:2] in ('SH', 'W2')) else ('uturn_underpass' if rid == 'UU' else 'tunnel')
    if rid in ('SHF', 'SHR'):
        x = d['p'][:, 0]; y = d['p'][:, 1]; on = y < -2400
        import features as FE
        g[on & (x > FE.XS1 - 120) & (x < FE.XE2 + 120)] = 'uturn_slot'
        g[on & (x > FE.X_OU - 560) & (x < FE.X_OU + FE.R_OU + 40)] = 'uturn_overpass'
        g[on & (x > FE.X_UU - FE.R_UU - 40) & (x < FE.X_UU + 600)] = 'uturn_underpass'
        g[on & (x < FE.X_SPLIT + 150) & (x > -2300)] = 'underground_tunnel'
    if rid.startswith('W2'): g[np.hypot(*(d['p'] - [-1300, -2600]).T) < 600] = 'underground_tunnel'
    g[d['kind'] == 2] = tg
    for tp in TEE_POINTS:
        g[np.hypot(*(d['p'] - tp).T) < 40] = 'tjunctions'
    import features as FE
    for c in FE.CROSS:
        g[np.hypot(*(d['p'] - c['c']).T) < c['E'] + 60] = f"crossroad_{c['k']}_lane" + ('s' if c['k'] > 1 else '')
    import east as EA
    if rid.startswith('M5'): g[:] = 'east_motorways'
    g[np.hypot(*(d['p'] - EA.TURBINE).T) < 900] = 'turbine'
    g[np.hypot(*(d['p'] - EA.DDI).T) < 560] = 'diverging_diamond'
    if rid.startswith('R9'): g[:] = 'diverging_diamond'
    g[np.hypot(*(d['p'] - EA.TRUMPET).T) < 600] = 'trumpet'
    import fareast as FA
    if rid.startswith('M7'): g[:] = 'far_east'
    if rid in ('M3F', 'M3R'): g[d['p'][:, 0] > 4700] = 'far_east'
    if rid.startswith('R9'): g[d['p'][:, 0] > 5600] = 'three_level_roundabout'
    for c, rad, nm in ((FA.DT, 800, 'directional_t'), (FA.RF, 520, 'roundabout_flyover'), (FA.DM, 520, 'diamond'),
                       (FA.TL, 640, 'three_level_roundabout'), (FA.SP, 520, 'spui'), (FA.DB, 480, 'dumbbell'), (FA.PC, 560, 'parclo')):
        g[np.hypot(*(d['p'] - c).T) < rad] = nm
    whole = dict(R10W='roundabout_flyover', R10E='roundabout_flyover', R11='diamond', R12='spui', R13w='dumbbell', R13c='dumbbell',
                 R13e='dumbbell', R14='parclo')
    if rid in whole: g[:] = whole[rid]
    if rid in ('M1F', 'M1R'):
        import features as FE
        y = d['p'][:, 1]; near = np.abs(d['p'][:, 0] - FE.SOUTH_X) < 40
        g[near & (y > FE.SPLIT_Y[0] - 260) & (y < FE.SPLIT_Y[1] + 260)] = 'split_level'
        g[near & (y > FE.SUNK_Y[0] - 80) & (y < FE.SUNK_Y[1] + 80)] = 'deep_cut'
    for (pt, name) in RAIL_POINTS:
        g[np.hypot(*(d['p'] - pt).T) < (170 if rid == 'RL' else 60)] = name
    return g

# ------------------------------------------------------------------------------------------------ helpers
def sub(v, rel):
    return v if np.ndim(v) == 0 else np.asarray(v)[rel]

def lift(d, idx, lat, dz):
    xy = d['p'][idx] + d['n'][idx] * np.broadcast_to(lat, idx.shape)[:, None]
    return np.concatenate([xy, (d['zd'][idx] + np.broadcast_to(dz, idx.shape))[:, None]], 1)

def kept(d, i0, i1):
    idx = np.arange(i0, i1 + 1); m = d['keep'][idx].copy(); m[0] = m[-1] = True
    return idx[m], np.where(m)[0]

def section(scene, group, mat, d, i0, i1, prof, color=None, vscale=4.0, uscale=4.0, closed=False):
    """extrude a cross-section prof = [(lat, dz) ...] (each lat/dz scalar or per-sample array over i0..i1) along
    samples i0..i1. Faces point to the left of the right->left order (i.e. up for a flat right->left section)."""
    if i1 <= i0: return
    idx, rel = kept(d, i0, i1)
    pts = np.stack([lift(d, idx, sub(a, rel), sub(b, rel)) for a, b in prof], 1)          # (n, M, 3)
    u = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=1), axis=2).mean(0))]) / uscale
    v = d['s'][idx] / vscale
    UV = np.stack([np.broadcast_to(u[None, :], pts.shape[:2]), np.broadcast_to(v[:, None], pts.shape[:2])], -1)
    C = None
    if color is not None:
        C = np.ones(pts.shape[:2] + (4,))
        C[...] = color if np.ndim(color) == 1 else np.asarray(color)[idx][:, None, :]
    P, N, UV, C, I = grid(pts, UV, C)
    scene.m(group, mat).add(P, N, UV, C, I)

def faces(scene, group, mat, d, i0, i1, prof, color=None, **kw):
    """like section but every segment of the profile gets its own vertices (crisp edges)"""
    for k in range(len(prof) - 1):
        section(scene, group, mat, d, i0, i1, prof[k:k + 2], color, **kw)

def add_box(scene, group, mat, c, t, h, l, w, color=(1, 1, 1, 1)):
    """box centred at c (x, y, z): length l along tangent t (2d), width w across, height h"""
    t3 = np.array([t[0], t[1], 0.0]); n3 = np.array([-t[1], t[0], 0.0])
    P, N, UV, I = box(c, t3, n3, [0, 0, 1], l / 2, w / 2, h / 2)
    scene.m(group, mat).add(P, N, UV, np.array(color), I)

def inst(scene, group, proto, c, t, z, sz=1.0):
    scene.inst(group, proto, (c[0], c[1], z), math.atan2(t[1], t[0]), sz)

def cylinder(scene, group, mat, c, r, z0, z1, k=10, color=(1, 1, 1, 1)):
    a = np.linspace(0, 2 * np.pi, k, endpoint=False)
    base = np.stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)], 1)
    P, N, UV, I = prism(base, z0, z1)
    scene.m(group, mat).add(P, N, UV, np.array(color), I)

# ------------------------------------------------------------------------------------------------ markings
def line(scene, group, mat, d, i0, i1, lat, w, dash=None, gap=None, enabled=None, dz=0.025, phase=0.0):
    s = d['s'][i0:i1 + 1]
    if len(s) < 2: return
    idx, rel = kept(d, i0, i1)
    pts_s = [d['s'][idx]]
    if dash:
        per = dash + gap; k0 = math.floor((s[0] - phase) / per); k1 = math.ceil((s[-1] - phase) / per)
        e = phase + np.arange(k0, k1 + 1) * per
        pts_s += [e, e + dash]
    ss = np.unique(np.clip(np.concatenate(pts_s), s[0], s[-1]))
    mid = (ss[:-1] + ss[1:]) / 2
    on = np.ones(len(mid), bool)
    if dash: on &= ((mid - phase) % (dash + gap)) < dash
    if enabled is not None: on &= np.interp(mid, s, enabled[i0:i1 + 1].astype(float)) > 0.5
    if not on.any(): return
    if np.ndim(lat) and len(lat) == len(d['s']): lat = np.asarray(lat)[i0:i1 + 1]
    latv = np.interp(ss, s, np.broadcast_to(lat, s.shape) if np.ndim(lat) == 0 else lat)
    px = np.interp(ss, s, d['p'][i0:i1 + 1, 0]); py = np.interp(ss, s, d['p'][i0:i1 + 1, 1])
    nx = np.interp(ss, s, d['n'][i0:i1 + 1, 0]); ny = np.interp(ss, s, d['n'][i0:i1 + 1, 1])
    z = np.interp(ss, s, d['zd'][i0:i1 + 1]) + dz
    c = np.stack([px + nx * latv, py + ny * latv], 1); nn = np.stack([nx, ny], 1)
    Rr = np.concatenate([c - nn * w / 2, z[:, None]], 1); Ll = np.concatenate([c + nn * w / 2, z[:, None]], 1)
    used = np.zeros(len(ss), bool); used[:-1] |= on; used[1:] |= on
    remap = -np.ones(len(ss), int); remap[used] = np.arange(used.sum())
    seg = np.where(on)[0]
    a = remap[seg]; b = remap[seg + 1]; m = used.sum()
    I = np.stack([a, b, m + b, a, m + b, m + a], 1).ravel()
    P = np.concatenate([Rr[used], Ll[used]]); N = np.tile([0, 0, 1.0], (len(P), 1)); UV = np.zeros((len(P), 2))
    scene.m(group, mat).add(P, N, UV, (1, 1, 1, 1), I)

# ------------------------------------------------------------------------------------------------ the builder
class Builder:
    def __init__(self, variant):
        self.variant = variant
        self.R, self.nat, self.S, self.gr, self.bad = setup(variant)
        RAIL_POINTS.clear()
        if 'RL' in self.S:
            from scipy.spatial import cKDTree as KD
            rl = self.S['RL']; kt = KD(rl['p'])
            for rid2, nm in (('L23', 'rail_under_road'), ('AS1', 'road_under_rail'), ('A', 'road_under_rail')):
                if rid2 not in self.S: continue
                dd, j = kt.query(self.S[rid2]['p']); i2 = int(np.argmin(dd)); RAIL_POINTS.append((self.S[rid2]['p'][i2], nm))
        TEE_POINTS.clear(); TEE_POINTS.extend(self.S[k]['p'][0] for k, v in self.S.items() if v['road'].tee)
        self.X = Index(self.S); self.sc = glb.Scene(); self.portals = []; self.barriers = []; self.extra_zones = []; self.report = dict(piers=0, portals=0)
        self.ground = lambda P: T.bilinear(self.gr, np.atleast_2d(P))
        for rid, d in self.S.items():
            r = d['road']
            bias = -0.03 if (r.src or r.dst) else 0.0
            if r.id.startswith('S3'): bias = -0.04
            if r.id == 'R9W': bias = -0.02
            d['zd'] = d['z'] + bias
            if net.XS[r.xs]['kind'] == 'rail': d['zd'] = d['z'] - 0.75     # formation level; rail tops are at z
            d['grp'] = region(rid, d)
        self.classify()

    def classify(self):
        X = self.X
        for rid, d in self.S.items():
            r = d['road']; p, n, z = d['p'], d['n'], d['z']
            d['attL'] = X.on(p + n * (d['hl'] + 0.4)[:, None], z, me=rid)
            d['attR'] = X.on(p - n * (d['hr'] + 0.4)[:, None], z, me=rid)
            d['med'] = np.zeros(len(z), bool)
            if r.corridor and r.id[:2] in ('M1', 'M2', 'M3', 'SH', 'W2'):
                partner = r.corridor + ('R' if r.side == 'F' else 'F')
                if partner in self.S:
                    d['med'] = X.on(p - n * (d['hr'] + MEDIAN + 0.6)[:, None], z, only=partner, dz=(-1.5, 1.5)) & ~d['attR']
            d['split'] = np.zeros(len(z), bool); d['zp'] = z.copy()
            if rid in ('M1F', 'M1R'):
                from scipy.spatial import cKDTree as KD
                other = self.S['M1R' if rid == 'M1F' else 'M1F']; kt = KD(other['p'])
                dd, j = kt.query(p - n * (d['hr'] + MEDIAN + 4.5)[:, None])
                d['zp'] = np.where(dd < 8, other['z'][j], z)
                d['split'] = (np.abs(d['zp'] - z) > 0.8) & (dd < 8)
                d['med'] = d['med'] & ~d['split']
            above = X.on(p, z, me=rid, dz=(1.8, 80.0), margin=1.0)
            shade = np.where(d['kind'] == 2, 0.62, np.where(above, 0.78, 1.0))
            sm = np.convolve(np.pad(shade, 3, mode='edge'), np.ones(7) / 7, 'valid')
            d['shade'] = np.stack([sm, sm, sm, np.ones_like(sm)], 1)
            d['keep'] = keep_mask(d)

    # -------------------------------------------------------------------------------------- per road
    def road(self, rid):
        d = self.S[rid]; r = d['road']; xs = net.XS[r.xs]; n = len(d['s'])
        rail = xs['kind'] == 'rail'
        for gi0, gi1 in self.group_runs(d):
            g = d['grp'][gi0]
            if rail: self.track(d, gi0, gi1, g)
            else:
                self.pavement(d, gi0, gi1, g)
                self.markings(d, gi0, gi1, g)
            for k in (0, 1, 2):
                for i0, i1 in runs_of(d['kind'][gi0:gi1 + 1] == k):
                    a, b = gi0 + i0, min(gi0 + i1 + 1, n - 1)
                    if k == 0: self.grade_sides(d, a, b, g)
                    elif k == 1: self.bridge(d, a, b, g)
                    else: self.tunnel(d, a, b, g)
        if (d['kind'] == 1).any(): self.piers(d)
        if (d['kind'] == 2).any(): self.find_portals(d)

    def group_runs(self, d):
        g = d['grp']; out = []; i0 = 0
        for i in range(1, len(g) + 1):
            if i == len(g) or g[i] != g[i0]:
                out.append((i0, min(i, len(g) - 1))); i0 = i
        return out

    def pavement(self, d, i0, i1, g):
        dirt, cab = d['dirt'], d['cab']
        sl = slice(i0, i1 + 1)
        for a, b_ in runs_of((dirt[sl] < 0.999) & (cab[sl] < 0.999)):
            A, B = i0 + max(a - 1, 0), min(i0 + b_ + 1, i1)
            section(self.sc, g, 'asphalt', d, A, B, [(-d['hr'][A:B + 1], 0), (d['hl'][A:B + 1], 0)], color=d['shade'])
        for a, b_ in runs_of(dirt[sl] > 0):
            A, B = i0 + max(a - 1, 0), min(i0 + b_ + 1, i1)
            c = np.ones((len(dirt), 4)); c[:, 3] = np.clip(dirt * 1.15, 0, 1)
            wid = np.maximum(d['hl'], 2.6 + 0.6); wr = np.maximum(d['hr'], 2.6 + 0.6)
            section(self.sc, g, 'dirt', d, A, B, [(-wr[A:B + 1], 0.012), (0, 0.03), (wid[A:B + 1], 0.012)], color=c, uscale=5.2, vscale=5.2)
        for a, b_ in runs_of(cab[sl] > 0):
            A, B = i0 + max(a - 1, 0), min(i0 + b_ + 1, i1)
            c = d['shade'].copy(); c[:, 3] = np.clip(cab * 1.1, 0, 1)
            hl, hr = d['hl'][A:B + 1], d['hr'][A:B + 1]
            section(self.sc, g, 'cabro', d, A, B, [(-hr, 0.012), (hl, 0.012)], color=c, uscale=1.0, vscale=1.0)
            # charcoal edging band and kerbs where the street is fully paved with blocks
            for e0, e1 in runs_of(cab[A:B + 1] > 0.6):
                E0, E1 = A + e0, A + e1
                h1, h2 = d['hl'][E0:E1 + 1], d['hr'][E0:E1 + 1]
                for k0, k1 in runs_of(~d['attL'][E0:E1 + 1]):
                    K0, K1 = E0 + k0, E0 + k1; hk = d['hl'][K0:K1 + 1]
                    section(self.sc, g, 'cabro_edge', d, K0, K1, [(hk - 0.45, 0.016), (hk, 0.016)], color=d['shade'], uscale=1.0, vscale=1.0)
                for k0, k1 in runs_of(~d['attR'][E0:E1 + 1]):
                    K0, K1 = E0 + k0, E0 + k1; hk = d['hr'][K0:K1 + 1]
                    section(self.sc, g, 'cabro_edge', d, K0, K1, [(-hk, 0.016), (-hk + 0.45, 0.016)], color=d['shade'], uscale=1.0, vscale=1.0)
                for side, hh, att in (('L', h1, d['attL'][E0:E1 + 1]), ('R', h2, d['attR'][E0:E1 + 1])):
                    sgn = 1 if side == 'L' else -1
                    for k0, k1 in runs_of(~att):
                        K0, K1 = E0 + k0, E0 + k1; hk = hh[k0:k1 + 1]
                        prof = [(sgn * hk, 0.0), (sgn * hk, 0.15), (sgn * (hk + 0.18), 0.15), (sgn * (hk + 0.18), -0.3)]
                        if side == 'R': prof = prof[::-1]
                        faces(self.sc, g, 'concrete', d, K0, K1, prof, color=(0.86, 0.86, 0.84, 1), uscale=1.0)

    def markings(self, d, i0, i1, g):
        r = d['road']; xs = net.XS[r.xs]; lw = xs.get('lane_w', net.LANE); W = xs['lanes'] * lw
        if (d['dirt'][i0:i1 + 1] > 0.5).all() or (d['cab'][i0:i1 + 1] > 0.5).all(): return
        clean = (d['dirt'] < 0.05) & (d['cab'] < 0.05)
        sc = self.sc
        if xs['kind'] == 'twoway':
            fl = d.get('flare', np.zeros(len(d['s'])))
            ex = d.get('tee_ex', np.zeros(len(d['s'])))
            import features as FE
            quiet = np.zeros(len(d['s']), bool)
            for c in FE.CROSS: quiet |= np.hypot(*(d['p'] - c['c']).T) < c['E'] + 6.5
            quiet |= spui_box(d['p'])
            ok = clean & ~quiet
            el = d['W'] / 2 + 0.1 + (d['hl'] - d['hr']) / 2 * 0 + 1.8 * fl
            line(sc, g, 'mark_white', d, i0, i1, el, 0.15, enabled=ok & ~d['attL'] & (ex < 0.3))
            line(sc, g, 'mark_white', d, i0, i1, -el, 0.15, enabled=ok & ~d['attR'] & (ex < 0.3))
            npd = d['nl'] // 2
            if npd.max() <= 1:
                line(sc, g, 'mark_white', d, i0, i1, 0.0, 0.12, dash=4.0, gap=8.0, enabled=ok & (fl < 0.05))
                line(sc, g, 'mark_white', d, i0, i1, 0.0, 0.12, enabled=ok & (fl >= 0.05) & (fl < 0.2))
            else:
                for off in (-0.17, 0.17): line(sc, g, 'mark_yellow', d, i0, i1, off, 0.12, enabled=ok)
                for k in range(1, int(npd.max())):
                    for sg in (1, -1):
                        line(sc, g, 'mark_white', d, i0, i1, sg * k * lw, 0.13, dash=3.0, gap=6.0, enabled=ok & (npd > k))
            return
        dual = r.corridor is not None or r.id.startswith('M')
        Wv = d['W']; nl = d['nl']
        near = Wv / 2 + 0.12; off = -Wv / 2 - 0.12
        attL, attR = d['attL'], d['attR']
        if r.xs == 'circ':
            line(sc, g, 'mark_white', d, i0, i1, near, 0.15, dash=6.0, gap=1.0, enabled=~attL)
            line(sc, g, 'mark_white', d, i0, i1, off, 0.15)
            line(sc, g, 'mark_white', d, i0, i1, 0.0, 0.12, dash=2.0, gap=4.0)
            return
        import east as EA
        qz = np.zeros(len(d['s']), bool)
        if r.id.startswith('R9'):
            for xc in (EA.DDI[0] - 130, EA.DDI[0] + 130): qz |= np.abs(d['p'][:, 0] - xc) < 48
        import fareast as FA
        if r.id in FA.SPUI_IDS: qz |= spui_box(d['p'], 10.0)
        attL = attL | qz; attR = attR | qz
        line(sc, g, 'mark_white', d, i0, i1, near, 0.2, enabled=~attL)
        if xs['lanes'] >= 2: line(sc, g, 'mark_white', d, i0, i1, near, 0.3, dash=1.0, gap=1.0, enabled=attL)
        line(sc, g, 'mark_yellow' if dual else 'mark_white', d, i0, i1, off, 0.15, enabled=~attR)
        for k in range(1, int(nl.max())):
            line(sc, g, 'mark_white', d, i0, i1, -Wv / 2 + k * lw, 0.15, dash=3.0, gap=6.0, enabled=(nl > k) & ~qz)

    # -------------------------------------------------------------------------------------- at grade
    def grade_sides(self, d, a, b, g):
        r = d['road']; xs = net.XS[r.xs]; sc = self.sc
        hl, hr = d['hl'][a:b + 1], d['hr'][a:b + 1]
        for side in ('L', 'R'):
            att = d['att' + side][a:b + 1]
            med = d['med'][a:b + 1] if side == 'R' else np.zeros(len(att), bool)
            sgn = 1 if side == 'L' else -1; h = hl if side == 'L' else hr
            spl = d['split'][a:b + 1] if side == 'R' else np.zeros(len(att), bool)
            wal = d['walled'][a:b + 1] if side == 'L' else np.zeros(len(att), bool)
            for i0, i1 in runs_of(spl & ~att):
                self.split_wall(d, a + i0, a + i1, g)
            for i0, i1 in runs_of(wal & ~att):
                self.cut_wall(d, a + i0, a + i1, g)
            for i0, i1 in runs_of(~att & ~med & ~spl & ~wal):
                A, B = a + i0, a + i1
                hh = h[i0:i1 + 1]
                if xs.get('town'):
                    kp = [(sgn * hh, 0.0), (sgn * hh, 0.15)]
                    if side == 'R': kp = kp[::-1]
                    faces(sc, g, 'concrete', d, A, B, kp, color=(0.85, 0.85, 0.83, 1), uscale=1.0)
                    sp = [(sgn * hh, 0.15), (sgn * (hh + 3.0), 0.17)]
                    if side == 'R': sp = sp[::-1]
                    section(sc, g, 'sidewalk', d, A, B, sp, color=(1, 1, 1, 1), uscale=1.0, vscale=1.0)
                    hh = hh + 3.0
                    self.town_lights(d, A, B, g, sgn * (hh - 2.4), side)
                    prof = [(sgn * hh, 0.17), (sgn * (hh + 2.0), -0.32), (sgn * (hh + 2.0), -1.6)]
                    if side == 'L': prof = prof[::-1]
                    faces(sc, g, 'verge', d, A, B, prof, color=GREEN, uscale=4.0)
                    continue
                prof = [(sgn * hh, 0.0), (sgn * (hh + 2.6), -0.32), (sgn * (hh + 2.6), -1.6)]
                if side == 'L': prof = prof[::-1]
                col = np.array(GREEN) * np.array([1, 1, 1, 1.0])
                faces(sc, g, 'verge', d, A, B, prof, color=col, uscale=4.0)
                if r.xs == 'ramp' or (r.xs == 'svc' and side == 'R') or r.id.startswith('CL'):
                    ng = d.get('noguard', np.zeros(len(d['s']), bool))[A:B + 1]
                    for j0, j1 in runs_of(~ng):
                        if j1 - j0 >= 2: self.guardrail(d, A + j0, A + j1, g, sgn * (hh[j0:j1 + 1] + 0.9), sgn)
                if xs['kind'] != 'rail' and r.xs != 'circ' and r.id != 'RB' and not (d['dirt'][A:B + 1] > 0.5).any() and not (d['cab'][A:B + 1] > 0.5).any():
                    self.delineators(d, A, B, g, sgn * (hh + 1.1))
            for i0, i1 in runs_of(med):
                A, B = a + i0, a + i1
                hh = h[i0:i1 + 1]
                faces(sc, g, 'verge', d, A, B, [(-(hh + MEDIAN / 2), -0.08), (-hh, 0.0)], color=GREEN)
                if r.side == 'F':
                    nearj = (d['s'][A:B + 1] > 30) & (d['s'][A:B + 1] < d['s'][-1] - 30)
                    for j0, j1 in runs_of(nearj):
                        self.guardrail(d, A + j0, A + j1, g, -(hh[j0:j1 + 1] + MEDIAN / 2), 0, double=True)
                    self.lamps(d, A, B, g, -(hh + MEDIAN / 2))

    def split_wall(self, d, a, b, g):
        """split-level: the higher carriageway gets a retaining wall down to the lower one, with a parapet on top;
        the lower one gets a paved strip along the foot of that wall"""
        sc = self.sc; hh = d['hr'][a:b + 1]; zd = d['zd'][a:b + 1]; zp = d['zp'][a:b + 1]; conc = (0.80, 0.79, 0.76, 1)
        hi = zd > zp
        for i0, i1 in runs_of(hi):
            A, B = a + i0, a + i1; h = hh[i0:i1 + 1]; foot = (zp[i0:i1 + 1] - zd[i0:i1 + 1]) - 0.35
            prof = [(-(h + 0.55), foot), (-(h + 0.55), 1.05), (-(h + 0.3), 1.05), (-(h + 0.22), 0.33), (-(h + 0.06), 0.08), (-h, 0.0)]
            faces(sc, g, 'concrete', d, A, B, prof, color=conc, uscale=2.0)
            self.bar(d, A, B, -(h + 0.3), 'parapet')
            # terrain: held down on the low side of the wall line, up under the high carriageway
            self.wall_zones(d, A, B, -(h + 0.55), side_low=+1, zlow=d['zp'][A:B + 1] - 0.35, zhigh=d['zd'][A:B + 1] - 0.35, front=13, back=12)
        for i0, i1 in runs_of(~hi):
            A, B = a + i0, a + i1; h = hh[i0:i1 + 1]
            faces(sc, g, 'concrete', d, A, B, [(-(h + 2.45), 0.0), (-h, 0.0)], color=(0.72, 0.72, 0.70, 1), uscale=2.0)

    def cut_wall(self, d, a, b, g):
        """deep cutting: a gutter, then a vertical retaining wall up to the ground, with a parapet above ground"""
        sc = self.sc; hh = d['hl'][a:b + 1]; zd = d['zd'][a:b + 1]; conc = (0.78, 0.77, 0.74, 1)
        outer = d['p'][a:b + 1] + d['n'][a:b + 1] * (hh + 5.0)[:, None]
        top = np.maximum(self.nat(outer), zd + 0.8) - zd
        top = np.convolve(np.pad(top, 4, mode='edge'), np.ones(9) / 9, 'valid')
        faces(sc, g, 'concrete', d, a, b, [(hh, 0.0), (hh + 1.0, -0.06)], color=(0.70, 0.70, 0.68, 1), uscale=1.0)
        prof = [(hh + 1.0, -0.06), (hh + 1.0, top + 1.1), (hh + 1.45, top + 1.1), (hh + 1.45, top - 0.2)]
        faces(sc, g, 'concrete', d, a, b, prof, color=conc, uscale=2.0)
        self.bar(d, a, b, hh + 1.0, 'wall')
        self.wall_zones(d, a, b, hh + 1.0, side_low=+1, zlow=zd - 0.35, zhigh=zd + top - 0.15, front=20, back=14)

    def wall_zones(self, d, a, b, lat, side_low, zlow, zhigh, front, back):
        """terrain split zones along a wall line, about 12 m each. side_low: -1 when the low side is to the right of
        the wall's road direction... measured as: +1 = the road (low side) lies towards -n from the wall"""
        lat = np.broadcast_to(lat, (b - a + 1,)) if np.ndim(lat) == 0 else np.asarray(lat)
        W = d['p'][a:b + 1] + d['n'][a:b + 1] * lat[:, None]
        for k0 in range(0, len(W) - 1, 6):
            k1 = min(k0 + 6, len(W) - 1)
            if k1 <= k0: break
            v = W[k1] - W[k0]; L = float(np.hypot(*v));
            if L < 0.5: continue
            u = v / L; nrm = d['n'][a + k0]
            o = -nrm if side_low > 0 else nrm          # points from the wall towards the low side
            self.extra_zones.append(dict(pf=(W[k0] + W[k1]) / 2, n=u, o=o, lo=-L / 2 - 0.4, hi=L / 2 + 0.4, inset=0.0,
                                         zf=float(np.min(zlow[k0:k1 + 1])), zb=float(np.max(zhigh[k0:k1 + 1])), front=front, back=back))

    def bar(self, d, a, b, lat, kind):
        lat = np.broadcast_to(lat, (b - a + 1,)) if np.ndim(lat) == 0 else np.asarray(lat)
        xy = d['p'][a:b + 1] + d['n'][a:b + 1] * lat[:, None]
        self.barriers.append((d['road'].id, kind, a, b, np.concatenate([xy, d['zd'][a:b + 1, None]], 1)))

    def guardrail(self, d, a, b, g, lat, sgn, double=False):
        """W-beam on posts. sgn: +1 rail faces right (road on the right of it) ... we draw double-sided anyway"""
        if b - a < 2: return
        self.bar(d, a, b, lat, 'guardrail')
        z0 = 0.0
        for off in ((-0.12, 0.12) if double else (0.0,)):
            lt = lat + (off if np.ndim(lat) == 0 else off)
            prof = [(lt - 0.08 * (sgn or 1) if not double else lt, 0.50), (lt, 0.58), (lt - 0.05, 0.64), (lt, 0.70), (lt - 0.08 * (sgn or 1) if not double else lt, 0.78)]
            section(self.sc, g, 'guardrail', d, a, b, prof, color=None, uscale=1.0, vscale=4.0)
        s = d['s']
        for sp in np.arange(s[a] + 1.0, s[b], 4.0):
            i = min(int(np.searchsorted(s, sp)), len(s) - 1)
            lt = lat if np.ndim(lat) == 0 else lat[min(i - a, len(lat) - 1)]
            c = d['p'][i] + d['n'][i] * lt
            inst(self.sc, g, 'post', c, d['t'][i], d['zd'][i] - 0.12)

    def delineators(self, d, a, b, g, lat):
        s = d['s']
        for sp in np.arange(math.ceil(s[a] / 50) * 50, s[b], 50.0):
            i = min(int(np.searchsorted(s, sp)), len(s) - 1)
            lt = lat if np.ndim(lat) == 0 else lat[min(i - a, len(lat) - 1)]
            c = d['p'][i] + d['n'][i] * lt; z = d['zd'][i] - 0.2
            inst(self.sc, g, 'delineator', c, d['t'][i], z)

    def lamps(self, d, a, b, g, lat):
        s = d['s']
        for sp in np.arange(math.ceil(s[a] / 45) * 45 + 10, s[b] - 5, 45.0):
            i = min(int(np.searchsorted(s, sp)), len(s) - 1)
            lt = lat if np.ndim(lat) == 0 else lat[min(i - a, len(lat) - 1)]
            c = d['p'][i] + d['n'][i] * lt; z = d['zd'][i]; t = d['t'][i]; nn = d['n'][i]
            inst(self.sc, g, 'streetlight', c, t, z)

    # -------------------------------------------------------------------------------------- bridges
    def bridge(self, d, a, b, g):
        sc = self.sc; hl, hr = d['hl'][a:b + 1], d['hr'][a:b + 1]
        attL, attR, med = d['attL'][a:b + 1], d['attR'][a:b + 1], d['med'][a:b + 1]
        # outer extents of the deck on each side
        eL = np.where(attL, hl, hl + 0.55)
        eR = np.where(attR, hr, np.where(med, hr + MEDIAN / 2, hr + 0.55))
        conc = (0.78, 0.77, 0.74, 1)
        # soffit and fascia (normals down / outwards): run left -> right below the deck
        faces(sc, g, 'concrete', d, a, b, [(eL, -0.05), (eL, -1.05), (eL - 1.2, -1.75), (-eR + 1.2, -1.75), (-eR, -1.05), (-eR, -0.05)], color=conc)
        for side in ('L', 'R'):
            att = d['att' + side][a:b + 1]
            m = med if side == 'R' else np.zeros(len(att), bool)
            h = hl if side == 'L' else hr; sgn = 1 if side == 'L' else -1
            for i0, i1 in runs_of(~att & ~m):
                A, B = a + i0, a + i1; hh = h[i0:i1 + 1]
                prof = [(sgn * hh, 0.0), (sgn * (hh + 0.06), 0.08), (sgn * (hh + 0.22), 0.33), (sgn * (hh + 0.3), 1.05),
                        (sgn * (hh + 0.55), 1.05), (sgn * (hh + 0.55), -0.05)]
                if side == 'R': prof = prof[::-1]
                faces(sc, g, 'concrete', d, A, B, prof, color=conc, uscale=2.0)
                self.bar(d, A, B, sgn * (hh + 0.3), 'parapet')
            for i0, i1 in runs_of(m):
                A, B = a + i0, a + i1; hh = h[i0:i1 + 1]
                faces(sc, g, 'concrete', d, A, B, [(-(hh + MEDIAN / 2), 0.0), (-hh, 0.0)], color=conc)
                if d['road'].side == 'F':
                    c = -(hh + MEDIAN / 2)
                    faces(sc, g, 'concrete', d, A, B, [(c - 0.3, 0.0), (c - 0.12, 0.33), (c - 0.08, 0.85), (c + 0.08, 0.85), (c + 0.12, 0.33), (c + 0.3, 0.0)], color=conc, uscale=1.0)
                    self.bar(d, A, B, c, 'median_barrier')
                    self.lamps(d, A, B, g, c)
        # abutments where the deck meets the ground
        n = len(d['s'])
        for i in (a, b):
            if 0 < i < n - 1 and d['kind'][i - 1 if i == a else i + 1] == 0:
                p = d['p'][i] + d['n'][i] * ((hl[0 if i == a else -1] - hr[0 if i == a else -1]) / 2)
                W = (hl[0 if i == a else -1] + hr[0 if i == a else -1]) + 1.1
                zg = self.ground(p)[0]
                ztop = d['zd'][i] - 0.1
                if ztop - zg > 0.5:
                    add_box(sc, g, 'concrete', (p[0], p[1], (ztop + zg - 1.5) / 2), d['t'][i], ztop - zg + 1.5, 1.2, W, color=conc)

    def self_under(self, d, i, Q, z, margin=1.6):
        """True if any point of Q stands on this same road's pavement further along it, lower than z"""
        far = (np.abs(d['s'] - d['s'][i]) > 40) & (d['zd'] < z - 1.5)
        if not far.any(): return False
        P = d['p'][far]; T = d['t'][far]; N = d['n'][far]; HL = d['hl'][far]; HR = d['hr'][far]
        for q in Q:
            rel = q - P; al = (rel * T).sum(1); la = (rel * N).sum(1)
            if ((np.abs(al) <= 1.3) & (la <= HL + margin) & (la >= -HR - margin)).any(): return True
        return False

    def piers(self, d):
        s = d['s']; k = d['kind']; sc = self.sc; conc = (0.74, 0.73, 0.70, 1)
        for a, b in runs_of(k == 1):
            if s[b] - s[a] < 20: continue
            span = 34.0
            for sp in np.arange(s[a] + span / 2, s[b] - 6, span):
                for dsh in (0, 6, -6, 12, -12, 18, -18):
                    i = int(np.clip(np.searchsorted(s, sp + dsh), a, b))
                    hl, hr = d['hl'][i], d['hr'][i]
                    if d['attL'][i] or d['attR'][i]: continue
                    W = hl + hr + 1.1; c = d['p'][i] + d['n'][i] * ((hl - hr) / 2)
                    two = W > 11.5
                    cols = [c + d['n'][i] * (W / 2 - 2.6), c - d['n'][i] * (W / 2 - 2.6)] if two else [c]
                    z = d['zd'][i]
                    test = np.array([q + d['t'][i] * e for q in cols for e in (-1.5, 0, 1.5)])
                    if self.X.on(test, np.full(len(test), z), me=d['road'].id, dz=(-200, -1.5), margin=1.6, k=240, rad=14.0).any(): continue
                    if self.self_under(d, i, test, z): continue   # a loop that passes over its own leg
                    zg = self.ground(np.array(cols)).min()
                    if z - 1.75 - zg < 2.0: break
                    capz = z - 1.75 - 0.6
                    for q in cols: cylinder(sc, d['grp'][i], 'concrete', q, 0.85 if two else 1.05, self.ground(q)[0] - 1.0, capz - 0.5, k=10, color=conc)
                    add_box(sc, d['grp'][i], 'concrete', (c[0], c[1], capz), d['t'][i], 1.2, 1.8, W - 1.6, color=conc)
                    self.report['piers'] += 1
                    break

    # -------------------------------------------------------------------------------------- tunnels
    def tunnel(self, d, a, b, g):
        sc = self.sc; n = len(d['s'])
        # extend 3 samples outward at the portals, so the liner meets the portal face
        if a > 0 and d['kind'][a - 1] != 2: a = max(0, a - 3)
        if b < n - 1 and d['kind'][b + 1] != 2: b = min(n - 1, b + 3)
        hl, hr = d['hl'][a:b + 1], d['hr'][a:b + 1]
        attL, attR, med = d['attL'][a:b + 1], d['attR'][a:b + 1], d['med'][a:b + 1]
        SPR, CROWN = 4.6, 6.0
        # piecewise by attachment state
        state = attL.astype(int) * 2 + attR.astype(int)
        i0 = 0
        for j in range(1, len(state) + 1):
            if j == len(state) or state[j] != state[i0]:
                A, B = a + i0, min(a + j, b)
                L, Rt = bool(attL[i0]), bool(attR[i0]); hL, hR = hl[i0:B - a + 1], hr[i0:B - a + 1]
                mR = med[i0:B - a + 1]
                wl = hL + 1.0; wr = np.where(mR, hR + 0.7, hR + 1.0)
                c = (wl - wr) / 2; half = (wl + wr) / 2
                prof = []
                if not Rt:
                    prof += [(-hR, 0.0), (-hR, 0.25), (-wr, 0.25), (-wr, SPR)]
                    for t in np.linspace(math.pi, math.pi / 2, 7)[1:]:
                        prof.append((c + half * np.cos(t), SPR + (CROWN - SPR) * np.sin(t)))
                else:
                    prof += [(-hR - 3.0, CROWN), (c, CROWN)]
                if not L:
                    for t in np.linspace(math.pi / 2, 0, 7)[1:]:
                        prof.append((c + half * np.cos(t), SPR + (CROWN - SPR) * np.sin(t)))
                    prof += [(wl, 0.25), (hL, 0.25), (hL, 0.0)]
                else:
                    prof += [(hL + 3.0, CROWN)]
                section(sc, g, 'liner', d, A, B, prof, color=(0.8, 0.8, 0.78, 1), uscale=2.0, vscale=2.0)
                # lights along the crown
                for sp in np.arange(math.ceil(d['s'][A] / 8) * 8, d['s'][B], 8.0):
                    i = min(int(np.searchsorted(d['s'], sp)), n - 1)
                    cc = d['p'][i] + d['n'][i] * c[min(i - A, len(c) - 1)]
                    inst(sc, g, 'tunnel_light', cc, d['t'][i], d['zd'][i] + CROWN - 0.18)
                i0 = j

    def find_portals(self, d):
        k = d['kind']; n = len(k)
        for a, b in runs_of(k == 2):
            for i, out in ((a, -1), (b, 1)):
                if (out == -1 and i == 0) or (out == 1 and i == n - 1): continue
                self.portals.append((d['road'].id, i, out))

    def portal_boxes(self):
        sc = self.sc; conc = (0.80, 0.79, 0.76, 1); polys = []
        for rid, i, out in self.portals:
            d = self.S[rid]; n = len(d['s'])
            j_face = int(np.clip(i + out * 3, 0, n - 1)); j_back = int(np.clip(i - out * 7, 0, n - 1))
            lo, hi = sorted((j_face, j_back))
            hl = d['hl'][i]; hr = d['hr'][i]
            mL = 0.0 if d['attL'][i] else 4.0
            mR = 0.0 if d['attR'][i] else (MEDIAN / 2 - 0.1 if d['med'][i] else 4.0)
            zg_back = float(self.ground(d['p'][j_back])[0])
            top = 6.5 if d['forced'][i] else max(9.6, zg_back - d['zd'][i] + 0.3); ztop = d['zd'][lo:hi + 1] + top
            # side walls and top
            for side, lat in (('L', hl + mL), ('R', -(hr + mR))):
                if (side == 'L' and d['attL'][i]) or (side == 'R' and d['attR'][i]): continue
                prof = [(lat, -0.5), (lat, top)] if side == 'L' else [(lat, top), (lat, -0.5)]
                section(sc, 'tunnel', 'concrete', d, lo, hi, prof, color=conc, uscale=2.0, vscale=2.0)
            section(sc, 'tunnel', 'concrete', d, lo, hi, [(-(hr + mR), top), (hl + mL, top)], color=(0.55, 0.6, 0.45, 1), uscale=2.0, vscale=2.0)
            # the face, with the bore opening: pair an outer outline with the bore outline
            SPR, CROWN = 4.6, 6.0
            wl = hl + 1.0; wr = hr + (0.7 if d['med'][i] else 1.0); c = (wl - wr) / 2; half = (wl + wr) / 2
            inner = [(-hr, 0.0), (-hr, 0.25), (-wr, 0.25), (-wr, SPR)] if not d['attR'][i] else [(-hr, 0.0), (-hr, CROWN)]
            inner += [(c + half * np.cos(t), SPR + (CROWN - SPR) * np.sin(t)) for t in np.linspace(math.pi, 0, 13)[1:-1]] if not (d['attL'][i] or d['attR'][i]) else [(c, CROWN)]
            inner += [(wl, SPR), (wl, 0.25), (hl, 0.25), (hl, 0.0)] if not d['attL'][i] else [(hl, CROWN), (hl, 0.0)]
            outer = [(-(hr + mR), -0.5), (-(hr + mR), top), (hl + mL, top), (hl + mL, -0.5)]
            inn = np.array(inner, float); ou = np.array(outer, float)
            def resamp(P, m):
                L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); t = np.linspace(0, L[-1], m)
                return np.stack([np.interp(t, L, P[:, 0]), np.interp(t, L, P[:, 1])], 1)
            m = 40; A_ = resamp(inn, m); B_ = resamp(ou, m)
            pj = d['p'][j_face]; nj = d['n'][j_face]; zj = d['zd'][j_face]
            def to3(Q): return np.concatenate([pj + nj * Q[:, :1], (zj + Q[:, 1])[:, None]], 1)
            Pg = np.stack([to3(A_), to3(B_)], 1)
            P, N, UV, C, I = grid(Pg, None, None, flip=(out == 1))
            UV = np.concatenate([A_, B_]) / 3.0
            sc.m('tunnel', 'concrete').add(P, N, UV, conc, I)
            # the zone where the terrain is split at the face: in front it is the cutting floor, behind it covers the bore
            o = d['t'][j_face] * out
            polys.append(dict(pf=d['p'][j_face].copy(), o=o, n=d['n'][j_face].copy(), lo=-(hr + mR), hi=hl + mL, inset=0.4,
                              zf=float(d['zd'][j_face]) - 0.35, zb=float(d['zd'][j_face]) + top - 0.25, front=14, back=45))
            self.report['portals'] += 1
        return polys

    # -------------------------------------------------------------------------------------- roundabout, islands, village
    def roundabout(self):
        sc = self.sc; g = 'roundabout'; c = net.RC
        ri = net.RR - 3.5 - 0.8
        a = np.linspace(0, 2 * np.pi, 97)[:-1]
        ring = np.stack([c[0] + ri * np.cos(a), c[1] + ri * np.sin(a)], 1)
        P, N, UV, I = prism(ring, -0.2, 0.18, top=False)
        sc.m(g, 'concrete').add(P, N, UV / 3, (0.85, 0.85, 0.82, 1), I)
        ring2 = np.stack([c[0] + (ri - 0.35) * np.cos(a), c[1] + (ri - 0.35) * np.sin(a)], 1)
        # grass top as a fan with a slight mound
        rr = np.linspace(0, ri, 12)
        Pg = np.stack([np.stack([c[0] + q * np.cos(a), c[1] + q * np.sin(a), np.full_like(a, 0.18 + 0.9 * (1 - (q / ri) ** 2))], -1) for q in rr], 0)
        Pg = np.concatenate([Pg, Pg[:, :1]], 1)
        Pp, Nn, UVv, Cc, Ii = grid(Pg, None, None, flip=True)
        sc.m(g, 'verge').add(Pp, Nn, Pp[:, :2] / 4, GREEN, Ii)
        # monument: plinth and a tapering obelisk
        add_box(sc, g, 'concrete', (c[0], c[1], 1.6), (1, 0), 1.6, 6, 6, color=(0.75, 0.73, 0.7, 1))
        sq = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)
        P, N, UV, I = prism(c + sq * 1.4, 2.4, 2.4 + 0.01)
        P2 = []
        lv = [(1.4, 2.4), (0.8, 13.0), (0.0, 15.0)]
        for (w0, z0), (w1, z1) in zip(lv[:-1], lv[1:]):
            for k in range(4):
                q0, q1 = sq[k], sq[(k + 1) % 4]
                quad = np.array([[*(c + q0 * w0), z0], [*(c + q1 * w0), z0], [*(c + q1 * w1), z1], [*(c + q0 * w1), z1]])
                e = quad[1] - quad[0]; f = quad[3] - quad[0]; nrm = np.cross(e, f); nrm /= np.linalg.norm(nrm) + 1e-9
                sc.m(g, 'concrete').add(quad, np.tile(nrm, (4, 1)), np.array([[0, 0], [1, 0], [1, 3], [0, 3]]), (0.92, 0.9, 0.85, 1), [0, 1, 2, 0, 2, 3])
        self.arms('RB', c, net.RR, g)

    def other_rings(self):
        """the far-east roundabouts: a kerbed central island (grassed on the small ones) and the same arms"""
        sc = self.sc
        for rid, c, Rr, g in rings()[1:]:
            if rid not in self.S: continue
            z = float(np.mean(self.S[rid]['zd']))
            ri = Rr - 3.5 - 0.8
            a = np.linspace(0, 2 * np.pi, max(48, int(Rr * 1.6)) + 1)[:-1]
            ring = np.stack([c[0] + ri * np.cos(a), c[1] + ri * np.sin(a)], 1)
            P, N, UV, I = prism(ring, z - 0.2, z + 0.18, top=False)
            sc.m(g, 'concrete').add(P, N, UV / 3, (0.85, 0.85, 0.82, 1), I)
            if Rr < 40:
                rr = np.linspace(0, ri, 8)
                Pg = np.stack([np.stack([c[0] + q * np.cos(a), c[1] + q * np.sin(a), np.full_like(a, z + 0.18 + 0.6 * (1 - (q / ri) ** 2))], -1) for q in rr], 0)
                Pg = np.concatenate([Pg, Pg[:, :1]], 1)
                Pp, Nn, UVv, Cc, Ii = grid(Pg, None, None, flip=True)
                sc.m(g, 'verge').add(Pp, Nn, Pp[:, :2] / 4, GREEN, Ii)
            self.arms(rid, c, Rr, g)

    def arms(self, ring_id, c, Rr, g):
        """splitter islands and give-way lines on every arm of a roundabout"""
        for rid, d in self.S.items():
            r = d['road']
            if not ((r.src and r.src[0] == ring_id) or (r.dst and r.dst[0] == ring_id)): continue
            if rid == ring_id: continue
            dist = np.hypot(*(d['p'] - c).T)
            edge = Rr + 4.8
            i_g = int(np.argmin(np.abs(dist - (edge + 1.6))))
            xs = net.XS[r.xs]; W = xs['lanes'] * xs.get('lane_w', net.LANE)
            fl = d.get('flare', np.zeros(len(d['s'])))
            entering = bool(r.dst and r.dst[0] == ring_id)
            if xs['kind'] == 'twoway':
                lat0, lat1 = (0.0 + 1.5 * fl[i_g], d['hl'][i_g] - xs['near_sh']) if entering else (-(d['hr'][i_g] - xs['off_sh']), -1.5 * fl[i_g])
                if r.src and r.dst and r.src[0] in ring_ids() and r.dst[0] in ring_ids():
                    # a link between two roundabouts: give way at both ends, a splitter at both ends
                    for ent in (True, False):
                        if (r.dst[0] == ring_id) != ent: continue
                        i2 = i_g
                        l0, l1 = (1.5 * fl[i2], d['hl'][i2] - xs['near_sh']) if ent else (-(d['hr'][i2] - xs['off_sh']), -1.5 * fl[i2])
                        self.giveway(d, i2, l0, l1, toward=(1 if ent else -1), g=g)
                    self.splitter(d, dist, edge, g=g, ring_id=ring_id)
                    continue
            else:
                if not entering: continue
                lat0, lat1 = -W / 2, W / 2
            self.giveway(d, i_g, lat0, lat1, toward=(1 if entering else -1), g=g)
            if xs['kind'] == 'twoway':
                self.splitter(d, dist, edge, g=g, ring_id=ring_id)

    # -------------------------------------------------------------------------------------- signals, arrows, signs
    def arrow(self, g, q, f, z, kind):
        """a painted lane arrow at q pointing along f: S straight, L left, R right, and combinations (LS, SR, LR, LSR)"""
        sc = self.sc; f = np.asarray(f, float) / max(np.hypot(*f), 1e-9); l = np.array([-f[1], f[0]])
        def seg(a, b, w=0.16):
            a = np.asarray(a, float); b = np.asarray(b, float); m = (a + b) / 2; v = b - a; L = float(np.hypot(*v))
            if L < 1e-3: return
            add_box(sc, g, 'mark_white', (m[0], m[1], z), v / L, 0.01, L, w)
        def head(tip, v):
            v = v / np.hypot(*v)
            for sg in (1, -1):
                c_, s_ = math.cos(math.radians(150 * sg)), math.sin(math.radians(150 * sg))
                r = np.array([v[0] * c_ - v[1] * s_, v[0] * s_ + v[1] * c_]); seg(tip, tip + r * 0.8, 0.18)
        base = q; mid = q + f * 1.8
        seg(base, mid)
        if 'S' in kind:
            tip = q + f * 3.6; seg(mid, tip); head(tip, f)
        for ch, sg in (('L', 1), ('R', -1)):
            if ch in kind:
                v = f * 0.55 + l * sg * 0.85; tip = mid + v / np.hypot(*v) * 1.7; seg(mid, tip); head(tip, v)

    def signal_head(self, g, pole, face, z, axis, arm=0.0, side=None):
        """a pole with a three-lamp head facing `face` (the way the traffic it controls comes from)"""
        sc = self.sc; face = np.asarray(face, float) / max(np.hypot(*face), 1e-9)
        cylinder(sc, g, 'post', pole, 0.09, z, z + 3.6, k=8)
        hp = pole + face * 0.15
        if arm > 0 and side is not None:
            cylinder(sc, g, 'post', pole, 0.07, z + 5.0, z + 5.12, k=6)
        add_box(sc, g, 'sig_body', (hp[0], hp[1], z + 3.55), face, 1.05, 0.25, 0.38)
        for lamp, dz in (('r', 3.88), ('a', 3.55), ('g', 3.22)):
            lp = hp + face * 0.14
            add_box(sc, g, f'sig_{axis}_{lamp}', (lp[0], lp[1], z + dz), face, 0.24, 0.04, 0.24)

    def stopline(self, g, d, i, lat0, lat1):
        p = d['p'][i]; nn = d['n'][i]; t = d['t'][i]; z = d['zd'][i] + 0.03
        m = p + nn * (lat0 + lat1) / 2
        add_box(self.sc, g, 'mark_white', (m[0], m[1], z), t, 0.01, 0.45, abs(lat1 - lat0))

    def junction_signals(self):
        """traffic lights at the ordinary junctions that replaced roundabouts: a stop line and a signal on every approach, and an
        arrow in every lane saying where it goes (left-hand traffic: the kerb lane turns left, the lane by the centre turns right)"""
        S = self.S
        # side roads: their own approach, at their start
        for rid, d in S.items():
            r = d['road']
            if not (getattr(r, 'signal', False) and r.tee) or net.XS[r.xs]['kind'] != 'twoway': continue
            xs = net.XS[r.xs]; lw = xs.get('lane_w', net.LANE); g = d['grp'][0]
            i = int(np.searchsorted(d['s'], 2.0 + 7.0 + 1.5)); i = min(i, len(d['s']) - 1)
            W = d['W'][i]; nin = max(1, int(d['nl'][i]) // 2)
            self.stopline(g, d, i, -W / 2 + 0.2, -0.15)
            pole = d['p'][i] + d['n'][i] * -(d['hr'][i] + 1.3)
            self.signal_head(g, pole, d['t'][i], d['zd'][i], 'ns')
            # does another side road meet the same host across from this one? then straight on is possible too
            host = r.src[0] if r.src else None; across = False
            if host in S:
                for rid2, d2 in S.items():
                    r2 = d2['road']
                    if rid2 == rid or not getattr(r2, 'signal', False) or not r2.tee or not r2.src or r2.src[0] != host: continue
                    if abs(r2.src[1] - r.src[1]) < 30 and float(np.dot(d2['t'][0], d['t'][0])) < -0.5: across = True
            j = min(int(np.searchsorted(d['s'], d['s'][i] + 9.0)), len(d['s']) - 1)
            f = -d['t'][j]
            kinds = (['LSR'] if across else ['LR']) if nin == 1 else (['LS', 'SR'] if across else ['L', 'R'])
            for k, kd in enumerate(kinds):
                lat = -(W / 2) + lw * (k + 0.5)             # kerb lane first (it is on the left of traffic coming in)
                q = d['p'][j] + d['n'][j] * lat
                self.arrow(g, q, f, d['zd'][j] + 0.03, kd)
        # through roads: an approach from each side of every signalled point
        for rid, d in S.items():
            r = d['road']; pts = getattr(r, 'signals', None)
            if not pts: continue
            xs = net.XS[r.xs]; lw = xs.get('lane_w', net.LANE); two = xs['kind'] == 'twoway'
            for pt in pts:
                pt = np.asarray(pt, float); k0 = int(np.argmin(np.hypot(*(d['p'] - pt).T)))
                if np.hypot(*(d['p'][k0] - pt)) > 12: continue
                sj = d['s'][k0]; g = d['grp'][k0]
                # which sides have side roads
                sides = set()
                for rid2, d2 in S.items():
                    r2 = d2['road']
                    if not (getattr(r2, 'signal', False) and r2.src and r2.src[0] == rid and abs(r2.src[1] - sj) < 30): continue
                    sides.add(1 if float(np.dot(d2['p'][0] - d['p'][k0], d['n'][k0])) > 0 else -1)
                if not sides: continue
                E = 16.0
                for dirn in ((1, -1) if two else (1,)):
                    sstop = sj - dirn * E
                    i = int(np.clip(np.searchsorted(d['s'], sstop), 0, len(d['s']) - 1))
                    if abs(d['s'][i] - sstop) > 3: continue
                    W = d['W'][i]; nl = int(d['nl'][i]); nin = max(1, nl // 2) if two else nl
                    # incoming half: heading +t keeps left (+n); heading -t keeps left of -t (-n)
                    if two: lat0, lat1 = (0.15, W / 2 - 0.2) if dirn > 0 else (-W / 2 + 0.2, -0.15)
                    else: lat0, lat1 = -W / 2 + 0.2, W / 2 - 0.2
                    self.stopline(g, d, i, lat0, lat1)
                    side_lat = (d['hl'][i] + 1.3) if dirn > 0 else -(d['hr'][i] + 1.3)
                    pole = d['p'][i] + d['n'][i] * side_lat
                    self.signal_head(g, pole, -d['t'][i] * dirn, d['zd'][i], 'ew')
                    # arrows 9 m before the stop line, one per incoming lane
                    j = int(np.clip(np.searchsorted(d['s'], sstop - dirn * 9.0), 0, len(d['s']) - 1))
                    f = d['t'][j] * dirn
                    left_side = 1 if dirn > 0 else -1           # +n is on the driver's left when heading +t
                    can_l = left_side in sides; can_r = (-left_side in sides) and two
                    for k in range(nin):
                        kerb = (k == 0); centre = (k == nin - 1)
                        kd = 'S'
                        if kerb and can_l: kd = 'L' + kd
                        if centre and can_r: kd = kd + 'R'
                        if two: lat = (W / 2 - lw * (k + 0.5)) if dirn > 0 else -(W / 2 - lw * (k + 0.5))
                        else: lat = W / 2 - lw * (k + 0.5)
                        q = d['p'][j] + d['n'][j] * lat
                        self.arrow(g, q, f, d['zd'][j] + 0.03, kd)

    def exit_signs(self):
        """a green exit sign beside the carriageway 200 m before each slip road leaves, and one at the point where it leaves,
        with a white arrow showing the way off"""
        S = self.S; sc = self.sc
        for rid, d in S.items():
            r = d['road']
            if r.xs != 'ramp' or getattr(r, 'tee', False) or not r.src or r.src[0] not in S: continue
            h = S[r.src[0]]
            if h['road'].xs not in ('c2', 'c3', 'c4'): continue
            for back, board in ((200.0, 3.4), (10.0, 2.2)):
                i = int(np.clip(np.searchsorted(h['s'], r.src[1] - back), 0, len(h['s']) - 1))
                t = h['t'][i]; nn = h['n'][i]; z = h['zd'][i]
                pole = h['p'][i] + nn * (h['hl'][i] + 2.2); g = h['grp'][i]
                for off in (-board / 2 + 0.3, board / 2 - 0.3):
                    pq = pole + nn * off * 0 + np.array([-t[1], t[0]]) * off
                    cylinder(sc, g, 'post', pq, 0.08, z, z + 4.2, k=8)
                cz = z + 4.2
                add_box(sc, g, 'sign', (pole[0], pole[1], cz), t, 1.6, 0.08, board, color=(0.0, 0.42, 0.22, 1))
                face = pole - t * 0.06
                # white arrow pointing up and to the left (the way off): shaft plus stepped head
                add_box(sc, g, 'mark_white', (face[0], face[1], cz - 0.15), t, 0.9, 0.02, 0.14)
                for kx, kz in ((0.0, 0.42), (0.12, 0.30), (0.24, 0.18), (-0.12, 0.30), (-0.24, 0.18)):
                    q = face + nn * kx
                    add_box(sc, g, 'mark_white', (q[0], q[1], cz + kz), t, 0.13, 0.02, 0.13)
                q = face - nn * (board / 2 - 0.35)
                add_box(sc, g, 'mark_white', (q[0], q[1], cz), t, 1.4, 0.02, 0.06)

    def giveway(self, d, i, lat0, lat1, toward, g='roundabout'):
        sc = self.sc
        for k, back in enumerate((0.0, 0.6)):
            j = int(np.clip(i - toward * (1 + k), 0, len(d['s']) - 1))
            p = d['p'][j]; nn = d['n'][j]; t = d['t'][j]; z = d['zd'][j] + 0.03
            for u in np.arange(lat0 + 0.3, lat1 - 0.3, 0.9):
                q = p + nn * u
                add_box(sc, g, 'mark_white', (q[0], q[1], z), (t[0], t[1]), 0.01, 0.2, 0.6)

    def splitter(self, d, dist, edge, g='roundabout', ring_id='RB'):
        sc = self.sc; fl = d['flare']
        m = (fl > 0.02) & (dist > edge + 0.5) & (dist < edge + 60)
        idx = np.where(m)[0]
        if len(idx) < 3: return
        a, b = idx[0], idx[-1]
        w = 1.6 * fl[a:b + 1]
        prof = [(-w, 0.0), (-w, 0.15), (w, 0.15), (w, 0.0)]
        faces(sc, g, 'concrete', d, a, b, [(-w, 0.0), (-w, 0.16)], color=(0.9, 0.9, 0.88, 1))
        faces(sc, g, 'concrete', d, a, b, [(w, 0.16), (w, 0.0)], color=(0.9, 0.9, 0.88, 1))
        section(sc, g, 'verge', d, a, b, [(-w + 0.15, 0.16), (w - 0.15, 0.16)], color=GREEN)
        # keep-left sign at the island nose that faces approaching traffic
        r = d['road']; j = b if (r.dst and r.dst[0] == ring_id) else a
        q = d['p'][j]; z = d['zd'][j]
        cylinder(sc, g, 'post', q, 0.05, z, z + 2.2, k=6)
        add_box(sc, g, 'sign', (q[0], q[1], z + 2.0), d['t'][j], 0.7, 0.05, 0.7, color=(0.1, 0.3, 0.8, 1))

    def town_lights(self, d, a, b, g, lat, side):
        s = d['s']; off = 0.0 if side == 'L' else 20.0
        for sp in np.arange(math.ceil((s[a] - off) / 40) * 40 + off, s[b], 40.0):
            i = min(int(np.searchsorted(s, sp)), len(s) - 1)
            lt = lat if np.ndim(lat) == 0 else lat[min(i - a, len(lat) - 1)]
            c = d['p'][i] + d['n'][i] * lt; t = d['t'][i] if side == 'L' else -d['t'][i]
            inst(self.sc, g, 'streetlight1', c, t, d['zd'][i] + 0.15)

    def track(self, d, a, b, g):
        """double-track railway: ballast, sleepers, rails, overhead masts and contact wires"""
        sc = self.sc; tc = 2.25
        bal = [(-5.3, 0.0), (-3.9, 0.45), (3.9, 0.45), (5.3, 0.0)]
        faces(sc, g, 'ballast', d, a, b, bal, color=(1, 1, 1, 1), uscale=2.0, vscale=2.0)
        for c in (-tc, tc):
            for r0 in (-0.7175, 0.7175):
                x = c + r0
                faces(sc, g, 'rail', d, a, b, [(x - 0.035, 0.62), (x - 0.035, 0.80), (x + 0.035, 0.80), (x + 0.035, 0.62)], color=(1, 1, 1, 1), uscale=1.0)
            section(sc, g, 'wire', d, a, b, [(c - 0.02, 5.3), (c + 0.02, 5.3)], color=(1, 1, 1, 1))
        s = d['s']
        for sp in np.arange(math.ceil(s[a] / 0.65) * 0.65, s[b], 0.65):
            i = min(int(np.searchsorted(s, sp)), len(s) - 1)
            f = (sp - s[i - 1]) / max(s[i] - s[i - 1], 1e-6) if i > 0 else 0.0
            p = d['p'][i - 1] + (d['p'][i] - d['p'][i - 1]) * f if i > 0 else d['p'][i]
            z = d['zd'][i - 1] + (d['zd'][i] - d['zd'][i - 1]) * f if i > 0 else d['zd'][i]
            for c in (-tc, tc):
                q = p + d['n'][i] * c
                inst(sc, g, 'sleeper', q, d['t'][i], z + 0.45)
        for sp in np.arange(math.ceil(s[a] / 55) * 55, s[b], 55.0):
            i = min(int(np.searchsorted(s, sp)), len(s) - 1)
            q = d['p'][i] + d['n'][i] * 4.9
            if self.X.on(np.array([d['p'][i]]), np.array([d['z'][i]]), me=d['road'].id, dz=(2.0, 40.0), margin=14.0).any(): continue
            inst(sc, g, 'mast', q, d['t'][i], d['zd'][i])

    def crossroads(self):
        import features as FE
        sc = self.sc
        for c in FE.CROSS:
            g = f"crossroad_{c['k']}_lane" + ('s' if c['k'] > 1 else '')
            ctr = c['c']; hw = c['hw']; E = c['E']; z = 0.0; W = net.XS[c['xs']]['lanes'] * net.LANE
            poly = corner_poly(ctr, hw)
            P = np.concatenate([np.concatenate([[ctr], poly]), np.full((len(poly) + 1, 1), z)], 1)
            I = []
            for i in range(len(poly)): I += [0, 1 + i, 1 + (i + 1) % len(poly)]
            sc.m(g, 'asphalt').add(P, np.tile([0, 0, 1.0], (len(P), 1)), P[:, :2] / 4.0, (1, 1, 1, 1), I)
            # corner kerbs and sidewalks
            for k in range(4):
                a = k * math.pi / 2; rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
                cc = ctr + rot @ np.array([E, E]); th = np.linspace(-math.pi / 2, -math.pi, 14) + a
                arc = cc + FE.R_KERB * np.stack([np.cos(th), np.sin(th)], 1)
                inner = cc + (FE.R_KERB - 3.0) * np.stack([np.cos(th), np.sin(th)], 1)
                pts = np.stack([np.concatenate([arc, np.full((14, 1), z)], 1), np.concatenate([arc, np.full((14, 1), z + 0.15)], 1)], 1)
                Pk, Nk, UVk, Ck, Ik = grid(pts, None, None)
                sc.m(g, 'concrete').add(Pk, Nk, UVk, (0.85, 0.85, 0.83, 1), Ik)
                pts = np.stack([np.concatenate([arc, np.full((14, 1), z + 0.15)], 1), np.concatenate([inner, np.full((14, 1), z + 0.17)], 1)], 1)
                Pk, Nk, UVk, Ck, Ik = grid(pts, None, None)
                Nk = np.tile([0, 0, 1.0], (len(Pk), 1))
                sc.m(g, 'sidewalk').add(Pk, Nk, Pk[:, :2], (1, 1, 1, 1), Ik)
            for k in range(4):
                a = k * math.pi / 2; u = np.array([math.cos(a), math.sin(a)]); left = np.array([u[1], -u[0]])
                axis = 'ew' if k % 2 == 0 else 'ns'
                # zebra crossing
                for q in np.arange(-W / 2 + 0.5, W / 2 - 0.2, 1.0):
                    p = ctr + u * (E + 2.5) + left * q
                    add_box(sc, g, 'mark_white', (p[0], p[1], z + 0.025), u, 0.01, 3.0, 0.5)
                # stop line across the lanes coming in (they keep left, so the half on their left)
                p = ctr + u * (E + 5.0) + left * (W / 4)
                add_box(sc, g, 'mark_white', (p[0], p[1], z + 0.025), u, 0.01, 0.4, W / 2)
                # traffic light on the left kerb, facing the traffic coming in
                pole = ctr + u * (E + 4.2) + left * (hw + 1.3)
                cylinder(sc, g, 'post', pole, 0.09, z, z + 3.6, k=8)
                hp = pole + u * 0.15
                add_box(sc, g, 'sig_body', (hp[0], hp[1], z + 3.55), u, 1.05, 0.25, 0.38)
                for lamp, dz in (('r', 3.88), ('a', 3.55), ('g', 3.22)):
                    lp = hp + u * 0.14
                    add_box(sc, g, f'sig_{axis}_{lamp}', (lp[0], lp[1], z + dz), u, 0.24, 0.04, 0.24)
        # turning circles at dead ends
        for rid, at_end in FE.BULBS:
            if rid not in self.S: continue
            d = self.S[rid]; ctr, Rb, z = bulb_of(d, at_end); g = d['grp'][-1 if at_end else 0]
            a = np.linspace(0, 2 * np.pi, 49)[:-1]; ring = np.stack([np.cos(a), np.sin(a)], 1)
            P = np.concatenate([np.concatenate([[ctr], ctr + ring * Rb]), np.full((49, 1), z - 0.005)], 1)
            I = []
            for i in range(48): I += [0, 1 + i, 1 + (i + 1) % 48]
            sc.m(g, 'asphalt').add(P, np.tile([0, 0, 1.0], (len(P), 1)), P[:, :2] / 4.0, (1, 1, 1, 1), I)
            o = ctr + ring * Rb; o2 = ctr + ring * (Rb + 3)
            o = np.concatenate([o, o[:1]]); o2 = np.concatenate([o2, o2[:1]])
            pts = np.stack([np.concatenate([o, np.full((49, 1), z)], 1), np.concatenate([o, np.full((49, 1), z + 0.15)], 1)], 1)
            Pk, Nk, UVk, Ck, Ik = grid(pts, None, None)
            sc.m(g, 'concrete').add(Pk, Nk, UVk, (0.85, 0.85, 0.83, 1), Ik)
            pts = np.stack([np.concatenate([o, np.full((49, 1), z + 0.15)], 1), np.concatenate([o2, np.full((49, 1), z + 0.17)], 1)], 1)
            Pk, Nk, UVk, Ck, Ik = grid(pts, None, None)
            sc.m(g, 'sidewalk').add(Pk, np.tile([0, 0, 1.0], (len(Pk), 1)), Pk[:, :2], (1, 1, 1, 1), Ik)

    def ddi_signals(self):
        """lights at the two crossovers of the diverging diamond: eastbound and westbound go in turn"""
        import east as EA
        sc = self.sc; g = 'diverging_diamond'; x0, y0 = EA.DDI
        zf = lambda x: float(np.interp(x, self.S['R9E']['p'][:, 0], self.S['R9E']['zd']))
        for xc in (x0 - 130, x0 + 130):
            for axis, u, side in (('ew', np.array([-1.0, 0]), 1), ('ns', np.array([1.0, 0]), -1)):
                # a pole on each outer edge, 30 m before the crossover, facing the traffic coming in
                for yy in (y0 + 13.0, y0 - 13.0):
                    pole = np.array([xc + u[0] * 30, yy]); z = zf(pole[0])
                    cylinder(sc, g, 'post', pole, 0.09, z, z + 5.2, k=8)
                    add_box(sc, g, 'post', ((pole[0]), (pole[1] + (-1 if yy > y0 else 1) * 1.6), z + 5.1), (0, 1), 0.1, 3.2, 0.1)
                    hp = np.array([pole[0], pole[1] + (-1 if yy > y0 else 1) * 3.0])
                    add_box(sc, g, 'sig_body', (hp[0], hp[1], z + 4.6), u, 1.05, 0.25, 0.38)
                    for lamp, dz in (('r', 4.93), ('a', 4.6), ('g', 4.27)):
                        lp = hp + u * 0.14
                        add_box(sc, g, f'sig_{axis}_{lamp}', (lp[0], lp[1], z + dz), u, 0.24, 0.04, 0.24)

    def spui_signals(self):
        """one set of lights for the whole single-point junction: R12 and the two off-ramps go in turn"""
        import fareast as FA
        if 'R12' not in self.S: return
        sc = self.sc; g = 'spui'; x0, y0 = FA.SP; d12 = self.S['R12']
        zf = lambda x: float(np.interp(x, d12['p'][:, 0], d12['zd']))
        heads = []
        # R12 eastbound stops west of the box, westbound east of it (each on its own left kerb)
        for xs_, side, u_ in ((x0 - 78, 1, np.array([-1.0, 0])), (x0 + 78, -1, np.array([1.0, 0]))):
            heads.append(('ew', np.array([xs_, y0 + side * 9.4]), u_))
            q = np.array([xs_ - u_[0] * 1.0, y0])
            for lat in np.arange(0.4, 7.2, 0.9):
                p = q + np.array([0, side * lat])
                add_box(sc, g, 'mark_white', (p[0], p[1], zf(p[0]) + 0.03), (1, 0), 0.01, 0.5, 0.75)
        # the two off-ramps stop where they reach the junction
        for rid, u_ in (('SPa2', np.array([0, 1.0])), ('SPc2', np.array([0, -1.0]))):
            d = self.S[rid]; i = int(np.argmax(np.abs(d['p'][:, 1] - y0) < 12.5))
            p = d['p'][i]; z = d['zd'][i]
            heads.append(('ns', p + d['n'][i] * (d['hl'][i] + 1.2), u_))
            for lat in np.arange(-1.8, 1.9, 0.9):
                q = p + d['n'][i] * lat
                add_box(sc, g, 'mark_white', (q[0], q[1], z + 0.03), (d['t'][i][0], d['t'][i][1]), 0.01, 0.5, 0.75)
        for axis, pole, u_ in heads:
            z = zf(pole[0]) if axis == 'ew' else float(self.ground(pole)[0]) + 0.15
            cylinder(sc, g, 'post', pole, 0.09, z, z + 3.6, k=8)
            hp = pole + u_ * 0.15
            add_box(sc, g, 'sig_body', (hp[0], hp[1], z + 3.55), u_, 1.05, 0.25, 0.38)
            for lamp, dz in (('r', 3.88), ('a', 3.55), ('g', 3.22)):
                lp = hp + u_ * 0.14
                add_box(sc, g, f'sig_{axis}_{lamp}', (lp[0], lp[1], z + dz), u_, 0.24, 0.04, 0.24)

    def tees(self):
        """give-way lines where each side road meets the road it joins"""
        for rid, d in self.S.items():
            r = d['road']
            if getattr(r, 'tee_end', False):
                # an off-ramp meeting a local road: give way across the whole ramp
                xs = net.XS[r.xs]; W = xs['lanes'] * xs.get('lane_w', net.LANE)
                i = int(np.searchsorted(d['s'], d['s'][-1] - (2.0 + 7.0 + 1.5)))
                self.giveway(d, i, -W / 2, W / 2, toward=1, g=d['grp'][i])
                continue
            if not r.tee or r.xs == 'dirt' or net.XS[r.xs]['kind'] != 'twoway': continue
            if getattr(r, 'signal', False): continue          # traffic lights: stop line and signals drawn in junction_signals()
            xs = net.XS[r.xs]
            i = int(np.searchsorted(d['s'], 2.0 + 7.0 + 1.5))
            hr = d['hr'][i] - xs['off_sh']
            self.giveway(d, i, -hr, -0.1, toward=-1, g=d['grp'][i])
            line(self.sc, d['grp'][i], 'mark_white', d, i, min(i + 15, len(d['s']) - 1), 0.0, 0.12)

    def estate(self):
        """houses along the cabro streets"""
        rng = np.random.default_rng(21)
        for rid in ('AS1', 'CB2'):
            if rid not in self.S: continue
            d = self.S[rid]
            for i in range(0, len(d['s']), 11):
                if d['cab'][i] < 0.9 or d['s'][i] < 60: continue
                for sgn in (1, -1):
                    if rng.random() < 0.25: continue
                    c = d['p'][i] + d['n'][i] * sgn * (d['hl'][i] + rng.uniform(9, 13))
                    if np.min(np.hypot(*(self.X.P - c).T)) < 8: continue
                    self.house(d['grp'][i], c, d['t'][i], rng.uniform(8, 11), rng.uniform(6, 8), rng.uniform(2.8, 3.4),
                               wall=('wall', 'wall2')[rng.integers(2)], roof=('roof', 'roof2')[rng.integers(2)])

    def house(self, g, c, t, L, Wd, H, wall='wall', roof='roof'):
        sc = self.sc; nn = np.array([-t[1], t[0]])
        corners = np.array([c - t * L / 2 - nn * Wd / 2, c + t * L / 2 - nn * Wd / 2, c + t * L / 2 + nn * Wd / 2, c - t * L / 2 + nn * Wd / 2])
        zg = self.ground(corners).min() - 0.2
        P, N, UV, I = prism(corners, zg, zg + H + 0.2, top=False)
        sc.m(g, wall).add(P, N, UV, (1, 1, 1, 1), I)
        rz = zg + H + 0.2; ridge = rz + 2.0
        e0 = c - t * (L / 2 + 0.3); e1 = c + t * (L / 2 + 0.3)
        for sgn in (1, -1):
            lo0 = e0 + nn * sgn * (Wd / 2 + 0.5); lo1 = e1 + nn * sgn * (Wd / 2 + 0.5)
            quad = np.array([[*lo0, rz - 0.25], [*lo1, rz - 0.25], [*e1, ridge], [*e0, ridge]])
            if sgn < 0: quad = quad[[1, 0, 3, 2]]
            nrm = np.cross(quad[1] - quad[0], quad[3] - quad[0]); nrm /= np.linalg.norm(nrm)
            sc.m(g, roof).add(quad, np.tile(nrm, (4, 1)), np.zeros((4, 2)), (1, 1, 1, 1), [0, 1, 2, 0, 2, 3])
        for e, sgn in ((c - t * L / 2, -1), (c + t * L / 2, 1)):
            tri = np.array([[*(e - nn * Wd / 2), rz], [*(e + nn * Wd / 2), rz], [*e, ridge]])
            if sgn < 0: tri = tri[[1, 0, 2]]
            nrm = np.cross(tri[1] - tri[0], tri[2] - tri[0]); nrm /= np.linalg.norm(nrm)
            sc.m(g, wall).add(tri, np.tile(nrm, (3, 1)), np.zeros((3, 2)), (1, 1, 1, 1), [0, 1, 2])

    def village(self):
        sc = self.sc; g = 'dirt_to_asphalt'; rng = np.random.default_rng(7)
        d = self.S['A']; start = d['p'][0]
        placed = 0; tries = 0
        while placed < 14 and tries < 400:
            tries += 1
            ang = rng.uniform(0, 2 * np.pi); rad = rng.uniform(25, 170)
            c = start + np.array([np.cos(ang), np.sin(ang)]) * rad
            dd = np.min(np.hypot(*(self.X.P - c).T))
            if dd < 14: continue
            hdg = rng.uniform(0, np.pi); t = np.array([np.cos(hdg), np.sin(hdg)]); nn = np.array([-t[1], t[0]])
            L, Wd, H = rng.uniform(6, 10), rng.uniform(4.5, 6.5), 2.8
            corners = np.array([c - t * L / 2 - nn * Wd / 2, c + t * L / 2 - nn * Wd / 2, c + t * L / 2 + nn * Wd / 2, c - t * L / 2 + nn * Wd / 2])
            zg = self.ground(corners).min() - 0.2
            P, N, UV, I = prism(corners, zg, zg + H + 0.2, top=False)
            sc.m(g, 'wall').add(P, N, UV, (1, 1, 1, 1), I)
            rz = zg + H + 0.2; ridge = rz + 2.0
            e0 = c - t * (L / 2 + 0.3); e1 = c + t * (L / 2 + 0.3)
            for sgn in (1, -1):
                lo0 = e0 + nn * sgn * (Wd / 2 + 0.5); lo1 = e1 + nn * sgn * (Wd / 2 + 0.5)
                quad = np.array([[*lo0, rz - 0.25], [*lo1, rz - 0.25], [*e1, ridge], [*e0, ridge]])
                if sgn < 0: quad = quad[[1, 0, 3, 2]]
                nrm = np.cross(quad[1] - quad[0], quad[3] - quad[0]); nrm /= np.linalg.norm(nrm)
                sc.m(g, 'roof').add(quad, np.tile(nrm, (4, 1)), np.zeros((4, 2)), (1, 1, 1, 1), [0, 1, 2, 0, 2, 3])
            for e, sgn in ((c - t * L / 2, -1), (c + t * L / 2, 1)):
                tri = np.array([[*(e - nn * Wd / 2), rz], [*(e + nn * Wd / 2), rz], [*e, ridge]])
                if sgn < 0: tri = tri[[1, 0, 2]]
                nrm = np.cross(tri[1] - tri[0], tri[2] - tri[0]); nrm /= np.linalg.norm(nrm)
                sc.m(g, 'wall').add(tri, np.tile(nrm, (3, 1)), np.zeros((3, 2)), (1, 1, 1, 1), [0, 1, 2])
            placed += 1

    # -------------------------------------------------------------------------------------- terrain
    def trees(self):
        rng = np.random.default_rng(11)
        from noise import Noise
        nz = Noise(5)
        n = 26000
        P = np.stack([rng.uniform(T.X0 + 20, T.X1 - 20, n), rng.uniform(T.Y0 + 20, T.Y1 - 20, n)], 1)
        dens = nz.fbm(P[:, 0] / 600, P[:, 1] / 600, 4)
        P = P[dens + rng.normal(0, 0.15, n) > 0.12]
        dd, _ = self.X.tree.query(P, k=1)
        P = P[dd > 30]
        g = self.ground(P); natv = self.nat(P)
        gy, gx = np.gradient(self.gr, T.CELL)
        sl = np.hypot(T.bilinear(gx, P), T.bilinear(gy, P))
        ok = (sl < 0.45) & (np.abs(g - natv) < 1.0) & (np.hypot(*(P - self.S['A']['p'][0]).T) > 190)
        P, g = P[ok], g[ok]
        kind = (T.bilinear(self.gr, P) > 25) | (rng.random(len(P)) < 0.3)
        for k, (pp, gg) in enumerate(zip(P, g)):
            self.sc.inst('trees', 'tree_pine' if kind[k] else 'tree_broad', (pp[0], pp[1], gg - 0.3), rng.uniform(0, 6.28), rng.uniform(0.75, 1.35))
        return len(P)

    def terrain(self, holes):
        gr = self.gr; X, Y = T.grid(); NYg, NXg = gr.shape
        # level of detail: 8 m near roads, 16 m around them and on the ridge, 32 m elsewhere
        near = np.zeros(gr.shape, bool)
        ij = T.to_ij(self.X.P); ok = T.inside(ij); near[ij[ok, 1], ij[ok, 0]] = True
        from scipy.ndimage import distance_transform_edt
        D = distance_transform_edt(~near) * T.CELL
        dm = np.hypot(X - T.MC[0], Y - T.MC[1])
        jj, ii = np.mgrid[0:NYg, 0:NXg]
        keep = (D < 70) | (((ii % 2) == 0) & ((jj % 2) == 0) & ((D < 300) | (dm < T.MR + 60))) | (((ii % 4) == 0) & ((jj % 4) == 0))
        km = getattr(self, 'keep_mask', None)
        if km is not None and km.shape == keep.shape: keep |= km             # full detail along lake shores and rivers
        keep[0, 0] = keep[0, -1] = keep[-1, 0] = keep[-1, -1] = True
        pts = np.stack([X[keep], Y[keep]], 1); hz = gr[keep]
        tri = Delaunay(pts).simplices
        gy, gx = np.gradient(gr, T.CELL)
        Nn = np.stack([-gx[keep], -gy[keep], np.ones(len(hz))], 1); Nn /= np.linalg.norm(Nn, axis=1, keepdims=True)
        slope = np.degrees(np.arccos(np.clip(Nn[:, 2], -1, 1)))
        # colours: meadow grass, drier on the hills, rock on steep faces, earth in fresh cuts
        from noise import Noise
        nz = Noise(77)
        v = nz.fbm(pts[:, 0] / 350, pts[:, 1] / 350, 4)
        base = np.array([0.36, 0.47, 0.20]) + np.outer(v, [0.06, 0.05, 0.02])
        dry = np.clip((hz - 15) / 50, 0, 1)[:, None]
        base = base * (1 - dry) + np.array([0.48, 0.47, 0.28]) * dry
        rock = np.clip((slope - 28) / 12, 0, 1)[:, None]
        base = base * (1 - rock) + np.array([0.47, 0.43, 0.38]) * rock
        cut = np.clip((self.nat(pts) - hz - 1.0) / 3.0, 0, 1)[:, None] * np.clip((slope - 8) / 10, 0, 1)[:, None]
        base = base * (1 - cut * 0.7) + np.array([0.55, 0.42, 0.30]) * cut * 0.7
        C = np.concatenate([base, np.ones((len(base), 1))], 1)
        P = np.concatenate([pts, (hz - 0.02)[:, None]], 1)
        tri, extra = clip_portals(P, tri, C, holes)
        a, b, c = P[tri[:, 0]], P[tri[:, 1]], P[tri[:, 2]]
        up = np.cross(b - a, c - a)[:, 2] > 0
        tri = np.where(up[:, None], tri, tri[:, [0, 2, 1]])
        if extra is not None:
            self.sc.m('terrain', 'terrain').add(extra[0], extra[1], extra[0][:, :2] / 7.0, extra[2], extra[3])
        self.sc.m('terrain', 'terrain').add(P, Nn, pts / 7.0, C, tri.ravel())
        return len(P), len(tri)

    # -------------------------------------------------------------------------------------- all
    def build(self, with_terrain=True):
        for rid in self.S: self.road(rid)
        self.roundabout(); self.other_rings(); self.village(); self.tees(); self.junction_signals(); self.exit_signs(); self.spui_signals(); self.estate(); self.crossroads(); self.ddi_signals()
        holes = self.portal_boxes() + self.extra_zones
        self.portal_zones = holes
        info = {}
        if with_terrain: info['terrain'] = self.terrain(holes); info['trees'] = self.trees()
        return info

# ------------------------------------------------------------------------------------------------ terrain at portals
def clip_portals(P, tri, C, zones):
    """split terrain triangles at each portal face: in front the ground is held down to the cutting floor,
    behind it is held up over the bore; the vertical step between them is hidden by the portal face"""
    if not zones: return tri, None
    touched = np.zeros(len(tri), bool)
    info = []
    for zn in zones:
        rel = P[:, :2] - zn['pf']; sd = rel @ zn['o']; la = rel @ zn['n']
        inz = (la >= zn['lo'] - 3) & (la <= zn['hi'] + 3) & (sd > -zn['back']) & (sd < zn['front'])
        t = inz[tri].any(1); touched |= t
        info.append((sd, inz))
    keep = tri[~touched]; work = tri[touched]
    oP = []; oN = []; oC = []; oI = []
    def emit(poly, col):
        if len(poly) < 3: return
        q = np.array(poly); k = sum(len(x) for x in oP)
        nrm = np.cross(q[1] - q[0], q[2] - q[0]); nrm = nrm / (np.linalg.norm(nrm) + 1e-12)
        if nrm[2] < 0: q = q[::-1]; nrm = -nrm
        oP.append(q); oN.append(np.tile(nrm, (len(q), 1))); oC.append(np.tile(col, (len(q), 1)))
        oI.extend([k, k + i, k + i + 1] for i in range(1, len(q) - 1))
    for tr in work:
        pieces = [[(P[j].copy(), j) for j in tr]]          # polygons of (point, source vertex)
        col = C[tr].mean(0)
        for zn, (sd, inz) in zip(zones, info):
            if not inz[tr].any(): continue
            out = []
            for poly in pieces:
                pts = [q for q, _ in poly]; s = [float((q[:2] - zn['pf']) @ zn['o']) for q in pts]
                front = []; back = []
                for i in range(len(pts)):
                    a, b_ = pts[i], pts[(i + 1) % len(pts)]; sa, sb = s[i], s[(i + 1) % len(pts)]
                    (front if sa >= 0 else back).append(a.copy())
                    if (sa >= 0) != (sb >= 0):
                        f = sa / (sa - sb); m = a + (b_ - a) * f
                        front.append(m.copy()); back.append(m.copy())
                zf = zn['zf']; zb = zn['zb']; ins = zn['inset']
                def hold(poly2, lo):
                    res = []
                    for q in poly2:
                        la = float((q[:2] - zn['pf']) @ zn['n'])
                        if zn['lo'] + ins <= la <= zn['hi'] - ins:
                            q = q.copy(); q[2] = min(q[2], zf) if lo else max(q[2], zb)
                        res.append((q, -1))
                    return res
                if len(front) >= 3: out.append(hold(front, True))
                if len(back) >= 3: out.append(hold(back, False))
            pieces = out
        for poly in pieces: emit([q for q, _ in poly], col)
    if not oP: return keep, None
    return keep, (np.concatenate(oP), np.concatenate(oN), np.concatenate(oC), np.array(oI).ravel())

# ------------------------------------------------------------------------------------------------ instanced props
def make_protos():
    def bx(mm, mat, c, l, w, h, color=(1, 1, 1, 1)):
        P, N, UV, I = box(c, [1, 0, 0], [0, 1, 0], [0, 0, 1], l / 2, w / 2, h / 2)
        mm.setdefault(mat, glb.Mesh()).add(P, N, UV, np.array(color), I)
    def cyl(mm, mat, r, z0, z1, k=8):
        a = np.linspace(0, 2 * np.pi, k, endpoint=False)
        P, N, UV, I = prism(np.stack([r * np.cos(a), r * np.sin(a)], 1), z0, z1)
        mm.setdefault(mat, glb.Mesh()).add(P, N, UV, np.ones(4), I)
    pr = {}
    m = pr['post'] = {}; bx(m, 'post', (0, 0, 0.45), 0.15, 0.15, 0.9)
    m = pr['delineator'] = {}; bx(m, 'delineator', (0, 0, 0.55), 0.12, 0.1, 1.1); bx(m, 'reflector', (-0.065, 0, 0.95), 0.02, 0.08, 0.18)
    m = pr['streetlight'] = {}; cyl(m, 'post', 0.13, 0.0, 10.5)
    for sgn in (1, -1):
        bx(m, 'post', (0, sgn * 2.2, 10.4), 0.12, 4.4, 0.12); bx(m, 'lamp', (0, sgn * 4.3, 10.3), 0.35, 0.9, 0.18)
    m = pr['tunnel_light'] = {}; bx(m, 'lamp', (0, 0, 0.06), 1.4, 0.3, 0.12)
    m = pr['streetlight1'] = {}; cyl(m, 'post', 0.11, 0.0, 9.0); bx(m, 'post', (0, -1.6, 8.9), 0.1, 3.2, 0.1); bx(m, 'lamp', (0, -3.1, 8.8), 0.3, 0.8, 0.15)
    m = pr['sleeper'] = {}; bx(m, 'sleeper', (0, 0, 0.09), 0.25, 2.6, 0.18)
    m = pr['mast'] = {}; cyl(m, 'post', 0.16, 0.0, 6.9); bx(m, 'post', (0, -4.6, 6.6), 0.12, 9.4, 0.12)
    for yy in (-2.65, -7.15): bx(m, 'post', (0, yy, 6.0), 0.06, 0.06, 1.1)
    # two low-poly trees, about 9 and 13 m tall (instances are scaled in height)
    def cone(mm, mat, r, z0, z1, k, col):
        a = np.linspace(0, 2 * np.pi, k, endpoint=False); P = []; N = []; I = []
        for i in range(k):
            a0, a1 = a[i], a[(i + 1) % k]; am = (a0 + a1) / 2
            q = [[r * np.cos(a0), r * np.sin(a0), z0], [r * np.cos(a1), r * np.sin(a1), z0], [0, 0, z1]]
            nrm = np.array([np.cos(am) * (z1 - z0), np.sin(am) * (z1 - z0), r]); nrm /= np.linalg.norm(nrm)
            P += q; N += [nrm] * 3; I += [len(P) - 3, len(P) - 2, len(P) - 1]
        mm.setdefault(mat, glb.Mesh()).add(np.array(P), np.array(N), np.zeros((len(P), 2)), np.array(col), np.array(I))
    m = pr['tree_pine'] = {}
    cyl(m, 'bark', 0.22, 0, 2.5, k=6)
    for z0, r, h in ((1.6, 2.6, 4.0), (3.6, 2.1, 3.6), (5.6, 1.5, 3.4)): cone(m, 'leaf', r, z0, z0 + h, 9, (0.20, 0.33, 0.18, 1))
    m = pr['tree_broad'] = {}
    cyl(m, 'bark', 0.28, 0, 3.4, k=6)
    ico_t = 0.5 * (1 + 5 ** 0.5)
    V = np.array([[-1, ico_t, 0], [1, ico_t, 0], [-1, -ico_t, 0], [1, -ico_t, 0], [0, -1, ico_t], [0, 1, ico_t], [0, -1, -ico_t], [0, 1, -ico_t],
                  [ico_t, 0, -1], [ico_t, 0, 1], [-ico_t, 0, -1], [-ico_t, 0, 1]], float)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    F = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
         [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]]
    for cx, cy, cz, rr in ((0, 0, 6.2, 3.3), (1.4, 0.6, 5.0, 2.3), (-1.2, -0.8, 5.2, 2.4)):
        P = []; N = []; I = []
        for f in F:
            q = V[f] * [rr, rr, rr * 0.85] + [cx, cy, cz]; nrm = np.cross(q[1] - q[0], q[2] - q[0]); nrm /= np.linalg.norm(nrm)
            if nrm @ (q.mean(0) - [cx, cy, cz]) < 0: q = q[::-1]; nrm = -nrm
            P += list(q); N += [nrm] * 3; I += [len(P) - 3, len(P) - 2, len(P) - 1]
        m.setdefault('leaf', glb.Mesh()).add(np.array(P), np.array(N), np.zeros((len(P), 2)), np.array((0.27, 0.40, 0.17, 1)), np.array(I))
    return pr

# ------------------------------------------------------------------------------------------------ main
NAMES = dict(A='Village road (dirt, then asphalt)', B='Two-lane road north', C='Two-lane road south', RB='Roundabout',
             M1F='M1 dual carriageway (outbound)', M1R='M1 dual carriageway (inbound)', M2F='M2 northbound', M2R='M2 southbound',
             M3F='M3 eastbound (service-lane road)', M3R='M3 westbound (service-lane road)', S3F='M3 service lane', S3R='M3 service lane',
             SKY='Airport viaduct (level 5)', SHF='Superhighway northbound (3 lanes)', SHR='Superhighway southbound (3 lanes)',
             W2F='Branch W2 outbound (underground Y)', W2R='Branch W2 inbound (underground Y)', UT1='U-turn slot', UT2='U-turn slot',
             OU='U-turn over the road', UU='U-turn under the road', AS1='Side road (asphalt, then cabro)', CB2='Cabro side street', D1='Dirt track', RL='Railway', X1E='Town road (1 lane each way)', X1N='Town road (1 lane each way)', X1S='Town road (1 lane each way)',
             L12='Town road (1 to 2 lanes each way)', L23='Town road over the railway (2 to 3 lanes each way)', L34='Town road (3 to 4 lanes each way)',
             X2N='Town road (2 lanes each way)', X2S='Town road (2 lanes each way)', X3N='Town road (3 lanes each way)', X3S='Town road (3 lanes each way)',
             X4N='Town road (4 lanes each way)', X4S='Town road (4 lanes each way)', X4W='Town road (4 lanes each way)',
             M5F='M5 southbound', M5R='M5 northbound', R9E='R9 eastbound (diverging diamond)', R9W='R9 westbound (diverging diamond)',
             TRl='Trumpet loop', TRf='Trumpet flyover', TRd1='Trumpet ramp', TRd2='Trumpet ramp',
             M7F='M7 southbound', M7R='M7 northbound', R10W='R10 (roundabout under M7)', R10E='R10 (roundabout under M7)',
             RFR='Roundabout under M7', R11='R11 (diamond)', TLR='Three-level roundabout', R12='R12 town road (single-point interchange)',
             R13w='R13 (dumbbell)', R13c='R13 between the dumbbell roundabouts', R13e='R13 (dumbbell)', DBW='Dumbbell roundabout (west)',
             DBE='Dumbbell roundabout (east)', R14='R14 (partial cloverleaf)', DTa='Directional T flyover (level 1)',
             DTb='Directional T flyover (level 2)', DTc='Directional T slip road', DTd='Directional T slip road')
def road_name(rid):
    if rid in NAMES: return NAMES[rid]
    if rid.startswith('CLl'): return 'Cloverleaf loop ramp'
    if rid.startswith('CLo'): return 'Cloverleaf outer ramp'
    if rid.startswith('HJs'): return 'Stack slip road'
    if rid.startswith('HJf'): return 'Stack flyover'
    if rid.startswith('TBf'): return 'Turbine ramp (spiral)'
    if rid.startswith('TBs'): return 'Turbine slip road'
    if rid.startswith('DX'): return 'Diverging diamond ramp'
    for pre, nm in (('RF', 'Roundabout flyover ramp'), ('DM', 'Diamond ramp'), ('TL', 'Three-level roundabout ramp'),
                    ('SP', 'Single-point interchange ramp'), ('DB', 'Dumbbell ramp'), ('PCl', 'Parclo loop'), ('PC', 'Parclo ramp')):
        if rid.startswith(pre): return nm
    return rid

def three_pose(d, i, lat=1.75, flip=False):
    p = d['p'][i] + d['n'][i] * (-lat if flip else lat); t = -d['t'][i] if flip else d['t'][i]
    return dict(x=round(float(p[0]), 2), y=round(float(d['z'][i]), 3), z=round(float(-p[1]), 2), yaw=round(float(math.atan2(t[0], -t[1])), 4))

def meta(B):
    """what the viewer needs: places to start from, a coarse track of every lane for 'where am I', the road list"""
    S = B.S
    def at(rid, s): d = S[rid]; return d, int(np.clip(np.searchsorted(d['s'], s), 0, len(d['s']) - 1))
    def s_of(rid, pt): return float(S[rid]['road'].path.project(np.asarray(pt, float))[0])
    def portal_s(rid):
        k = S[rid]['kind']; i = int(np.argmax(k == 2)); return float(S[rid]['s'][i])
    places = {}
    places['village'] = three_pose(*at('A', 25))
    places['roundabout'] = three_pose(*at('B', 170), flip=True)
    places['dual'] = three_pose(*at('M1F', 150))
    places['tunnel'] = three_pose(*at('M1F', portal_s('M1F') - 140))
    places['cloverleaf'] = three_pose(*at('M1F', s_of('M1F', net.CL) - 650))
    places['service'] = three_pose(*at('S3F', 30))
    places['stack'] = three_pose(*at('M3F', s_of('M3F', net.HJ) - 700))
    places['sky'] = three_pose(*at('SKY', 40))
    places['tunnel_in'] = three_pose(*at('M1F', portal_s('M1F') + 60))
    places['ysplit'] = three_pose(*at('M1F', s_of('M1F', S['M3F']['p'][0]) + 40))
    places['underpass'] = three_pose(*at('M3R', float(S['M3R']['s'][np.argmin(S['M3R']['z'])]) - 60))
    places['m3_in'] = three_pose(*at('M3F', 300))
    places['stack_top'] = three_pose(*at('HJf3', float(S['HJf3']['s'][np.argmax(S['HJf3']['z'])]) - 80))
    places['sky_top'] = three_pose(*at('SKY', float(S['SKY']['s'][np.argmax(S['SKY']['z'])]) - 120))
    places['clover_loop'] = three_pose(*at('CLl0', 60))
    import features as FE
    places['cabro'] = three_pose(*at('AS1', 230))
    places['tee_asphalt'] = three_pose(*at('B', 430))
    places['tee_cabro'] = three_pose(*at('AS1', 500))
    places['tee_dirt'] = three_pose(*at('A', 290), lat=1.3)
    places['cross1'] = three_pose(*at('X1E', 150), flip=True)
    places['cross2'] = three_pose(*at('L12', S['L12']['s'][-1] - 140), lat=1.75)
    places['cross3'] = three_pose(*at('L23', S['L23']['s'][-1] - 110), lat=5.25)
    places['cross4'] = three_pose(*at('L34', S['L34']['s'][-1] - 140), lat=8.75)
    places['rail_bridge'] = three_pose(*at('L23', 40), lat=5.25)
    sv = s_of('AS1', (FE.RAIL_X, 520.0))
    places['rail_viaduct'] = three_pose(*at('AS1', sv - 150))
    places['split_level'] = three_pose(*at('M1F', s_of('M1F', (FE.SOUTH_X, FE.SPLIT_Y[1] + 420))), lat=1.75)
    places['split_low'] = three_pose(*at('M1R', s_of('M1R', (FE.SOUTH_X, FE.SPLIT_Y[0] - 250))), lat=1.75)
    places['deep_cut'] = three_pose(*at('M1F', s_of('M1F', (FE.SOUTH_X, FE.SUNK_Y[1] + 120))), lat=1.75)
    import east as EA
    places['turbine'] = three_pose(*at('M3F', s_of('M3F', (3030.0, 1500.0))), lat=1.75)
    places['turbine_n'] = three_pose(*at('M5F', s_of('M5F', (EA.M5_X, 2500.0))), lat=1.75)
    places['ddi'] = three_pose(*at('R9E', s_of('R9E', (3330.0, EA.DDI[1]))), lat=1.75)
    places['trumpet'] = three_pose(*at('M5F', s_of('M5F', (3650.0, EA.TRUMPET[1]))), lat=1.75)
    places['trumpet_main'] = three_pose(*at('M1R', s_of('M1R', (2900.0, -3300.0))), lat=1.75)
    import fareast as FA
    places['rf'] = three_pose(*at('R10W', 7140 - FA.WEST_END), lat=1.75)
    places['rf_m7'] = three_pose(*at('M7F', 40), lat=1.75)
    places['dt'] = three_pose(*at('M3F', s_of('M3F', (6650.0, 1506.0))), lat=1.75)
    places['dt_m7'] = three_pose(*at('M7F', s_of('M7F', (FA.X7, 2150.0))), lat=1.75)
    places['diamond'] = three_pose(*at('R11', 7150 - FA.WEST_END), lat=1.75)
    places['tl'] = three_pose(*at('R9E', s_of('R9E', (6880.0, FA.TL[1]))), lat=1.75)
    places['tl_m7'] = three_pose(*at('M7F', s_of('M7F', (FA.X7, -150.0))), lat=1.75)
    places['spui'] = three_pose(*at('R12', 7180 - FA.WEST_END), lat=5.25)
    places['dumbbell'] = three_pose(*at('R13w', 7200 - FA.WEST_END), lat=1.75)
    places['parclo'] = three_pose(*at('R14', 3560 - 3480), lat=1.75)
    places['parclo_m5'] = three_pose(*at('M5F', s_of('M5F', (3900.0, -1150.0))), lat=1.75)
    places['superhighway'] = three_pose(*at('SHR', s_of('SHR', (1700, -2000))), lat=3.5)
    places['under_y'] = three_pose(*at('SHR', s_of('SHR', (FE.X_SPLIT + 420, FE.Y0))), lat=3.5)
    places['y_inside'] = three_pose(*at('SHR', s_of('SHR', (FE.X_SPLIT + 60, FE.Y0))), lat=3.5)
    places['uturn_slot'] = three_pose(*at('SHF', s_of('SHF', (FE.XS1 - 150, FE.Y0))), lat=-3.5)
    places['uturn_over'] = three_pose(*at('SHF', s_of('SHF', (FE.X_OU - 750, FE.Y0))), lat=3.5)
    places['uturn_under'] = three_pose(*at('SHR', s_of('SHR', (FE.X_UU + 800, FE.Y0))), lat=3.5)
    ids = list(S); names = [road_name(r) for r in ids]
    track = []
    for k, rid in enumerate(ids):
        d = S[rid]; two = net.XS[d['road'].xs]['kind'] == 'twoway'
        for i in range(0, len(d['s']), 5):
            q = three_pose(d, i); track.append([q['x'], q['y'], q['z'], q['yaw'], k])
            if two: q = three_pose(d, i, flip=True); track.append([q['x'], q['y'], q['z'], q['yaw'], k])
    roads = {rid: dict(name=road_name(rid), notes=dd['road'].notes, length=round(float(dd['s'][-1]), 1), zmax=round(float(dd['z'].max()), 2),
                       zmin=round(float(dd['z'].min()), 2)) for rid, dd in S.items()}
    return dict(spawn=places['village'], places=places, names=names, track=track, roads=roads, variant=B.variant, drive='left',
                units='metres; three.js axes (x east, y up, z south)')

if __name__ == '__main__':
    variant, OUT = sys.argv[1], sys.argv[2]
    os.makedirs(OUT, exist_ok=True)
    B = Builder(variant)
    info = B.build()
    textures = tex.build()
    M = meta(B)
    P_ = make_protos()
    n = glb.write(f'{OUT}/map_{variant}.glb', B.sc, tex.MATERIALS, textures, extras=M, protos=P_)
    # the web page loads the map in parts (each file under the 32 MB the page allows): ground first, then roads
    groups = B.sc.groups()
    cost = {g: sum(m.n for m in B.sc.g.get(g, {}).values()) for g in groups}
    parts = [['terrain', 'trees']]; cur = []; tot = 0
    for gname in sorted((g for g in groups if g not in ('terrain', 'trees')), key=lambda g: -cost[g]):
        if tot + cost[gname] > 420000 and cur: parts.append(cur); cur = []; tot = 0
        cur.append(gname); tot += cost[gname]
    if cur: parts.append(cur)
    sizes = []
    for k, part in enumerate(parts):
        one = glb.Scene(); one.g = {g: B.sc.g[g] for g in part if g in B.sc.g}; one.i = {g: B.sc.i[g] for g in part if g in B.sc.i}
        sizes.append(round(glb.write(f'{OUT}/map_{variant}_{k}.glb', one, tex.MATERIALS, textures, extras=M if k == 0 else dict(part=k), protos=P_) / 1e6, 2))
    print('   parts', sizes)
    json.dump({k: v for k, v in M.items() if k != 'track'}, open(f'{OUT}/map_{variant}.json', 'w'), indent=1)
    print(variant, 'GLB', round(n / 1e6, 2), 'MB', info, B.report, 'clearance problems:', len(B.bad))
    if '--pieces' in sys.argv:
        os.makedirs(f'{OUT}/pieces', exist_ok=True)
        P = P_
        for gname in B.sc.groups():
            if gname in ('terrain', 'trees'): continue
            one = glb.Scene(); one.g = {gname: B.sc.g.get(gname, {})}; one.i = {gname: B.sc.i.get(gname, {})}
            used = {m for m in one.g[gname]} | {m for p in one.i[gname] for m in P[p]}
            mats = {k: v for k, v in tex.MATERIALS.items() if k in used}
            texs = {k: v for k, v in textures.items() if any(m.get('tex') == k for m in mats.values())}
            sz = glb.write(f'{OUT}/pieces/{gname}.glb', one, mats, texs, extras=dict(piece=gname, variant=variant, drive='left',
                          units='metres; x east, y up, z south; same world coordinates as the whole map'), protos=P)
            print('   piece', gname, round(sz / 1e6, 2), 'MB')
    for gname, mm in B.sc.g.items():
        print(f'  {gname:16s}', {k: v.n for k, v in mm.items()}, {k: len(v) for k, v in B.sc.i.get(gname, {}).items()})
