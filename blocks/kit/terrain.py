"""Ground for both variants: natural terrain, then road classification (grade / bridge / tunnel),
then grading (plateaus under roads, fill and cut slopes) on an 8 m grid."""
import sys, numpy as np
from scipy.ndimage import distance_transform_edt, grey_dilation, grey_erosion, binary_closing, binary_opening
sys.path.insert(0, '/home/claude/world/gen')
from noise import Noise
import net

CELL = 8.0
X0, X1, Y0, Y1 = -2560.0, 8700.0, -3400.0, 3120.0
NX = int((X1 - X0) / CELL) + 1; NY = int((Y1 - Y0) / CELL) + 1
MC, MR, MH = np.array([40.0, 120.0]), 430.0, 80.0      # the ridge the tunnel goes through
COVER = 9.0                                              # rock above the road surface that makes it a tunnel
BRIDGE = 2.5                                             # higher than this above the valley floor: a viaduct
NZ = Noise(4242)

def grid():
    xs = X0 + np.arange(NX) * CELL; ys = Y0 + np.arange(NY) * CELL
    return np.meshgrid(xs, ys)            # [iy, ix]

def mountain(x, y):
    d = np.hypot(x - MC[0], y - MC[1]) / MR
    b = np.clip(1 - d * d, 0, 1) ** 2
    rough = NZ.ridged(x / 260 + 3, y / 260 - 2, 4) - 0.45
    return b * (MH + 22 * rough)

class Natural:
    """natural ground before grading. hills: rolling country, flattened near the designed roads"""
    def __init__(self, variant, roads):
        self.variant = variant
        X, Y = grid()
        hard = np.zeros(X.shape, bool)
        for r in roads.values():
            if r.follow: continue
            ij = to_ij(r.path.p[::4]); ok = inside(ij)
            hard[ij[ok, 1], ij[ok, 0]] = True
        D = distance_transform_edt(~hard) * CELL
        if variant == 'hills':
            h = 26 * NZ.fbm(X / 900, Y / 900, 5) + 9 * NZ.fbm(X / 260 + 7, Y / 260 - 3, 4)
            h += 30 * np.clip((np.abs(Y - 700) - 1300) / 900, 0, 1)        # higher hills at the north and south edges
            m = 0.12 + 0.88 * np.clip((D - 70) / 650, 0, 1) ** 1.3
            h = h * m
        else:
            h = 0.25 * NZ.fbm(X / 300, Y / 300, 3)
        import features as FE
        self.h = h + mountain(X, Y) + FE.landforms(X, Y)
    def __call__(self, P):
        return bilinear(self.h, np.asarray(P, float))

def to_ij(P):
    return np.round((np.asarray(P)[:, :2] - [X0, Y0]) / CELL).astype(int)
def inside(ij):
    return (ij[:, 0] >= 0) & (ij[:, 0] < NX) & (ij[:, 1] >= 0) & (ij[:, 1] < NY)
def bilinear(h, P):
    fx = np.clip((P[:, 0] - X0) / CELL, 0, NX - 1.001); fy = np.clip((P[:, 1] - Y0) / CELL, 0, NY - 1.001)
    i = fx.astype(int); j = fy.astype(int); u = fx - i; v = fy - j
    return (h[j, i] * (1 - u) * (1 - v) + h[j, i + 1] * u * (1 - v) + h[j + 1, i] * (1 - u) * v + h[j + 1, i + 1] * u * v)

def runs(mask, min_len):
    """clean a boolean run mask (per 2 m sample): drop runs/gaps shorter than min_len samples (ends padded)"""
    k = min_len + 2; m = np.pad(mask, k, mode='edge')
    m = binary_closing(m, np.ones(min_len)) if m.any() else m
    m = binary_opening(m, np.ones(min_len)) if m.any() else m
    return m[k:-k] & True

def sample_roads(roads, nat, step=2.0):
    """per road: s, xy, tangent, left normal, z, half widths, kind ('grade' | 'bridge' | 'tunnel')"""
    out = {}
    for r in roads.values():
        n = max(2, int(np.ceil(r.path.L / step)) + 1); s = np.linspace(0, r.path.L, n)
        p = np.stack([np.interp(s, r.path.s, r.path.p[:, 0]), np.interp(s, r.path.s, r.path.p[:, 1])], 1)
        t = np.gradient(p, axis=0); tn = np.linalg.norm(t, axis=1)
        t[tn < 1e-9] = (1.0, 0.0); tn[tn < 1e-9] = 1.0; t /= tn[:, None]; nn = np.stack([-t[:, 1], t[:, 0]], 1)
        z = r.prof(s)
        hl = np.zeros(n); hr = np.zeros(n); dirt = np.zeros(n); cab = np.zeros(n); W = np.zeros(n); nl = np.zeros(n, int)
        sched = [(e[0], e[1], e[2] if len(e) > 2 else 40.0) for e in r.xs_sched]
        def lane_w(x): return net.XS[x]['lanes'] * net.XS[x].get('lane_w', net.LANE)
        a0, b0 = net.half_width(sched[0][1])
        hl[:] = a0; hr[:] = b0; W[:] = lane_w(sched[0][1]); nl[:] = net.XS[sched[0][1]]['lanes']
        dirt[:] = 1.0 if net.XS[sched[0][1]].get('dirt') else 0.0
        cab[:] = 1.0 if net.XS[sched[0][1]].get('cabro') else 0.0
        for k in range(1, len(sched)):
            s0, x1, bl = sched[k]; x0 = sched[k - 1][1]
            a0, b0 = net.half_width(x0); a1, b1 = net.half_width(x1)
            u = np.clip((s - s0) / bl, 0, 1); u = u * u * (3 - 2 * u); m = s >= s0
            hl[m] = (a0 + (a1 - a0) * u)[m]; hr[m] = (b0 + (b1 - b0) * u)[m]
            W[m] = (lane_w(x0) + (lane_w(x1) - lane_w(x0)) * u)[m]
            # a lane that is dropped ends where the taper starts; a lane that is gained starts where it ends
            gain = net.XS[x1]['lanes'] > net.XS[x0]['lanes']
            nl[m] = np.where(u[m] >= 1.0 if gain else u[m] > 0.0, net.XS[x1]['lanes'], net.XS[x0]['lanes'])
            d0 = 1.0 if net.XS[x0].get('dirt') else 0.0; d1 = 1.0 if net.XS[x1].get('dirt') else 0.0
            dirt[m] = (d0 + (d1 - d0) * u)[m]
            c0 = 1.0 if net.XS[x0].get('cabro') else 0.0; c1 = 1.0 if net.XS[x1].get('cabro') else 0.0
            cab[m] = (c0 + (c1 - c0) * u)[m]
        zn = nat(p)
        if r.follow:
            kind = np.zeros(n, int)
        else:
            import features as FE
            walled = FE.in_sunk(p) if r.id in ('M1F', 'M1R') else np.zeros(n, bool)
            tun = runs((zn - z) > COVER, 10) & ~walled
            br = runs(((z - np.minimum(zn, 0.0)) > BRIDGE) & ((z - zn) > BRIDGE), 6) & ~tun
            kind = np.where(tun, 2, np.where(br, 1, 0))
        out[r.id] = dict(road=r, s=s, p=p, t=t, n=nn, z=z, hl=hl, hr=hr, dirt=dirt, cab=cab, kind=kind, walled=(FE_in_sunk(r, p)), zn=zn, W=W, nl=nl, forced=np.zeros(n, bool))
    # a road below the ground with another road right above it is a covered underpass (box tunnel)
    from scipy.spatial import cKDTree
    ids = list(out); P = np.concatenate([out[k]['p'] for k in ids]); Z = np.concatenate([out[k]['z'] for k in ids])
    ZN = np.concatenate([out[k]['zn'] for k in ids])
    RI = np.concatenate([np.full(len(out[k]['s']), i) for i, k in enumerate(ids)]); tr = cKDTree(P)
    atg = np.abs(Z - np.minimum(ZN, 0.0)) < 2.0          # roads at ground level
    for i, k in enumerate(ids):
        d = out[k]
        if d['road'].follow: continue
        below = (d['zn'] - d['z']) > 2.5
        if not below.any(): continue
        nb = tr.query_ball_point(d['p'], 9.0)
        up = np.array([below[q] and any(RI[j] != i and atg[j] and 4.5 < Z[j] - d['z'][q] < 12 for j in js) for q, js in enumerate(nb)])
        if not up.any(): continue
        if getattr(d['road'], 'open_cut', False):
            # an open cutting instead: the road above crosses it on a short bridge
            off = np.concatenate([[0], np.cumsum([len(out[k]['s']) for k in ids])])
            for q, js in enumerate(nb):
                if not below[q]: continue
                for j in js:
                    if RI[j] == i or not atg[j] or not (4.5 < Z[j] - d['z'][q] < 12): continue
                    du = out[ids[RI[j]]]; jj = j - off[RI[j]]
                    lo, hi = max(0, jj - 9), min(len(du['s']), jj + 10)
                    du['kind'][lo:hi] = 1
            continue
        f = np.convolve(up.astype(float), np.ones(13), 'same') > 0      # 12 m beyond the road above, each side
        f = runs(f & below, 10)
        d['kind'] = np.where(f, 2, d['kind']); d['forced'] = f
    # a road crossing 4.5 m or more above another one (not in a tunnel) is on a bridge there, even where the
    # natural ground is high: the ground is cut away for the road below
    K = np.concatenate([out[k]['kind'] for k in ids])
    for i, k in enumerate(ids):
        d = out[k]
        if d['road'].xs == 'rail' and False: continue
        nb = tr.query_ball_point(d['p'], 9.0)
        over = np.array([any(RI[j] != i and K[j] != 2 and d['z'][q] - Z[j] > 4.5 for j in js) for q, js in enumerate(nb)])
        if not over.any(): continue
        f = (np.convolve(over.astype(float), np.ones(13), 'same') > 0) & (d['kind'] == 0)
        d['kind'] = np.where(f, 1, d['kind'])
    return out

def FE_in_sunk(r, p):
    import features as FE
    return FE.in_sunk(p) if r.id in ('M1F', 'M1R') else np.zeros(len(p), bool)

def stamp(S, sel, lat_l, lat_r, val, raster, op):
    """write val at the cells covered by samples sel between -lat_r (right) and +lat_l (left)"""
    if not sel.any(): return
    p = S['p'][sel]; nn = S['n'][sel]; v = val[sel]; L = lat_l[sel]; R = lat_r[sel]
    for f in np.linspace(0, 1, int(np.ceil((L + R).max() / (CELL * 0.4))) + 2):
        q = p + nn * (-R + (L + R) * f)[:, None]
        ij = to_ij(q); ok = inside(ij)
        op.at(raster, (ij[ok, 1], ij[ok, 0]), v[ok])

def grade(roads, nat, S, pads=()):
    X, Y = grid()
    soft = np.full(X.shape, np.inf); hardv = np.full(X.shape, np.inf); cut_seed = np.full(X.shape, np.inf)
    cover = np.full(X.shape, -np.inf)
    for rid, d in S.items():
        g = (d['kind'] == 0) & ~d['walled']; b = d['kind'] == 1; tnl = d['kind'] == 2; w = (d['kind'] == 0) & d['walled']
        rb = d['z'] - (1.05 if net.XS[d['road'].xs]['kind'] == 'rail' else 0.3)
        stamp(d, g, d['hl'] + 12, d['hr'] + 12, rb, soft, np.minimum)
        stamp(d, g, d['hl'] + 1.5, d['hr'] + 1.5, rb, hardv, np.minimum)
        stamp(d, w, d['hl'] + 1.2, d['hr'] + 1.0, rb, hardv, np.minimum)
        stamp(d, b, d['hl'] + 4, d['hr'] + 4, np.minimum(d['zn'], d['z'] - 4.0), cut_seed, np.minimum)
        stamp(d, tnl, d['hl'] + 3, d['hr'] + 3, np.where(d['forced'], d['z'] + 6.35, d['z'] + 8.5), cover, np.maximum)
    for poly, zp in pads:          # junction boxes and turning circles: flat pads
        from matplotlib.path import Path as MP
        lo = poly.min(0) - 14; hi = poly.max(0) + 14
        m = (X >= lo[0]) & (X <= hi[0]) & (Y >= lo[1]) & (Y <= hi[1])
        q = np.stack([X[m], Y[m]], 1); mp = MP(poly)
        ins = mp.contains_points(q, radius=-3.0) | mp.contains_points(q, radius=3.0)
        near = mp.contains_points(q, radius=24.0) | mp.contains_points(q, radius=-24.0)
        sv = soft[m]; hv = hardv[m]
        soft[m] = np.where(near, np.minimum(sv, zp - 0.3), sv); hardv[m] = np.where(ins, np.minimum(hv, zp - 0.3), hv)
    plate = np.isfinite(soft)
    FILL = np.where(plate, soft, -np.inf); CUT = np.where(plate, soft, np.inf)
    CUT = np.minimum(CUT, cut_seed)
    fp = np.ones((3, 3), bool)
    for _ in range(40):                     # fill slopes 1:2 (4 m drop per 8 m cell)
        F2 = np.maximum(FILL, grey_dilation(FILL, footprint=fp) - 4.0 * 1.2)
        if np.array_equal(F2, FILL): break
        FILL = F2
    for _ in range(60):                     # cut slopes 1:1.25
        C2 = np.minimum(CUT, grey_erosion(CUT, footprint=fp) + 6.4 * 1.2)
        if np.array_equal(C2, CUT): break
        CUT = C2
    h = nat.h
    gr = np.maximum(np.minimum(h, CUT), FILL)
    gr = np.where(plate, soft, gr)
    gr = np.where(np.isfinite(hardv), hardv, gr)
    gr = np.where(plate, gr, np.maximum(gr, cover))     # keep the rock over the tunnels, never above a road at grade
    return gr

def build(variant):
    import profile
    R = net.build()
    flat0 = Natural('flat', R)           # follow roads use the natural ground of the variant
    nat = Natural(variant, R)
    profile.solve(R, terrain=nat, log=lambda *a: None)
    S = sample_roads(R, nat)
    gr = grade(R, nat, S)
    return R, nat, S, gr

if __name__ == '__main__':
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    for v in ('hills', 'flat'):
        R, nat, S, gr = build(v)
        fig, ax = plt.subplots(1, 2, figsize=(28, 11))
        ext = (X0, X1, Y0, Y1)
        for a, im, t in ((ax[0], nat.h, 'natural'), (ax[1], gr, 'graded')):
            ls = np.gradient(im, axis=1) - np.gradient(im, axis=0)
            a.imshow(im, origin='lower', extent=ext, cmap='terrain', vmin=-20, vmax=110)
            a.imshow(ls, origin='lower', extent=ext, cmap='gray', alpha=0.35, vmin=-4, vmax=4)
            for d in S.values():
                c = np.array(['k', 'r', 'b'])[d['kind'][::3]]
                a.scatter(d['p'][::3, 0], d['p'][::3, 1], c=c, s=0.6)
            a.set_title(f'{v} {t}')
        plt.savefig(f'out/terrain_{v}.png', dpi=55, bbox_inches='tight')
        k = {rid: (np.sum(d['kind'] == 1) * 2, np.sum(d['kind'] == 2) * 2) for rid, d in S.items()}
        print(v, 'bridge/tunnel m:', {a: b for a, b in k.items() if b != (0, 0)})
        print(v, 'ground range', gr.min(), gr.max())
