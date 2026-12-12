"""Lakes, reservoirs, rivers, dry river beds and dams for one square of the map.
Two steps, both called by mesh3d.py / mesh3d_hills.py:
  depth = water3d.prepare(W, C, H, flat)   before the road kit runs: how deep to dig the natural ground H (river channels, lake beds).
                                           A road crossing a channel is then higher than the ground under it, so the road kit
                                           builds its own bridge there (deck, piers, barriers), exactly like its other bridges.
  report = water3d.apply(K)                after the roads: water surfaces, dry sandy beds, dams; full ground detail along the water.
  W  the block's water in block metres: dict(areas=[(kind, name, ring, [inner rings])], lines=[(kind, name, width, pts)], dams=[(name, pts, closed)])
  C  the centre of the square in block metres (everything is shifted by -C);  flat: True on the flat map (ground at 0)."""
import numpy as np
import terrain as T, glb, tex
from scipy.ndimage import distance_transform_edt, binary_dilation, gaussian_filter
from scipy.spatial import cKDTree

WATER = (0.13, 0.30, 0.38, 1)
tex.MATERIALS.setdefault('water', dict(color=WATER, rough=0.06, metal=0.0, nocolor=True))
tex.MATERIALS.setdefault('mark_sand', dict(color=(0.74, 0.64, 0.47, 1), rough=1.0, nocolor=True))
WIDTH = dict(river=14.0, canal=8.0, river_dry=10.0, canal_dry=6.0)
LAKES = ('lake', 'reservoir', 'pond', 'lagoon')
DEEP, SLOPE, WET_DOWN, DRY_DEEP = 3.6, 7.0, 1.3, 1.6     # channel floor depth, bank width, water surface below the bank, dry bed depth
PREP = {}


def fill(rings):
    """cells whose centres are inside the rings (even-odd, so inner rings are holes)"""
    NYg, NXg = T.NY, T.NX
    rows, xs = [], []
    for ring in rings:
        P = np.asarray(ring, float)
        if len(P) < 3: continue
        A = P; B = np.roll(P, -1, 0)
        ya = (A[:, 1] - T.Y0) / T.CELL; yb = (B[:, 1] - T.Y0) / T.CELL
        lo = np.ceil(np.minimum(ya, yb) - 1e-9).astype(int); hi = np.ceil(np.maximum(ya, yb) - 1e-9).astype(int)
        lo = np.clip(lo, 0, NYg); hi = np.clip(hi, 0, NYg)
        cnt = hi - lo; ok = cnt > 0
        if not ok.any(): continue
        e = np.repeat(np.flatnonzero(ok), cnt[ok])
        j = np.concatenate([np.arange(a, b) for a, b in zip(lo[ok], hi[ok])])
        t = (j - ya[e]) / (yb[e] - ya[e])
        rows.append(j); xs.append((A[e, 0] + t * (B[e, 0] - A[e, 0]) - T.X0) / T.CELL)
    mask = np.zeros((NYg, NXg), bool)
    if not rows: return mask
    j = np.concatenate(rows); x = np.concatenate(xs)
    o = np.lexsort((x, j)); j = j[o]; x = x[o]
    diff = np.zeros((NYg, NXg + 1), np.int32)
    starts = np.flatnonzero(np.diff(np.concatenate([[-1], j])) != 0); ends = np.concatenate([starts[1:], [len(j)]])
    for a, b in zip(starts, ends):
        row = j[a]; xx = x[a:b]
        for p in range(0, len(xx) - 1, 2):
            i0 = int(np.clip(np.ceil(xx[p] - 1e-9), 0, NXg)); i1 = int(np.clip(np.ceil(xx[p + 1] - 1e-9), 0, NXg))
            if i1 > i0: diff[row, i0] += 1; diff[row, i1] -= 1
    return np.cumsum(diff, 1)[:, :NXg] > 0


def resample(P, step):
    seg = np.hypot(*np.diff(P, axis=0).T); s = np.concatenate([[0], np.cumsum(seg)])
    q = np.arange(0, s[-1], step); q = np.append(q, s[-1])
    return np.stack([np.interp(q, s, P[:, 0]), np.interp(q, s, P[:, 1])], 1)


def in_grid(P, m=60.0):
    return not (P[:, 0].max() < T.X0 - m or P[:, 0].min() > T.X1 + m or P[:, 1].max() < T.Y0 - m or P[:, 1].min() > T.Y1 + m)


def prepare(W, C, H, flat=False):
    """depth to dig into the natural ground H (grid NY x NX); remembers the water levels for apply()"""
    PREP.clear()
    depth = np.zeros(H.shape)
    if not W: return depth
    C = np.asarray(C, float)
    X, Y = T.grid()
    areas = []
    for kind, name, ring, inners in W.get('areas', []):
        rings = [np.asarray(ring, float).reshape(-1, 2) - C] + [np.asarray(r, float).reshape(-1, 2) - C for r in inners]
        if not in_grid(rings[0]): continue
        m = fill(rings)
        if m.sum() < 3: continue
        din = distance_transform_edt(m) * T.CELL
        if kind in LAKES:
            L = -1.0 if flat else float(np.percentile(H[m], 25))
            Lf = None
        else:                                                                  # a river drawn as an area: the surface follows the valley
            if flat: Lf = np.full(H.shape, -WET_DOWN)
            else:
                wsum = gaussian_filter(np.where(m, H, 0.0), 6); wcnt = gaussian_filter(m.astype(float), 6)
                Lf = np.where(wcnt > 1e-3, wsum / np.maximum(wcnt, 1e-3), H) - 0.6
            L = float(np.median(Lf[m]))
        ref = (L if Lf is None else Lf)
        bed = ref - np.clip(1.5 + din * 0.06, 1.5, 9.0)
        dig = np.where(m, np.maximum(H - bed, 0.0), 0.0)
        depth = np.maximum(depth, dig)
        areas.append((kind, m, L, Lf))
    # rivers and canals: a channel DEEP metres deep with banks SLOPE metres wide; dry beds shallow, so roads ford them
    rivers = []
    pts_all, half_all, deep_all = [], [], []
    for kind, name, width, pts in W.get('lines', []):
        P = np.asarray(pts, float).reshape(-1, 2) - C
        if len(P) < 2 or not in_grid(P): continue
        w = min(float(width) if width and width > 1 else WIDTH.get(kind, 10.0), 40.0)
        P = resample(P, 3.0)
        if len(P) < 3: continue
        dry = kind.endswith('_dry')
        Hs = T.bilinear(H, P)
        if flat: lev = np.full(len(P), -WET_DOWN)
        else:                                                                  # the water surface: the valley floor along the river, smoothed
            k = max(3, int(60 / 3.0)); ker = np.ones(k) / k
            pad = np.pad(Hs, (k // 2, k - 1 - k // 2), mode='edge')
            lev = np.minimum(np.convolve(pad, ker, 'valid'), Hs) - WET_DOWN
        rivers.append(dict(kind=kind, P=P, w=w, lev=lev, dry=dry))
        pts_all.append(P); half_all.append(np.full(len(P), w / 2)); deep_all.append(np.full(len(P), DRY_DEEP if dry else DEEP))
    if pts_all:
        P = np.concatenate(pts_all); hw = np.concatenate(half_all); dp = np.concatenate(deep_all)
        near = np.zeros(H.shape, bool)
        ij = T.to_ij(P); ok = T.inside(ij); near[ij[ok, 1], ij[ok, 0]] = True
        reach = int(np.ceil((20 + 2 + SLOPE) / T.CELL)) + 1
        cand = binary_dilation(near, iterations=reach)
        jj, ii = np.nonzero(cand)
        Q = np.stack([X[jj, ii], Y[jj, ii]], 1)
        d, k = cKDTree(P).query(Q)
        inner = hw[k] + 2.0
        prof = np.where(d <= inner, 1.0, np.clip(1 - (d - inner) / SLOPE, 0, 1))
        dig = prof * dp[k]
        depth[jj, ii] = np.maximum(depth[jj, ii], dig)
    PREP.update(W=W, C=C, flat=flat, areas=areas, rivers=rivers, H=H.copy())
    return depth


def flat_quads(mask, z):
    """one quad per run of cells in each row, all at height z"""
    P, I = [], []
    h = T.CELL / 2
    for j in np.flatnonzero(mask.any(1)):
        e = np.flatnonzero(np.diff(np.concatenate([[0], mask[j].astype(np.int8), [0]])))
        y = T.Y0 + j * T.CELL
        for a, b in zip(e[0::2], e[1::2]):
            x0 = T.X0 + a * T.CELL - h; x1 = T.X0 + (b - 1) * T.CELL + h
            q = len(P)
            P += [[x0, y - h, z], [x1, y - h, z], [x1, y + h, z], [x0, y + h, z]]
            I += [q, q + 1, q + 2, q, q + 2, q + 3]
    return np.array(P, float).reshape(-1, 3), np.array(I, np.int64)


def grid_quads(mask, Z):
    """a quad per cell, corners at the heights Z (cell corners: NY+1 x NX+1)"""
    jj, ii = np.nonzero(mask)
    if not len(jj): return np.zeros((0, 3)), np.zeros(0, np.int64)
    h = T.CELL / 2
    x = T.X0 + ii * T.CELL; y = T.Y0 + jj * T.CELL
    P = np.stack([np.stack([x - h, y - h, Z[jj, ii]], 1), np.stack([x + h, y - h, Z[jj, ii + 1]], 1),
                  np.stack([x + h, y + h, Z[jj + 1, ii + 1]], 1), np.stack([x - h, y + h, Z[jj + 1, ii]], 1)], 1).reshape(-1, 3)
    q = np.arange(len(jj)) * 4
    return P, np.stack([q, q + 1, q + 2, q, q + 2, q + 3], 1).ravel()


def corners(F):
    p = np.pad(F, 1, mode='edge')
    return (p[:-1, :-1] + p[1:, :-1] + p[:-1, 1:] + p[1:, 1:]) / 4


def add(K, mat, P, I):
    if len(I) == 0: return
    K.sc.m('water', mat).add(P, np.tile([0.0, 0.0, 1.0], (len(P), 1)), P[:, :2] / 8.0, np.ones((len(P), 4)), I)


def strip(P, offs, Z):
    """a band along the points P at the side offsets offs, heights Z (len(P), len(offs))"""
    t = np.gradient(P, axis=0); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    n = np.stack([-t[:, 1], t[:, 0]], 1)
    G = np.stack([P + n * o for o in offs], 1)
    return np.concatenate([G, Z[..., None]], 2)


def road_tree(K):
    """road points that are on the ground (not on a bridge): a dry bed is hidden where a road fords it"""
    P, H = [], []
    for d in K.S.values():
        g = d['kind'] == 0
        if g.any(): P.append(d['p'][g]); H.append(np.maximum(d['hl'], d['hr'])[g])
    if not P: return None
    return cKDTree(np.concatenate(P)), np.concatenate(H)


def dam(K, pts, closed, level_near):
    P = np.asarray(pts, float)
    if closed and len(P) >= 4:
        ring = P[:-1] if np.allclose(P[0], P[-1]) else P
        if 0.5 * np.sum(ring[:, 0] * np.roll(ring[:, 1], -1) - np.roll(ring[:, 0], -1) * ring[:, 1]) < 0: ring = ring[::-1]
        g = T.bilinear(K.gr, ring)
        crest = max(float(np.percentile(g, 90)), level_near(ring) + 1.5) + 0.5
        Pp, Np, UV, Ip = glb.prism(ring, g - 2.0, crest, top=False)          # the sides (a big dam drawn as an area is rock and earth fill)
        K.sc.m('water', 'concrete').add(Pp, Np, UV, np.tile((0.64, 0.58, 0.48, 1), (len(Pp), 1)), Ip)
        top = fill([ring])                                                    # the top, cell by cell (works for any outline)
        if top.any():
            P2, I2 = flat_quads(top, crest)
            K.sc.m('water', 'concrete').add(P2, np.tile([0.0, 0.0, 1.0], (len(P2), 1)), P2[:, :2] / 6.0, np.tile((0.64, 0.58, 0.48, 1), (len(P2), 1)), I2)
        return 1
    if len(P) < 2 or np.hypot(*np.diff(P, axis=0).T).sum() < 8: return 0
    P = resample(P, 4.0)
    g = T.bilinear(K.gr, P)
    crest = max(float(max(g[0], g[-1])), float(np.percentile(g, 85)), level_near(P) + 1.5) + 0.3
    foot = 3.5 + 0.6 * np.clip(crest - g, 0, 60)                       # a crest 7 m wide, faces sloping out to the foot
    Z = np.stack([g - 1.0, np.full(len(P), crest), np.full(len(P), crest), g - 1.0], 1)
    t = np.gradient(P, axis=0); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    n = np.stack([-t[:, 1], t[:, 0]], 1)
    G = np.stack([P - n * foot[:, None], P - n * 3.5, P + n * 3.5, P + n * foot[:, None]], 1)
    V = np.concatenate([G, Z[..., None]], 2)
    Pm, Nm, UV, Cm, Im = glb.grid(V, flip=True)
    K.sc.m('water', 'concrete').add(Pm, Nm, Pm[:, :2] / 6.0, np.tile((0.80, 0.79, 0.76, 1), (len(Pm), 1)), Im)
    return 1


def apply(K):
    report = dict(lakes=0, wide_rivers=0, rivers=0, dry=0, dams=0, river_bridges=0)
    if not PREP: return report
    gr = K.gr; keep = np.zeros(gr.shape, bool); levels = []
    for kind, m, L, Lf in PREP['areas']:
        dil = binary_dilation(m, iterations=2)
        if Lf is None:
            P, I = flat_quads(dil, L); report['lakes'] += 1
        else:
            P, I = grid_quads(dil, corners(Lf)); report['wide_rivers'] += 1
        add(K, 'water', P, I)
        levels.append((m, L))
        keep |= binary_dilation(dil & ~m, iterations=3)
    rt = road_tree(K)
    for r in PREP['rivers']:
        P, w = r['P'], r['w']
        ij = T.to_ij(P); ok = T.inside(ij)
        if ok.sum() < 3: continue
        k2 = np.zeros(gr.shape, bool); k2[ij[ok, 1], ij[ok, 0]] = True
        keep |= binary_dilation(k2, iterations=int(np.ceil((w / 2 + 2 + SLOPE) / T.CELL)) + 1)
        if r['dry']:                                                    # sand on the bed; hidden where a road fords it
            V = strip(P, [-w / 2, w / 2], np.zeros((len(P), 2)))
            V[..., 2] = T.bilinear(gr, V[:, :, :2].reshape(-1, 2)).reshape(len(P), 2) + 0.08
            hide = ~((P[:, 0] > T.X0 + w) & (P[:, 0] < T.X1 - w) & (P[:, 1] > T.Y0 + w) & (P[:, 1] < T.Y1 - w))
            if rt is not None:
                d, k = rt[0].query(P, distance_upper_bound=60.0); hit = np.isfinite(d)
                hide[hit] = d[hit] < rt[1][k[hit]] + w / 2 + 0.5
            e = np.flatnonzero(np.diff(np.concatenate([[1], hide.astype(np.int8), [1]])))
            for a, b in zip(e[0::2], e[1::2]):
                if b - a < 2: continue
                Pm, Nm, UV, Cm, Im = glb.grid(V[a:b])
                K.sc.m('water', 'mark_sand').add(Pm, np.tile([0.0, 0.0, 1.0], (len(Pm), 1)), Pm[:, :2] / 8.0, np.ones((len(Pm), 4)), Im)
            report['dry'] += 1
        else:                                                           # water in the channel, flat across, falling with the valley
            hw = w / 2 + 2 + SLOPE * (DEEP - WET_DOWN) / DEEP
            V = strip(P, [-hw, hw], np.stack([r['lev'], r['lev']], 1))
            inside = (P[:, 0] > T.X0 + hw) & (P[:, 0] < T.X1 - hw) & (P[:, 1] > T.Y0 + hw) & (P[:, 1] < T.Y1 - hw)   # not past the ground's edge
            e = np.flatnonzero(np.diff(np.concatenate([[0], inside.astype(np.int8), [0]])))
            for a, b in zip(e[0::2], e[1::2]):
                if b - a < 2: continue
                Pm, Nm, UV, Cm, Im = glb.grid(V[a:b])
                K.sc.m('water', 'water').add(Pm, np.tile([0.0, 0.0, 1.0], (len(Pm), 1)), Pm[:, :2] / 8.0, np.ones((len(Pm), 4)), Im)
            report['rivers'] += 1
    for d in K.S.values():                                              # how many road bridges now cross water
        b = d['kind'] == 1
        if b.any():
            ij = T.to_ij(d['p'][b]); ok = T.inside(ij)
            if ok.any() and (PREP['H'][ij[ok, 1], ij[ok, 0]] - gr[ij[ok, 1], ij[ok, 0]] > 2.0).any(): report['river_bridges'] += 1

    def level_near(P):
        best = -1e9
        ij = T.to_ij(np.asarray(P)); ok = T.inside(ij)
        for m, L in levels:
            if ok.any() and binary_dilation(m, iterations=6)[ij[ok, 1], ij[ok, 0]].any(): best = max(best, L)
        return best

    rpts = [r['P'] for r in PREP['rivers'] if not r['dry']]
    rtree = cKDTree(np.concatenate(rpts)) if rpts else None

    def near_river(P):
        return rtree is not None and bool((rtree.query(np.asarray(P))[0] < 60.0).any())

    DAMS_AT = []
    C = PREP['C']
    for name, pts, closed in PREP['W'].get('dams', []):
        P = np.asarray(pts, float).reshape(-1, 2) - C
        if not in_grid(P, 0.0): continue
        if level_near(P) < -1e8 and not near_river(P): continue           # a dam with no water next to it is left out
        ok = dam(K, P, closed, level_near)
        report['dams'] += ok
        if ok: DAMS_AT.append([float(P[:, 0].mean()), float(P[:, 1].mean())])
    K.keep_mask = keep
    report['dam_at'] = DAMS_AT[:5]
    return report
