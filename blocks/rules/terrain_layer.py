"""Ground heights for one block of the squeezed Africa map.

Real heights (Copernicus 90 m tiles) are shrunk by the same 5 as the distances, so slopes stay the real ones.  Then
no slope is allowed to be steeper than CAP, and the heights are scaled by a strength (0 = flat, 1 = full).  The ground is
at or below 0 everywhere, which is what the road kit expects of its ground (hollows are negative).
A flat pad goes under every roundabout, so the ring, its island and its arms start level.  Round a pad the ground may not
rise or fall faster than the cap (a cone), so the pad never makes a step.  Pads that sit close together are given levels
the ground can join."""
import os, math
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

Image.MAX_IMAGE_PIXELS = None
DEM_DIR = ''      # whole tiles, only the Kenya area is on this PC
HEIGHTS_DIR = ''                      # one small file per block, made on GitHub for every block
PPD = 1200                       # pixels per degree, about 90 m
SQUEEZE = 5.0
SMOOTH_PX = 1.5                  # calms roofs and tree tops in the surface model
MARGIN_PX = 150                  # look this far past the block, so the slope cap gives the same ground on both sides of an edge


class NoHeights(Exception):
    pass


def tile_path(la, lo):
    return os.path.join(DEM_DIR, 'Copernicus_DSM_COG_30_%s%02d_00_%s%03d_00_DEM.tif' % (
        'N' if la >= 0 else 'S', abs(la), 'E' if lo >= 0 else 'W', abs(lo)))


def mosaic(lon_a, lon_b, lat_a, lat_b, pad=4):
    """heights on the global pixel grid: pixel (m, k) is at longitude m / PPD and latitude k / PPD.  Row i is k = k1 - i."""
    m0 = int(math.floor(lon_a * PPD)) - pad; m1 = int(math.ceil(lon_b * PPD)) + pad
    k0 = int(math.floor(lat_a * PPD)) - pad; k1 = int(math.ceil(lat_b * PPD)) + pad
    A = np.zeros((k1 - k0 + 1, m1 - m0 + 1), np.float32)
    have, missing = [], []
    for la in range((k0 - 1) // PPD, (k1 - 1) // PPD + 1):
        for lo in range(m0 // PPD, m1 // PPD + 1):
            p = tile_path(la, lo)
            if not os.path.exists(p):
                missing.append((la, lo)); continue
            T = np.asarray(Image.open(p), dtype=np.float32)          # rows north to south
            ma, mb = max(m0, lo * PPD), min(m1, lo * PPD + PPD - 1)
            ka, kb = max(k0, la * PPD + 1), min(k1, (la + 1) * PPD)
            if ma > mb or ka > kb: continue
            A[k1 - kb:k1 - ka + 1, ma - m0:mb - m0 + 1] = T[(la + 1) * PPD - kb:(la + 1) * PPD - ka + 1, ma - lo * PPD:mb - lo * PPD + 1]
            have.append((la, lo))
    if not have:
        raise NoHeights('no height tiles for this block yet')
    A[A < -500] = 0.0                                                  # no-data cells
    return A, m0, k1, have, missing


def load_block(block):
    """the block's own height file (made by cloud_flat/heights_shard.py): heights in metres, m0, k1 as in mosaic(), or None"""
    p = os.path.join(HEIGHTS_DIR, block + '.npz')
    if not block or not os.path.exists(p): return None
    z = np.load(p)
    return np.cumsum(z['d'].astype(np.int32), axis=1).astype(np.float32) / 4.0, int(z['m0']), int(z['k1'])


def _lower(Z, cx, cy, cd, rounds=3):
    """the highest surface under Z that has no slope steeper than the costs allow (a cone envelope), by sweeps"""
    Z = Z.copy(); ny, nx = Z.shape
    for _ in range(rounds):
        for i in range(1, ny):
            np.minimum(Z[i], Z[i - 1] + cy, out=Z[i])
            np.minimum(Z[i, 1:], Z[i - 1, :-1] + cd, out=Z[i, 1:]); np.minimum(Z[i, :-1], Z[i - 1, 1:] + cd, out=Z[i, :-1])
        for i in range(ny - 2, -1, -1):
            np.minimum(Z[i], Z[i + 1] + cy, out=Z[i])
            np.minimum(Z[i, 1:], Z[i + 1, :-1] + cd, out=Z[i, 1:]); np.minimum(Z[i, :-1], Z[i + 1, 1:] + cd, out=Z[i, :-1])
        for j in range(1, nx): np.minimum(Z[:, j], Z[:, j - 1] + cx, out=Z[:, j])
        for j in range(nx - 2, -1, -1): np.minimum(Z[:, j], Z[:, j + 1] + cx, out=Z[:, j])
    return Z


def cap_slope(H, dx, dy, cap):
    """no slope steeper than cap: halfway between the highest surface under H and the lowest surface over H that obey it"""
    cx, cy, cd = cap * dx, cap * dy, cap * math.hypot(dx, dy)
    return 0.5 * (_lower(H, cx, cy, cd) - _lower(-H, cx, cy, cd))


def smootherstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * t * (t * (t * 6 - 15) + 10)


def build(frame, C, X, Y, strength, cap, pads=(), real=False, block=None):
    """heights on the kit's grid (X, Y are local metres, C the local origin in block metres).
    frame = lon0, lat0, mx, my (metres per degree after squeezing); pads = (x, y, flat radius) in local metres.
    Returns road field, ground field, info.  real=False: one ground for both, no slope over cap.
    real=True: the ground keeps its real shape (heights shrunk by 5, nothing capped) and the roads are laid on the slope-capped
    version of it, so the kit cuts, bridges or tunnels where the two differ."""
    lon0, lat0, mx, my = frame
    lon = lon0 + (X + C[0]) / mx; lat = lat0 + (Y + C[1]) / my
    own = load_block(block) if real else None
    if own is not None:
        A, m0, k1 = own; have, missing = [('block file',)], []
    else:
        A, m0, k1, have, missing = mosaic(float(lon.min()), float(lon.max()), float(lat.min()), float(lat.max()), pad=30 if real else MARGIN_PX)
    H = gaussian_filter(A, SMOOTH_PX) / SQUEEZE
    if real:                                           # the ground keeps its real shape: nothing to cap, no pads
        top = float(H.max())
        rows = k1 - lat * PPD; cols = lon * PPD - m0
        ground = strength * (map_coordinates(H, [rows.ravel(), cols.ravel()], order=3, mode='nearest').reshape(X.shape) - top)
        gy, gx = np.gradient(ground, float(X[0, 1] - X[0, 0]))
        return None, ground, dict(top_m=round(top, 2), relief_m=round(float(ground.max() - ground.min()), 1),
                                  ground_steepest_percent=round(float(np.hypot(gx, gy).max()) * 100, 1), tiles=len(have), missing_tiles=len(missing), flat_pads=0, real=1)
    Hc = cap_slope(H, mx / PPD, my / PPD, cap)
    top = float(H.max()) if real else float(Hc.max())
    rows = k1 - lat * PPD; cols = lon * PPD - m0
    sampled = map_coordinates(Hc, [rows.ravel(), cols.ravel()], order=3, mode='nearest').reshape(X.shape)
    field = strength * (sampled - top)
    ground = strength * (map_coordinates(H, [rows.ravel(), cols.ravel()], order=3, mode='nearest').reshape(X.shape) - top) if real else None
    slope = max(cap * strength, 1e-4)
    step = float(X[0, 1] - X[0, 0])
    P = []
    for cx, cy, r0 in pads:
        j = int(round((cx - X[0, 0]) / step)); i = int(round((cy - Y[0, 0]) / step))
        if 0 <= i < X.shape[0] and 0 <= j < X.shape[1]: P.append((cx, cy, r0, float(field[i, j])))
    flat_pads = len(P)
    if P:
        P = np.array(P); hc = P[:, 3].copy()
        dist = np.hypot(P[:, 0][:, None] - P[:, 0][None], P[:, 1][:, None] - P[:, 1][None])
        allowed = slope * np.maximum(dist - P[:, 2][:, None] - P[:, 2][None], 0.0)    # how far apart two levels may be
        rows = np.arange(len(hc))
        for _ in range(400):                                   # pads close together get levels the ground can join
            diff = hc[:, None] - hc[None]
            over = np.abs(diff) - allowed
            np.fill_diagonal(over, -1.0)
            worst = np.argmax(over, axis=1); ex = over[rows, worst]
            if ex.max() <= 0.01: break
            hc = hc + np.where(ex > 0, -0.5 * ex * np.sign(diff[rows, worst]), 0.0)
        lo = np.full(X.shape, -np.inf); hi = np.full(X.shape, np.inf)
        for (cx, cy, r0, _), h in zip(P, hc):                  # level on the pad, no steeper than the cap round it
            cone = slope * np.maximum(np.hypot(X - cx, Y - cy) - r0, 0.0)
            np.maximum(lo, h - cone, out=lo); np.minimum(hi, h + cone, out=hi)
        field = np.minimum(np.maximum(field, lo), hi)
        for (cx, cy, r0, _), h in zip(P, hc):
            field[np.hypot(X - cx, Y - cy) <= r0] = h
    cell = float(X[0, 1] - X[0, 0])
    gy, gx = np.gradient(field, cell)
    if real:
        gy, gx = np.gradient(ground, cell)
    gfield = ground if real else field
    info = dict(top_m=round(top, 2), relief_m=round(float(gfield.max() - gfield.min()), 1), ground_steepest_percent=round(float(np.hypot(gx, gy).max()) * 100, 1),
                tiles=len(have), missing_tiles=len(missing), flat_pads=flat_pads, real=int(real))
    return field, gfield, info


def boundary_pins(paths, frame, C, block, tol=150.0, skip=()):
    """the road ends that lie at the edge of the block (within tol squeezed metres): [(road id, 'start' or 'end')]"""
    lon0, lat0, mx, my = frame; ix, iy = [int(v) for v in block.split('_')[1:]]
    W, E, S, N = ix * 0.5, (ix + 1) * 0.5, iy * 0.5, (iy + 1) * 0.5
    out = []
    for rid, p in paths.items():
        if rid in skip: continue                       # a roundabout's start and end are on the ring, not an edge
        for which, i in (('start', 0), ('end', -1)):
            lon = lon0 + (p[i, 0] + C[0]) / mx; lat = lat0 + (p[i, 1] + C[1]) / my
            if min((lon - W) * mx, (E - lon) * mx, (lat - S) * my, (N - lat) * my) <= tol: out.append((rid, which))
    return out


def road_base(paths, ground_at, slope, ring_ids=(), pins=(), links=()):
    """The height each road lies at before its own bridge or cutting offsets, for ground that keeps its real shape.
    The roads form a network (samples 2 m apart, joined where two roads are within 2.5 m of each other).  Along that network no
    height may change faster than slope, and the heights stay as close to the ground as that allows: halfway between the
    highest and the lowest surface that obey the limit (the same envelope idea as cap_slope, with distance measured along the
    roads).  Roads that meet or cross at a place share its height, a roundabout is level.
    paths = {road id: n x 2 sample points}; ground_at(P) gives the ground height at points.  Returns {road id: heights}.
    pins = [(road id, 'start' or 'end')]: those road ends (the ones at the edge of a block) are held at the ground height there,
    and the roads near them stay within the slope limit of it, so the next block, which does the same, meets them."""
    ids = list(paths)
    counts = np.array([len(paths[k]) for k in ids]); off = np.concatenate([[0], np.cumsum(counts)]); N = int(off[-1])
    P = np.concatenate([paths[k] for k in ids]); G = np.asarray(ground_at(P), float).copy()
    owner = np.repeat(np.arange(len(ids)), counts)
    ring_owner = np.zeros(len(ids), bool)
    for i, k in enumerate(ids):
        if k in ring_ids:
            ring_owner[i] = True; G[off[i]:off[i + 1]] = G[off[i]:off[i + 1]].mean()
    r, c, w = [], [], []
    for i, k in enumerate(ids):
        if counts[i] < 2: continue
        a = np.arange(off[i], off[i] + counts[i] - 1); seg = slope * np.hypot(*np.diff(paths[k], axis=0).T) + 1e-9
        r += [a, a + 1]; c += [a + 1, a]; w += [seg, seg]
    pr = cKDTree(P).query_pairs(2.5, output_type='ndarray')
    if len(pr):
        keep = (owner[pr[:, 0]] != owner[pr[:, 1]]) | (ring_owner[owner[pr[:, 0]]] & (np.abs(pr[:, 0] - pr[:, 1]) > 20))
        pr = pr[keep]; r += [pr[:, 0], pr[:, 1]]; c += [pr[:, 1], pr[:, 0]]; w += [np.full(len(pr), 1e-6)] * 2
    # roads that join each other (a slip road and its main road, a side road and the road it meets) share their height
    # wherever they run within 8 m of each other: along a merge lane, and at the join itself
    for a, b in links:
        if a not in paths or b not in paths or a == b: continue
        ia, ib = ids.index(a), ids.index(b)
        d, j = cKDTree(paths[b]).query(paths[a], distance_upper_bound=8.0)
        ok = np.isfinite(d)
        if ok.any():
            na = off[ia] + np.flatnonzero(ok); nb = off[ib] + j[ok]
            r += [na, nb]; c += [nb, na]; w += [np.full(len(na), 1e-6)] * 2
    r = np.concatenate(r); c = np.concatenate(c); w = np.concatenate(w)

    def solve(start):                                   # cheapest way to each sample from any sample, paying start there
        M = csr_matrix((np.concatenate([w, start + 1e-9]), (np.concatenate([r, np.full(N, N)]), np.concatenate([c, np.arange(N)]))), shape=(N + 1, N + 1))
        return dijkstra(M, directed=True, indices=N)[:N]
    lo = G.min() + solve(G - G.min()); hi = G.max() - solve(G.max() - G)
    base = 0.5 * (lo + hi)
    if pins:
        pin_nodes = np.array([off[ids.index(rid)] + (0 if which == 'start' else counts[ids.index(rid)] - 1) for rid, which in pins], int)
        pg = G[pin_nodes]

        def reach(cost):                                 # cheapest way from any pin to each sample
            M = csr_matrix((np.concatenate([w, cost + 1e-9]), (np.concatenate([r, np.full(len(pin_nodes), N)]), np.concatenate([c, pin_nodes]))), shape=(N + 1, N + 1))
            return dijkstra(M, directed=True, indices=N)[:N]
        up = pg.min() + reach(pg - pg.min()); down = pg.max() - reach(pg.max() - pg)       # no higher / no lower than the pins allow
        base = np.minimum(np.maximum(base, down), up)
    return {k: base[off[i]:off[i + 1]] for i, k in enumerate(ids)}
