"""One block of the squeezed Africa map -> one small file the Godot game streams from (no 3D in it, only data).
Runs the road kit's own set-up (road heights, bridges, cuttings, graded ground, river channels), then stores:
  roads   centre line points in global squeezed metres (relative to the block's anchor), height, half widths, lanes, flags
  ground  the graded ground on a 2x coarser grid than the kit's (about 17 m), 0.25 m steps, as row differences
  water   water surface level on the same grid (lakes, wide rivers); narrow rivers as centre lines with level and width
  dams, traffic lights, place names
usage: python -I -B -X utf8 export_block.py <kit> <recipe folder> <block .tile> <out folder> [heights folder]
Global squeezed metres:  X = (lon - LON_REF) * KX * cos(lat),  Y = lat * KY   (one frame for the whole map, so blocks never mis-join)."""
import sys, os, gzip, json, math, pickle, re, struct, time, zlib
sys.dont_write_bytecode = True
KIT, RECIPE, TILE, OUT = sys.argv[1:5]
sys.path.insert(0, KIT); sys.path.insert(1, RECIPE)
import numpy as np
import net, geom, profile
import terrain as T
import terrain_layer as TL
if len(sys.argv) > 5: TL.HEIGHTS_DIR = sys.argv[5]

LON_REF, KX, KY, GTOP = 33.75, 111320.0 / 5.0, 110574.0 / 5.0, 1200.0
VERSION = 5
t0 = time.time()
block = os.path.basename(TILE)[:-5]
ix, iy = [int(v) for v in block.split('_')[1:]]
D = pickle.load(gzip.open(TILE, 'rb'))
LON0, LAT0, MX, MY, HX, HY = D['frame']


def to_global(P):
    """block metres -> global squeezed metres (float64)"""
    P = np.asarray(P, float)
    lon = LON0 + P[:, 0] / MX; lat = LAT0 + P[:, 1] / MY
    return np.stack([(lon - LON_REF) * KX * np.cos(np.radians(lat)), lat * KY], 1)



def simplify_keep(P, Z, A, F, tol=0.06, ztol=0.04, atol=0.05):
    """indices of the points to keep: a point may go only if the line between its neighbours kept passes within tol of it
    (and of its height and widths), and no flag changes there.  The game puts the dropped points back by straight lines."""
    n = len(P)
    if n <= 2: return np.arange(n)
    keep = np.zeros(n, bool); keep[0] = keep[-1] = True
    keep[np.flatnonzero(np.diff(F) != 0)] = True; keep[np.flatnonzero(np.diff(F) != 0) + 1] = True
    stack = []
    fixed = np.flatnonzero(keep)
    for i, j in zip(fixed[:-1], fixed[1:]): stack.append((i, j))
    while stack:
        i, j = stack.pop()
        if j <= i + 1: continue
        t = (np.arange(i + 1, j) - i) / (j - i)
        Pl = P[i] + (P[j] - P[i]) * t[:, None]; Zl = Z[i] + (Z[j] - Z[i]) * t; Al = A[i] + (A[j] - A[i]) * t[:, None]
        e = np.maximum.reduce([np.hypot(*(P[i + 1:j] - Pl).T) / tol, np.abs(Z[i + 1:j] - Zl) / ztol, np.abs(A[i + 1:j] - Al).max(1) / atol])
        k = int(np.argmax(e))
        if e[k] > 1.0:
            m = i + 1 + k; keep[m] = True; stack += [(i, m), (m, j)]
    return np.flatnonzero(keep)

AX, AY = to_global(np.zeros((1, 2)))[0]                    # the block's anchor: its centre, in global metres

# ---------------------------------------------------------------- the road kit's set-up (same steps as mesh3d_hills.py)
roads = {}
for rid, d in D['roads'].items():
    p = np.asarray(d['pts'], float)
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    q = np.linspace(0, s[-1], max(2, int(s[-1] / 2.0) + 1))
    p = np.stack([np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])], 1)
    r = net.Road.__new__(net.Road); r.__dict__.update(d['rest']); r.constraints = []
    r.path = geom.Path(p)
    r.prof = profile.Prof(np.asarray(d['ps'], float) * (r.path.L / max(d['L'], 1e-6)), np.asarray(d['pz'], float))
    roads[rid] = r
R, RINGS, BULBS = roads, D['rings'], D['bulbs']
HALF = max(HX, HY) + 100
import features as FE, east as EA, fareast as FA, build as BD
T.CELL = max(T.CELL, HALF / 650.0)
T.X0, T.X1, T.Y0, T.Y1 = -(HALF + 160), HALF + 160, -(HALF + 160), HALF + 160
T.NX = int((T.X1 - T.X0) / T.CELL) + 1; T.NY = int((T.Y1 - T.Y0) / T.CELL) + 1
far = np.array([1e7, 1e7]); T.MC = far; T.MH = 0.0
GX, GY = T.grid()
C = np.zeros(2)
have_heights = True
try:
    ROADF, FIELD, GROUND = TL.build((LON0, LAT0, MX, MY), C, GX, GY, 1.0, 0.06, [], True, block)
    FIELD = FIELD + GROUND['top_m'] - GTOP                 # one height datum for every block (the kit wants ground below 0)
except TL.NoHeights:
    have_heights = False
    FIELD = np.full(GX.shape, -GTOP + 1500.0 / 5.0)         # no heights for this block yet: level ground
    GROUND = dict(real=0)

paths, zoff = {}, {}
for rid, r in R.items():
    n = max(2, int(r.path.L / 2.0) + 1); s = np.linspace(0, r.path.L, n)
    paths[rid] = np.stack([np.interp(s, r.path.s, r.path.p[:, 0]), np.interp(s, r.path.s, r.path.p[:, 1])], 1)
    zoff[rid] = r.prof(s)
links = [(rid, l[0]) for rid, r in R.items() for l in (getattr(r, 'src', None), getattr(r, 'dst', None)) if l and l[0] in R]
pins = TL.boundary_pins(paths, (LON0, LAT0, MX, MY), C, block, skip={q[0] for q in RINGS})
ROADLIM = 0.06
BASE = {}
for ROADLIM in ((0.06, 0.08, 0.10, 0.12) if paths else ()):          # a block with no roads (sea, lake, desert) has nothing to solve
    BASE = TL.road_base(paths, lambda P: T.bilinear(FIELD, P), ROADLIM, {q[0] for q in RINGS}, pins, links)
    bad = tot = 0
    for rid, p in paths.items():
        dd = BASE[rid] + zoff[rid] - T.bilinear(FIELD, p); sel = np.abs(zoff[rid]) < 0.5
        bad += int((((dd > 2.5) | (dd < -9.0)) & sel).sum()); tot += len(p)
    if bad <= 0.05 * tot: break

net.ROADS.clear()
for rid, r in R.items():
    s = np.linspace(0, r.path.L, len(paths[rid]))
    r.prof = profile.Prof(s, zoff[rid] + BASE[rid])
    r.xs_sched = [tuple(e) for e in (getattr(r, 'xs_sched', None) or [(0.0, r.xs)])]
    net.add(r)
net.build = lambda: net.ROADS
profile.solve = lambda *a, **k: None
profile.check = lambda *a, **k: []
WD = None
if D.get('water'):
    import water3d
    WD = water3d.prepare(D['water'], C, FIELD, flat=False)


def hills(self, variant, roads_):
    self.variant = variant
    self.h = FIELD.copy() - (WD if WD is not None else 0.0)


T.Natural.__init__ = hills
net.CL = far; net.HJ = far; net.RC = far
EA.TURBINE = far; EA.DDI = far; EA.TRUMPET = far
for name in ('RF', 'DT', 'DM', 'TL', 'SP', 'DB', 'PC'): setattr(FA, name, far)
FA.RINGS[:] = [(q[0], q[1], q[2], q[3]) for q in RINGS if q[0] in net.ROADS]
FE.CROSS = []
FE.BULBS = [(rid, at_end) for rid, at_end in BULBS if rid in net.ROADS]
FE.landforms = lambda X, Y: np.zeros_like(X)
if R:
    K = BD.Builder('flat')
else:                                                   # no roads at all (open sea, a lake, empty desert): the kit's
    class K:                                            # build needs roads, so take the ground as it is, water dug in
        S = {}
        gr = FIELD - (WD if WD is not None else 0.0)
t_setup = time.time() - t0

# ---------------------------------------------------------------- roads: only the points on this block's own square
own = lambda P: (np.abs(P[:, 0]) <= HX + 2.5) & (np.abs(P[:, 1]) <= HY + 2.5)
from scipy.spatial import cKDTree
tee_starts = [(d['p'][0], max(d['hl'][0], d['hr'][0])) for d in K.S.values() if d['road'].tee]
tee_ends = [(d['p'][-1], max(d['hl'][-1], d['hr'][-1])) for d in K.S.values() if getattr(d['road'], 'tee_end', False)]
joins = tee_starts + tee_ends
jt = cKDTree(np.array([j[0] for j in joins])) if joins else None
jr = np.array([j[1] for j in joins]) if joins else None
KIND_CODE = dict(twoway=0, oneway=1, rail=2)
road_meta, P_all, Z_all, H_all, F_all = [], [], [], [], []
pieces_kit = []                                       # (road id, first kit point, end kit point, piece index)
n_points = 0
for rid, d in K.S.items():
    r = d['road']; xs = net.XS[r.xs]
    keep = own(d['p'])
    if keep.sum() < 2: continue
    # quiet: where markings stop (the junction box: a side road joins here)
    quiet = np.zeros(len(d['s']), bool)
    if jt is not None and not r.tee and not getattr(r, 'tee_end', False):
        dd, k = jt.query(d['p'], distance_upper_bound=40.0); hit = np.isfinite(dd)
        quiet[hit] = dd[hit] < jr[k[hit]] + 4.0
    e = np.flatnonzero(np.diff(np.concatenate([[0], keep.astype(np.int8), [0]])))
    for a, b in zip(e[0::2], e[1::2]):
        a = max(0, a - 1); b = min(len(d['s']), b + 1)            # one point past the edge, so pieces from two blocks overlap
        if b - a < 2: continue
        sl = np.arange(a, b)
        sl = sl[simplify_keep(d['p'][a:b], d['z'][a:b], np.stack([d['hl'][a:b], d['hr'][a:b], d['W'][a:b], d['nl'][a:b]], 1),
                              (d['kind'][a:b].astype(np.int32) | (d['attL'][a:b].astype(np.int32) << 2) | (d['attR'][a:b].astype(np.int32) << 3)
                               | (quiet[a:b].astype(np.int32) << 4)))]
        G = to_global(d['p'][sl]) - [AX, AY]
        P_all.append(G.astype(np.float32)); Z_all.append((d['z'][sl] + GTOP).astype(np.float32))
        H_all.append(np.stack([d['hl'][sl], d['hr'][sl], d['W'][sl] / 2.0, d['nl'][sl]], 1).astype(np.float16))
        kind = d['kind'][sl].astype(np.uint8)
        fl = (kind & 3) | (d['attL'][sl].astype(np.uint8) << 2) | (d['attR'][sl].astype(np.uint8) << 3) | (quiet[sl].astype(np.uint8) << 4) \
            | ((d['dirt'][sl] > 0.5).astype(np.uint8) << 5) | ((d['cab'][sl] > 0.5).astype(np.uint8) << 6)
        F_all.append(fl.astype(np.uint8))
        road_meta.append([rid, KIND_CODE.get(xs['kind'], 0), float(xs.get('lane_w', net.LANE)), int(n_points), int(len(sl)),
                          1 if (r.tee and a == 0) else 0, 1 if (getattr(r, 'tee_end', False) and b == len(d['s'])) else 0,
                          1 if getattr(r, 'signal', False) else 0])
        pieces_kit.append((rid, a, b, len(road_meta) - 1))
        n_points += len(sl)
PTS = np.concatenate(P_all) if P_all else np.zeros((0, 2), np.float32)
ZS = np.concatenate(Z_all) if Z_all else np.zeros(0, np.float32)
HW = np.concatenate(H_all) if H_all else np.zeros((0, 4), np.float16)
FL = np.concatenate(F_all) if F_all else np.zeros(0, np.uint8)

# ---------------------------------------------------------------- ground and water level grids (block metres, 2x coarser)
gr = K.gr
# the natural ground (no roads, no water dug in: the game does both itself) on a 3x coarser grid (about 26 m), averaged
F3 = 3
ny, nx = FIELD.shape
gy2, gx2 = ny // F3, nx // F3
g2 = FIELD[:gy2 * F3, :gx2 * F3].reshape(gy2, F3, gx2, F3).mean(axis=(1, 3))
cell2 = T.CELL * F3
x0 = T.X0 + T.CELL * (F3 - 1) / 2.0; y0 = T.Y0 + T.CELL * (F3 - 1) / 2.0
q = np.round((g2 + GTOP) / 0.25).astype(np.int32)                   # 0.25 m steps above the datum
qp = np.pad(q, ((1, 0), (1, 0)), mode='edge')
ground_pred = (q - (qp[1:, :-1] + qp[:-1, 1:] - qp[:-1, :-1])).astype(np.int32)
ground_pred[0, :] = np.diff(np.concatenate([[0], q[0]])); ground_pred[1:, 0] = np.diff(q[:, 0])
wl = np.full(gr.shape, np.nan)
if WD is not None:
    import water3d
    for kind_, m, L, Lf in water3d.PREP['areas']:
        lv = np.full(gr.shape, L) if Lf is None else Lf
        wl = np.where(m & ~(wl > lv), lv, wl)
# water level on the kit's grid halved (about 17 m): lakes need their shore line finer than the ground
W2 = 2
wy, wx = (ny - 1) // W2, (nx - 1) // W2
w2 = np.fmax.reduce([wl[0:W2 * wy:2, 0:W2 * wx:2], wl[1:W2 * wy + 1:2, 0:W2 * wx:2], wl[0:W2 * wy:2, 1:W2 * wx + 1:2], wl[1:W2 * wy + 1:2, 1:W2 * wx + 1:2]])
wq = np.where(np.isfinite(w2), np.round((w2 + GTOP) / 0.25), -1).astype(np.int32)
wgrid = dict(x0=T.X0 + T.CELL / 2.0, y0=T.Y0 + T.CELL / 2.0, cell=T.CELL * W2, nx=int(wq.shape[1]), ny=int(wq.shape[0]))

rivers = []
RIV = []
if WD is not None:
    for rv in water3d.PREP['rivers']:
        P = rv['P']; inside = own(P)
        if inside.sum() < 2: continue
        e = np.flatnonzero(np.diff(np.concatenate([[0], inside.astype(np.int8), [0]])))
        for a, b in zip(e[0::2], e[1::2]):
            a = max(0, a - 1); b = min(len(P), b + 1)
            if b - a < 2: continue
            ii = np.arange(a, b)[simplify_keep(P[a:b], rv['lev'][a:b], np.zeros((b - a, 1)), np.zeros(b - a, np.int32), tol=0.6, ztol=0.15)]
            G = to_global(P[ii]) - [AX, AY]
            lev = (rv['lev'][ii] + GTOP) if not rv['dry'] else np.full(len(ii), -1.0)
            RIV.append(np.concatenate([G, lev[:, None]], 1).astype(np.float32))
            rivers.append([int(sum(len(x) for x in RIV[:-1])), int(len(ii)), round(float(rv['w']), 1), int(rv['dry'])])
RIVP = np.concatenate(RIV) if RIV else np.zeros((0, 3), np.float32)

dams = []
if D.get('water'):
    for name, pts, closed in D['water'].get('dams', []):
        P = np.asarray(pts, float).reshape(-1, 2)
        if not own(P).any() or len(P) < 2: continue
        g = T.bilinear(gr, P)
        G = to_global(P) - [AX, AY]
        dams.append(dict(name=name, closed=int(closed), pts=np.round(G, 1).ravel().tolist(), ground=np.round(g + GTOP, 1).tolist()))

signals = []                                           # [X, Y, z, piece, metres along that piece] of each junction with lights
for rid, d in K.S.items():
    r = d['road']
    for q_ in getattr(r, 'signals', None) or []:
        q_ = np.asarray(q_, float)
        if not own(q_[None])[0]: continue
        i = int(np.argmin(np.hypot(*(d['p'] - q_).T)))
        piece = [pk for pk in pieces_kit if pk[0] == rid and pk[1] <= i < pk[2]]
        if not piece: continue
        _, a, b, mi = piece[0]
        G = to_global(d['p'][i][None])[0] - [AX, AY]
        signals.append([round(float(G[0]), 2), round(float(G[1]), 2), round(float(d['z'][i]) + GTOP, 2), mi, round(float(d['s'][i] - d['s'][a]), 2)])

labels = []
for l in D.get('labels', []):
    P = np.array([[l[1], l[2]]], float)
    if own(P)[0]:
        G = to_global(P)[0]
        labels.append([l[0], round(float(G[0]), 1), round(float(G[1]), 1)])

# ---------------------------------------------------------------- write
blobs = {}
def blob(name, arr):
    blobs[name] = np.ascontiguousarray(arr).tobytes()
def deltas(a):                                                      # integer centimetres, each value minus the one before
    q_ = np.round(np.asarray(a, float) * 100).astype(np.int64)
    return np.diff(np.concatenate([np.zeros((1,) + q_.shape[1:], np.int64), q_]), axis=0).astype(np.int32)
blob('pts', deltas(PTS)); blob('z', deltas(ZS)); blob('hw', np.round(HW.astype(np.float32) * np.array([10, 10, 10, 1])).astype(np.uint8))
blob('flags', FL); blob('ground', ground_pred); blob('water', wq.astype(np.int32)); blob('rivers', deltas(RIVP))
table, off = {}, 0
for k, v in blobs.items(): table[k] = [off, len(v)]; off += len(v)
head = dict(version=VERSION, block=block, ix=ix, iy=iy, frame=[LON0, LAT0, MX, MY, HX, HY], anchor=[AX, AY], datum=GTOP,
            lon_ref=LON_REF, kx=KX, ky=KY, heights=int(have_heights),
            grid=dict(x0=x0, y0=y0, cell=cell2, nx=int(q.shape[1]), ny=int(q.shape[0]), step=0.25, coding='plane'), wgrid=wgrid,
            roads=road_meta, rivers=rivers, dams=dams, signals=signals, labels=labels, blobs=table)
hj = json.dumps(head, separators=(',', ':'), ensure_ascii=False).encode('utf-8')
payload = struct.pack('<I', len(hj)) + hj + b''.join(blobs.values())
os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, block + '.bin'), 'wb') as f:
    f.write(b'AFB1' + struct.pack('<I', len(payload)) + zlib.compress(payload, 9))
print(json.dumps(dict(block=block, roads=len(road_meta), points=int(n_points), rivers=len(rivers), dams=len(dams), signals=len(signals),
                      kb=round(os.path.getsize(os.path.join(OUT, block + '.bin')) / 1024), setup_s=round(t_setup, 1), s=round(time.time() - t0, 1),
                      heights=int(have_heights))))
