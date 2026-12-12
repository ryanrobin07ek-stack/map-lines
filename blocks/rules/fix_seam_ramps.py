"""Make the bridge and dip ramps that were cut short at a block edge gentle, by letting them run on into the next block.
usage: python -I -B -X utf8 fix_seam_ramps.py <blocks folder> <scan json from scan_ramps.py> <backup folder> [dry]
For every steep ramp at a block edge the road (or rail) on both sides of the edge is taken as one profile; the dips are pulled
down and the bridges pulled up so that nothing is steeper than a limit (6%, if the roads and junctions on the way allow it,
else 8, 10 or 12%).  The height at a crossing is not changed, so its clearance stays; a junction on the way keeps its height."""
import sys, os, gzip, pickle, json, math, shutil
import numpy as np

BLOCKS, SCAN, BACKUP = sys.argv[1:4]
DRY = len(sys.argv) > 4 and sys.argv[4] == 'dry'
W, STEP, LIMITS = 400.0, 2.0, (0.06, 0.08, 0.10, 0.12)
tiles, changed = {}, set()


def get(block):
    if block not in tiles:
        p = os.path.join(BLOCKS, block + '.tile')
        tiles[block] = pickle.load(gzip.open(p, 'rb')) if os.path.exists(p) else None
    return tiles[block]


def lonlat(D, xy):
    lon0, lat0, mx, my = D['frame'][:4]
    return lon0 + xy[0] / mx, lat0 + xy[1] / my


def side_profile(d, which):
    L = float(d['L']); ps = np.asarray(d['ps'], float); pz = np.asarray(d['pz'], float)
    t = np.arange(0, min(W, L) + 1e-9, STEP)
    return t, np.interp(t if which == 'start' else L - t, ps, pz), L


def end_xy(d, which):
    p = d['pts']
    return np.asarray(p[0] if which == 'start' else p[-1], float)


def junction_pins(D, rid, d, which, t):
    """distances from the seam where another road of this block ends on this road (a junction), so its height must stay"""
    p = np.asarray(d['pts'], float); s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    q = t if which == 'start' else s[-1] - t
    xy = np.stack([np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])], 1)
    pins = []
    for r2, d2 in D['roads'].items():
        if r2 == rid: continue
        for e in (d2['pts'][0], d2['pts'][-1]):
            dist = np.hypot(*(xy - np.asarray(e, float)).T)
            i = int(np.argmin(dist))
            if dist[i] < 4.0 and 2.0 < t[i]: pins.append(i)
    return pins


def lower(z, g):
    z = z.copy(); c = g * STEP
    for i in range(1, len(z)): z[i] = min(z[i], z[i - 1] + c)
    for i in range(len(z) - 2, -1, -1): z[i] = min(z[i], z[i + 1] + c)
    return z


def relax(z0, g):
    """dips pulled down and bridges pulled up until no slope is over g"""
    neg = np.minimum(z0, 0.0); pos = np.maximum(z0, 0.0)
    return lower(neg, g) - lower(-pos, g)


def put(d, which, t, z):
    L = float(d['L']); ps = np.asarray(d['ps'], float); pz = np.asarray(d['pz'], float)
    s = t if which == 'start' else L - t
    keep = ps > t[-1] if which == 'start' else ps < L - t[-1]
    ns = np.concatenate([s, ps[keep]]); nz = np.concatenate([z, pz[keep]])
    o = np.argsort(ns, kind='stable'); d['ps'] = ns[o]; d['pz'] = nz[o]


scan = json.load(open(SCAN))
stats = dict(fixed=0, kept_junction=0, no_mate=0, not_on_edge=0, fixed_at={})
done = set()
for rec in sorted(scan, key=lambda r: r['block']):
    if not rec['near_end']: continue
    A = rec['block']; D = get(A); d = D['roads'][rec['rid']]
    which = 'start' if rec['s'] < rec['L'] - rec['s'] else 'end'
    key = (A, rec['rid'], which)
    if key in done: continue
    done.add(key)
    xy = end_xy(d, which); lon, lat = lonlat(D, xy)
    ix, iy = [int(v) for v in A.split('_')[1:]]
    best = None
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx == 0 and dy == 0: continue
            B = 'b_%d_%d' % (ix + dx, iy + dy)
            gx = max((ix + dx) * 0.5 - lon, lon - (ix + dx + 1) * 0.5, 0.0); gy = max((iy + dy) * 0.5 - lat, lat - (iy + dy + 1) * 0.5, 0.0)
            if max(gx, gy) > 0.003: continue                                  # the end is not near that neighbour
            DB = get(B)
            if DB is None: continue
            for r2, d2 in DB['roads'].items():
                for w2 in ('start', 'end'):
                    lo2, la2 = lonlat(DB, end_xy(d2, w2))
                    gap = math.hypot((lo2 - lon) * D['frame'][2], (la2 - lat) * D['frame'][3])
                    if gap < 150.0 and d2['rest']['xs'] == d['rest']['xs'] and (best is None or gap < best[0]): best = (gap, r2, w2, B)
    if best is None:
        stats['no_mate'] += 1; continue
    DB = get(best[3]); B = best[3]; best = best[:3]
    _, rb, wb = best; db = DB['roads'][rb]
    tA, zA, LA = side_profile(d, which); tB, zB, LB = side_profile(db, wb)
    u = np.concatenate([-tB[::-1], tA[1:]]); z0 = np.concatenate([zB[::-1], zA[1:]])
    z0[len(tB) - 1] = 0.5 * (zA[0] + zB[0])
    pins = [len(tB) - 1 - i for i in junction_pins(DB, rb, db, wb, tB)] + [len(tB) - 1 + i - 1 for i in junction_pins(D, rec['rid'], d, which, tA)]
    if LB < W: pins.append(0)
    if LA < W: pins.append(len(u) - 1)
    for g in LIMITS:
        z1 = relax(z0, g)
        if all(abs(z1[i] - z0[i]) < 0.05 for i in pins): break
    else:
        stats['kept_junction'] += 1; continue
    stats['fixed'] += 1; stats['fixed_at'][g] = stats['fixed_at'].get(g, 0) + 1
    if DRY: continue
    k = len(tB) - 1
    put(db, wb, tB, z1[:k + 1][::-1]); put(d, which, tA, z1[k:])
    changed.update([A, B])
print('steep ramps at block edges looked at: %d | fixed: %d (limits used: %s) | left because a junction is in the way: %d | no matching road end in a neighbour block: %d | (unused: %d)' % (
    len(done), stats['fixed'], stats['fixed_at'], stats['kept_junction'], stats['no_mate'], stats['not_on_edge']))
if not DRY:
    os.makedirs(BACKUP, exist_ok=True)
    for b in sorted(changed):
        src = os.path.join(BLOCKS, b + '.tile'); dst = os.path.join(BACKUP, b + '.tile')
        if not os.path.exists(dst): shutil.copy2(src, dst)
        with gzip.open(src, 'wb', compresslevel=6) as fh: pickle.dump(tiles[b], fh, protocol=pickle.HIGHEST_PROTOCOL)
    print('tiles rewritten: %d (originals kept in %s)' % (len(changed), BACKUP))
