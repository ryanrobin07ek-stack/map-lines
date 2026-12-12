"""Steep ramps at the free end of a road or rail (nothing joins it there): the end may sit lower or higher than 0, so the ramp can be gentle.
usage: python -I -B -X utf8 fix_free_ends.py <blocks folder> <scan json from scan_ramps.py> <backup folder> [dry]
(Other notes as in fix_seam_ramps.py.)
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



def free_end(D, rid, d, which):
    """nothing else of this block starts, ends or passes within 6 m of this end"""
    e = end_xy(d, which)
    for r2, d2 in D['roads'].items():
        if r2 == rid: continue
        p = np.asarray(d2['pts'], float)
        if np.hypot(*(p - e).T).min() < 6.0:
            return False
        # between points of a long segment
        for a, b in zip(p[:-1], p[1:]):
            ab = b - a; L2 = float(ab @ ab)
            if L2 > 0:
                u = min(max(float((e - a) @ ab) / L2, 0.0), 1.0)
                if np.hypot(*(a + u * ab - e)) < 6.0: return False
    return True


scan = json.load(open(SCAN))
stats = dict(fixed=0, not_free=0, junction=0, fixed_at={})
done = set()
for rec in sorted(scan, key=lambda r: r['block']):
    A = rec['block']; D = get(A); d = D['roads'][rec['rid']]
    which = 'start' if rec['s'] < rec['L'] - rec['s'] else 'end'
    if (A, rec['rid'], which) in done: continue
    done.add((A, rec['rid'], which))
    if not free_end(D, rec['rid'], d, which): stats['not_free'] += 1; continue
    t, z0, L = side_profile(d, which)
    pins = [i + 0 for i in junction_pins(D, rec['rid'], d, which, t)]
    if L < W: pins.append(len(t) - 1)
    for g in LIMITS:
        z1 = relax(z0, g)
        if all(abs(z1[i] - z0[i]) < 0.05 for i in pins): break
    else:
        stats['junction'] += 1; continue
    stats['fixed'] += 1; stats['fixed_at'][g] = stats['fixed_at'].get(g, 0) + 1
    if DRY: continue
    put(d, which, t, z1); changed.add(A)
print('steep ramps looked at: %d | fixed at a free end: %d (limits used: %s) | an end that something joins: %d | a junction in the way: %d' % (
    len(done), stats['fixed'], stats['fixed_at'], stats['not_free'], stats['junction']))
if not DRY:
    os.makedirs(BACKUP, exist_ok=True)
    for b in sorted(changed):
        src = os.path.join(BLOCKS, b + '.tile'); dst = os.path.join(BACKUP, b + '.tile')
        if not os.path.exists(dst): shutil.copy2(src, dst)
        with gzip.open(src, 'wb', compresslevel=6) as fh: pickle.dump(tiles[b], fh, protocol=pickle.HIGHEST_PROTOCOL)
    print('tiles rewritten: %d (originals kept in %s)' % (len(changed), BACKUP))
