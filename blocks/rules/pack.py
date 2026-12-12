"""One built block -> a small file the PC can turn back into 3D, with its road and place names.
usage: python -I -B -X utf8 pack.py <kit> <built .pkl> <block roads .json.gz> <map_data> <out .tile> <W> <E> <S> <N>"""
import sys, os, gzip, json, math, pickle, collections
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
KIT, PKL, BIG, MAPDATA, OUT = sys.argv[1:6]
WIN = tuple(float(v) for v in sys.argv[6:10])
sys.path[:0] = [HERE, KIT]
import numpy as np
from scipy.spatial import cKDTree
import layout

F = layout.Frame(*WIN)
D = pickle.load(open(PKL, 'rb'))


def keep_mask(pts, tol):
    """Douglas-Peucker without recursion"""
    keep = np.zeros(len(pts), bool); keep[0] = keep[-1] = True
    todo = [(0, len(pts) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2: continue
        v = pts[b] - pts[a]; n = math.hypot(*v)
        p = pts[a + 1:b] - pts[a]
        d = np.abs(v[0] * p[:, 1] - v[1] * p[:, 0]) / n if n > 1e-6 else np.hypot(*p.T)
        i = int(np.argmax(d))
        if d[i] > tol:
            m = a + 1 + i; keep[m] = True; todo += [(a, m), (m, b)]
    return keep


roads = {}
for rid, r in D['roads'].items():
    rest = {k: v for k, v in vars(r).items() if k not in ('path', 'prof', 'constraints')}
    p = r.path.p
    s = np.linspace(0, r.path.L, max(2, int(r.path.L / 2.0) + 1))
    z = np.asarray(r.prof(s), float)
    zk = keep_mask(np.stack([s * 0.01, z], 1), 0.02)
    roads[rid] = dict(rest=rest, pts=p[keep_mask(p, 0.03)].astype(np.float32), L=float(r.path.L),
                      ps=s[zk].astype(np.float32), pz=z[zk].astype(np.float32))

labels = []
built = [layout.dense(r.path.p, 5.0) for r in D['roads'].values() if r.xs not in ('rail', 'circ')]
if built:
    built = np.concatenate(built)
    tree = cKDTree(built)
    by = collections.defaultdict(list)
    for w in json.load(gzip.open(BIG, 'rt', encoding='utf-8')):
        n = (w.get('name') or '').strip()
        if n: by[n].append(layout.dense(np.array([F.xy(a, b) for a, b in w['p']], float), 10.0))
    for n, parts in by.items():
        q = np.concatenate(parts)
        if len(q) < 8: continue
        d, i = tree.query(q)
        on = built[i[d < 45.0]]
        if len(on) < 8 or float((d < 45.0).mean()) < 0.25: continue
        chosen = [on[np.argmin(np.hypot(*(on - np.median(on, 0)).T))]]
        while len(chosen) < 4:
            far = np.min([np.hypot(*(on - c).T) for c in chosen], 0)
            if far.max() < 900: break
            chosen.append(on[int(far.argmax())])
        labels += [[n, round(float(c[0]), 1), round(float(c[1]), 1), 0] for c in chosen]
for xy, kind, name in layout.read_places(MAPDATA, F):
    if abs(xy[0]) <= F.hx and abs(xy[1]) <= F.hy and name:
        labels.append([name, round(float(xy[0]), 1), round(float(xy[1]), 1), 1])

out = dict(win=WIN, frame=(F.lon0, F.lat0, F.mx, F.my, F.hx, F.hy), roads=roads, rings=D['rings'], bulbs=D['bulbs'], labels=labels)
with gzip.open(OUT, 'wb', compresslevel=6) as f:
    pickle.dump(out, f, protocol=4)
km = sum(v['L'] for v in roads.values() if v['rest']['xs'] != 'rail') / 1000
print('PACKED km=%.1f roads=%d bytes=%d' % (km, len(roads), os.path.getsize(OUT)))
