"""Find barriers (parapets, guardrails, median barriers) that cut across a drivable lane."""
import sys, numpy as np, build, net
from shapely.geometry import LineString
from shapely.strtree import STRtree
B = build.Builder(sys.argv[1] if len(sys.argv) > 1 else 'hills'); B.build(with_terrain=False)
lines = []; meta = []
for rid, kind, a, b, P in B.barriers:
    if len(P) < 2: continue
    lines.append(LineString(P[:, :2])); meta.append((rid, kind, a, b, P))
tree = STRtree(lines)
hits = []
for rid, d in B.S.items():
    xs = net.XS[d['road'].xs]; lw = xs.get('lane_w', net.LANE); W = xs['lanes'] * lw
    lats = [-W / 2 + lw * (k + 0.5) for k in range(xs['lanes'])] if xs['kind'] == 'oneway' else [lw / 2, -lw / 2]
    for lat in lats:
        P = d['p'] + d['n'] * lat; L = LineString(P)
        for j in tree.query(L):
            inter = L.intersection(lines[j])
            if inter.is_empty: continue
            pts = [inter] if inter.geom_type == 'Point' else [g for g in getattr(inter, 'geoms', []) if g.geom_type == 'Point']
            for q in pts:
                q = np.array(q.coords[0])
                i = int(np.argmin(np.hypot(*(P - q).T)))
                Pb = meta[j][4]; k = int(np.argmin(np.hypot(*(Pb[:, :2] - q).T)))
                if abs(d['zd'][i] - Pb[k, 2]) < 2.0:
                    hits.append((rid, round(float(d['s'][i])), round(lat, 2), meta[j][0], meta[j][1], round(float(d['zd'][i]), 2), q.round(1).tolist()))
seen = set()
for h in hits:
    key = (h[0], h[3], h[4], h[1] // 20)
    if key in seen: continue
    seen.add(key); print(h)
print('total', len(hits))
