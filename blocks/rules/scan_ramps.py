"""Find steep bridge / dip ramps (from the flat build) in every block, and say whether they sit at a block edge.
usage: python -I -B -X utf8 scan_ramps.py <blocks folder> <out json>"""
import sys, os, gzip, pickle, glob, json
import numpy as np
LIM = 0.09
found = []; roads_with_ramps = 0; blocks = 0
for f in sorted(glob.glob(os.path.join(sys.argv[1], 'b_*.tile'))):
    block = os.path.basename(f)[:-5]; blocks += 1
    D = pickle.load(gzip.open(f, 'rb'))
    for rid, d in D['roads'].items():
        ps = np.asarray(d['ps'], float); pz = np.asarray(d['pz'], float)
        if len(ps) < 3 or np.abs(pz).max() < 0.5: continue
        roads_with_ramps += 1
        q = np.arange(0, ps[-1], 2.0)
        if len(q) < 12: continue
        z = np.interp(q, ps, pz); g = np.abs(z[10:] - z[:-10]) / 20.0
        bad = np.flatnonzero(g > LIM)
        if not len(bad): continue
        i = int(bad[np.argmax(g[bad])]); s = float(q[i] + 10); Lr = float(ps[-1])
        found.append(dict(block=block, rid=rid, xs=d['rest']['xs'], slope=round(float(g.max()), 3), s=round(s), L=round(Lr), near_end=bool(min(s, Lr - s) <= 80), metres=int(len(bad) * 2)))
json.dump(found, open(sys.argv[2], 'w'))
ne = [x for x in found if x['near_end']]; inn = [x for x in found if not x['near_end']]
print('blocks %d | roads with a bridge or dip: %d | roads with a ramp steeper than %.0f%%: %d' % (blocks, roads_with_ramps, LIM * 100, len(found)))
print('  at a block edge (within 80 m of a road end): %d, %d m | inside the road: %d, %d m' % (len(ne), sum(x['metres'] for x in ne), len(inn), sum(x['metres'] for x in inn)))
print('  blocks affected: %d' % len({x['block'] for x in found}))
for x in sorted(inn, key=lambda x: -x['slope'])[:6]: print('  inside:', x)
