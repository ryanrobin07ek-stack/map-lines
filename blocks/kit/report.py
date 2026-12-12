"""Clearance report: every place one road passes over another, with the vertical gap (road surface to road surface)."""
import sys, json, numpy as np, net, profile, build
R = net.build(); profile.solve(R, log=lambda *a: None)
C = profile.check(R)
rows = {}
for c in C:
    up = c['upper']; lo = c['b'] if c['a'] == up else c['a']
    zu, zl = (c['z'][0], c['z'][1]) if c['a'] == up else (c['z'][1], c['z'][0])
    zu, zl = max(c['z']), min(c['z'])
    k = (up, lo)
    if k not in rows or c['min_dz'] < rows[k]['gap']:
        rows[k] = dict(upper=up, lower=lo, gap=round(c['min_dz'], 2), zu=round(zu, 2), zl=round(zl, 2), ok=c['ok'])
rows = sorted(rows.values(), key=lambda r: (-r['zu'], r['upper'], r['lower']))
def kind(r):
    if r['zl'] < -1: return 'tunnel underpass (6.5 m below)'
    if r['zl'] > 3: return 'deck over deck (13 m+ above ground road)'
    return 'deck over road (6.5 m)'
out = ['| Upper road | Lower road | Upper level (m) | Lower level (m) | Gap (m) | Case | OK |', '|---|---|---|---|---|---|---|']
for r in rows:
    out.append(f"| {build.road_name(r['upper'])} ({r['upper']}) | {build.road_name(r['lower'])} ({r['lower']}) | {r['zu']:.2f} | {r['zl']:.2f} | {r['gap']:.2f} | {kind(r)} | {'yes' if r['ok'] and r['gap'] >= 6.5 else 'NO'} |")
md = '\n'.join(out)
open(sys.argv[1], 'w').write(md + '\n')
mins = min(r['gap'] for r in rows)
dd = [r for r in rows if r['zl'] > 3]
print('crossings', len(rows), 'smallest gap', mins, 'all ok', all(r['ok'] and r['gap'] >= 6.5 for r in rows))
print('deck-over-deck', len(dd), 'lowest upper level', min(r['zu'] for r in dd) if dd else None)
lv = {rid: round(float(r.prof.z.max()), 2) for rid, r in R.items() if r.prof.z.max() > 1}
print('levels', sorted(set(round(v / 6.5) for v in lv.values())), lv)
