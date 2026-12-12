import math
"""Interchange generators (left-hand traffic). Exits and joins are on the nearside (left).
Both interchanges are built from one quadrant pattern rotated in 90 degree steps about the centre,
which maps EB -> NB -> WB -> SB, so every quadrant is the same design."""
import numpy as np, math
from geom import fillet, Path, rot
from net import Road, add

def _rot_path(pts, k, c):
    return [tuple(rot(np.array(p, float) - c, 90 * k) + c) for p in pts]

def _host(roads, name, pt):
    r = roads[name]; s, d = r.path.project(np.array(pt)); return (name, float(s))

def cloverleaf(roads, c, EB, NB, WB, SB, group='cloverleaf', Rl=55.0, off=15.5, t0=8.0):
    """EB,NB,WB,SB: carriageway road ids. Loops for right turns, outer connectors for left turns."""
    hosts = [EB, NB, WB, SB]
    for k in range(4):
        a, b, d = hosts[k], hosts[(k + 1) % 4], hosts[(k + 3) % 4]
        # outer connector a -> b (left turn): diverge from a before the crossing, swing round outside the loop
        P = [(-640, t0), (-500, off), (-330, off), (-185, 185), (-off, 330), (-off, 500), (-t0, 640)]
        pts = [tuple(np.array(p) + c) for p in P]; pts = _rot_path(pts, k, c)
        p = fillet(pts, [300, 160, 220, 160, 300])
        add(Road(f'CLo{k}', p, 'ramp', group, rank=1, src=_host(roads, a, pts[0]), dst=_host(roads, b, pts[-1]),
                 notes=f'cloverleaf left-turn connector {a}->{b}'))
        # loop b -> a (right turn): leave b after the crossing, 270 degrees to the left, join a before the crossing
        cx, cy = -off - Rl, off + Rl
        ang = np.linspace(0, 1.5 * math.pi, 300)                        # CCW from the right-hand point
        arc = np.stack([cx + Rl * np.cos(ang), cy + Rl * np.sin(ang)], 1)
        ly = np.linspace(off + 10, cy, 60); lead = np.stack([-off + (off - t0) * np.clip(1 - (ly - ly[0]) / 40, 0, 1) ** 2, ly], 1)[:-1]
        tx = np.linspace(cx, -off - 10, 60); tail = np.stack([tx, off - (off - t0) * np.clip((tx - tx[0]) / (tx[-1] - tx[0]) * 1.6 - 0.6, 0, 1) ** 2], 1)[1:]
        pts = np.vstack([lead, arc, tail]) + c
        pts = np.array(_rot_path(pts, k, c))
        p = Path(pts).resample(1.0)
        add(Road(f'CLl{k}', p, 'ramp', group, rank=1, src=_host(roads, b, pts[0]), dst=_host(roads, a, pts[-1]),
                 notes=f'cloverleaf loop {b}->{a}'))

def stack(roads, c, EB, NB, WB, SB, group='stack', off=15.5, Rs=95.0, Rf=230.0, Ls=380.0, Lf=700.0, t0=8.0):
    """Four-way stack: left-turn slips close in, right-turn flyovers sweeping through the centre."""
    hosts = [EB, NB, WB, SB]
    for k in range(4):
        a, b, d = hosts[k], hosts[(k + 1) % 4], hosts[(k + 3) % 4]
        # slip a -> b (left turn)
        P = [(-Ls - 140, t0), (-Ls, off), (-off, off), (-off, Ls), (-t0, Ls + 140)]
        pts = _rot_path([tuple(np.array(q) + c) for q in P], k, c)
        add(Road(f'HJs{k}', fillet(pts, [400, Rs, 400]), 'ramp', group, rank=2, src=_host(roads, a, pts[0]), dst=_host(roads, b, pts[-1]),
                 notes=f'stack left-turn slip {a}->{b}'))
        # flyover a -> d (right turn): alongside a, climb, then sweep right across the centre
        # swing out to y=a, then a big right-hand curve that passes 6 m beside the centre, so opposite
        # flyovers run side by side through the middle and the other pair crosses them there
        R = 300.0; q0 = R - (R - 6.0) / math.sqrt(2)
        P = [(-Lf - 140, t0), (-Lf, off), (-660, off), (-470, q0), (q0, q0), (q0, -470), (off, -660), (off, -Lf), (t0, -Lf - 140)]
        pts = _rot_path([tuple(np.array(q) + c) for q in P], k, c)
        add(Road(f'HJf{k}', fillet(pts, [400, 260, 260, R, 260, 260, 400]), 'ramp', group, rank=3 + (k % 2), src=_host(roads, a, pts[0]),
                 dst=_host(roads, d, pts[-1]), z=dict(keys=[(0, 0), (1, 0)], grade=0.055),
                 notes=f'stack right-turn flyover {a}->{d}'))
