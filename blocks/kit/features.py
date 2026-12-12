"""The superhighway (3 + 3 lanes) from the south end of M2, with:
- an underground Y tunnel (cut-and-cover under the plain) where a branch, W2, splits off to the north-west,
- an at-grade U-turn slot in a widened median,
- a U-turn over the road (a ramp climbs, turns over both carriageways and comes down the other side),
- a U-turn under the road (a ramp drops, turns under both carriageways and comes up the other side)."""
import math, numpy as np
from geom import Path, fillet, join
import net

Y0 = -2600.0                    # the straight part of the superhighway runs along y = Y0, west to east
X_W, X_CURVE = -2470.0, 1100.0  # west end; the curve north towards M2 starts here
D3, D2 = net.MEDIAN / 2 + 1.0 + 1.5 * net.LANE, net.D_CW      # carriageway offsets for 3 and 2 lanes
BULGE = 18.0                    # extra half-median at the U-turn slot
XS1 = -880.0                    # U-turn slot: the median starts to widen here
XC1 = XS1 + 250.0; XC2 = XC1 + 40.0; XE2 = XC2 + 250.0; RU = 15.0
X_OU, R_OU = 200.0, D3 + 15.5   # U-turn over the road
X_UU, R_UU = 540.0, 45.0        # U-turn under the road
X_SPLIT = -1380.0               # underground Y: the branch leaves / joins here

def ss(u): u = np.clip(u, 0, 1); return u * u * (3 - 2 * u)

def world(x, y): return np.stack([np.asarray(x, float), Y0 + np.asarray(y, float)], 1)

def bulge(x):
    return BULGE * (ss((x - XS1) / 150) - ss((x - (XE2 - 150)) / 150))

def superhighway(ROADS, add):
    Road = net.Road
    path = fillet([(X_W, Y0), (1700.0, Y0), (1700.0, -1300.0)], [600.0])
    L = path.L; s_drop = L - 450.0
    x_of = lambda s: s + X_W                     # valid on the straight part
    def dfun(s):
        u = ss((s - s_drop) / 200.0)
        return D3 + (D2 - D3) * u + np.where(s < X_CURVE - X_W, bulge(x_of(s)), 0.0)
    d = dfun(path.s)
    fwd = Path(path.p + path.n * d[:, None]).resample(1.0)
    rev = Path((path.p - path.n * d[:, None])[::-1]).resample(1.0)
    sx = lambda x: x - X_W
    zk = [(0, 0.0), (sx(-2250), 0.0), (sx(-1850), -12.0), (sx(-1280), -12.0), (sx(-920), 0.0), (L, 0.0)]
    zr = [(L - s, v) for s, v in zk][::-1]
    pdrop = path.at(s_drop)[0]
    sF = fwd.project(pdrop + path.n[np.searchsorted(path.s, s_drop)] * D3)[0]
    sR = rev.project(pdrop - path.n[np.searchsorted(path.s, s_drop)] * D3)[0]
    m2f, m2r = ROADS['M2F'], ROADS['M2R']
    add(Road('SHF', fwd, 'c3', 'superhighway', z=dict(keys=zk), corridor='SH', side='F', dst=('M2F', 0.0),
             xs_sched=[(0, 'c3'), (sF, 'c2', 200.0)], notes='superhighway northbound: 3 lanes, drops to 2 before M2'))
    add(Road('SHR', rev, 'c2', 'superhighway', z=dict(keys=zr), corridor='SH', side='R', src=('M2R', float(m2r.path.L)),
             xs_sched=[(0, 'c2'), (sR - 200.0, 'c3', 200.0)], notes='superhighway southbound: gains a third lane after M2'))
    ROADS['SHF'].xs = 'c3'; ROADS['SHR'].xs = 'c3'

    # ---------------------------------------------------------------- underground Y: branch W2 to the north-west
    pW2 = fillet([(-1930.0, -2540.0), (-2180.0, -2450.0), (-2360.0, -2260.0), (-2480.0, -2050.0)], [350, 350])
    fw = pW2.offset(D2); rw = pW2.offset(-D2).reversed()
    shr, shf = ROADS['SHR'].path, ROADS['SHF'].path
    s0 = shr.project(world([X_SPLIT], [-D3])[0])[0]; p0, t0 = shr.at(s0); n0 = np.array([-t0[1], t0[0]])
    lead = [p0 + n0 * 5.0, p0 + n0 * 15.5 + t0 * 140, p0 + n0 * 15.5 + t0 * 270]
    pF = fillet([tuple(q) for q in lead] + [tuple(fw.p[0] - fw.t[0] * 100), tuple(fw.p[0])], [400, 250, 250])
    add(Road('W2F', join(pF, fw), 'c2', 'superhighway', rank=2, src=('SHR', float(s0)), below=('SHF', 'SHR'), corridor='W2', side='F',
             notes='branch W2 outbound: leaves the superhighway underground and passes 6.5 m under it'))
    s1 = shf.project(world([X_SPLIT - 230], [D3])[0])[0]; p1, t1 = shf.at(s1); n1 = np.array([-t1[1], t1[0]])
    tail = [p1 - t1 * 150 + n1 * 10.5, p1 + n1 * 5.0]
    pR = fillet([tuple(rw.p[-1]), tuple(rw.p[-1] + rw.t[-1] * 60)] + [tuple(q) for q in tail], [200, 300])
    add(Road('W2R', join(rw, pR), 'c2', 'superhighway', rank=1, dst=('SHF', float(s1)), corridor='W2', side='R',
             notes='branch W2 inbound: joins the superhighway underground'))

    # ---------------------------------------------------------------- at-grade U-turn slot in the wide median
    def pts_of(parts): return Path(np.concatenate(parts)).resample(1.0)
    k = 260
    xa = np.linspace(XS1 - 60, XC1, k); ya = 4.25 + (RU - 4.25) * ss((xa - XS1) / (XC1 - XS1 - 20))
    th = np.linspace(0, math.pi, 120)[1:-1]
    arc = np.stack([XC1 + RU * np.sin(th), RU * np.cos(th)], 1)
    xb = np.linspace(XC1, XS1 - 60, k); yb = -(4.25 + (RU - 4.25) * ss((xb - XS1) / (XC1 - XS1 - 20)))
    P = pts_of([world(xa, ya), world(arc[:, 0], arc[:, 1]), world(xb, yb)])
    add(Road('UT1', P, 'ramp', 'uturn_slot', rank=1, src=host(ROADS, 'SHF', P.p[0]), dst=host(ROADS, 'SHR', P.p[-1]),
             notes='U-turn slot: northbound to southbound through the median'))
    xa = np.linspace(XE2 + 60, XC2, k); ya = -(4.25 + (RU - 4.25) * ss((XE2 - xa) / (XE2 - XC2 - 20)))
    arc = np.stack([XC2 - RU * np.sin(th), -RU * np.cos(th)], 1)
    xb = np.linspace(XC2, XE2 + 60, k); yb = 4.25 + (RU - 4.25) * ss((XE2 - xb) / (XE2 - XC2 - 20))
    P = pts_of([world(xa, ya), world(arc[:, 0], arc[:, 1]), world(xb, yb)])
    add(Road('UT2', P, 'ramp', 'uturn_slot', rank=1, src=host(ROADS, 'SHR', P.p[0]), dst=host(ROADS, 'SHF', P.p[-1]),
             notes='U-turn slot: southbound to northbound through the median'))

    # ---------------------------------------------------------------- U-turn over the road (northbound -> southbound)
    xa0 = X_OU - 520
    xa = np.linspace(xa0, X_OU, 520); ya = (D3 + 8) + (R_OU - D3 - 8) * ss((xa - xa0) / 140)
    th = np.linspace(0, math.pi, 160)[1:-1]
    arc = np.stack([X_OU + R_OU * np.sin(th), R_OU * np.cos(th)], 1)
    P = pts_of([world(xa, ya), world(arc[:, 0], arc[:, 1]), world(xa[::-1], -ya[::-1])])
    add(Road('OU', P, 'ramp', 'uturn_overpass', rank=2, src=host(ROADS, 'SHF', P.p[0]), dst=host(ROADS, 'SHR', P.p[-1]),
             z=dict(keys=[(0, 0), (1, 0)], grade=0.06), notes='U-turn over the road: climbs beside it, turns over both carriageways, comes down the other side'))

    # ---------------------------------------------------------------- U-turn under the road (southbound -> northbound)
    xb0 = X_UU + 560
    xa = np.linspace(xb0, X_UU, 560); ya = -((D3 + 8) + (R_UU - D3 - 8) * ss((xb0 - xa) / 200))
    th = np.linspace(0, math.pi, 200)[1:-1]
    arc = np.stack([X_UU - R_UU * np.sin(th), -R_UU * np.cos(th)], 1)
    P = pts_of([world(xa, ya), world(arc[:, 0], arc[:, 1]), world(xa[::-1], -ya[::-1])])
    add(Road('UU', P, 'ramp', 'uturn_underpass', rank=2, src=host(ROADS, 'SHR', P.p[0]), dst=host(ROADS, 'SHF', P.p[-1]),
             below=('SHF', 'SHR'), z=dict(keys=[(0, 0), (1, 0)], grade=0.06),
             notes='U-turn under the road: drops beside it, turns under both carriageways, comes up the other side'))

def host(ROADS, rid, pt):
    s, _ = ROADS[rid].path.project(np.asarray(pt, float)); return (rid, float(s))


# ==================================================================================================== crossroads and railway
# Four crossroads on a town spine (y = SPINE_Y), with 1, 2, 3 and 4 lanes each way. Each one is a plain 4-way junction:
# a paved box with rounded kerb corners, zebra crossings, stop lines and traffic lights. The spine gains a lane each
# way between them. A double-track railway runs north-south at x = RAIL_X: the spine crosses OVER it on a bridge, and
# further south the railway crosses OVER the cabro road and the village road on a viaduct.
SPINE_Y = 1750.0
CROSS = [dict(k=1, x=-900.0, xs='tw2t'), dict(k=2, x=-1350.0, xs='tw4'), dict(k=3, x=-1850.0, xs='tw6'), dict(k=4, x=-2330.0, xs='tw8')]
R_KERB = 10.0
RAIL_X = -1600.0
BULBS = []          # (road id, at_end) for turning circles at dead ends

def crossroads_and_rail(ROADS, add):
    Road = net.Road
    for c in CROSS:
        c['hw'] = net.half_width(c['xs'])[0]; c['E'] = c['hw'] + R_KERB; c['c'] = np.array([c['x'], SPINE_Y])
    # railway first: it is solved before the spine link that bridges it, after the roads it bridges
    rail = fillet([(RAIL_X, 3110.0), (RAIL_X, -700.0), (-2540.0, -1350.0)], [900.0])
    add(Road('RL', rail, 'rail', 'railway', rank=2, z=dict(keys=[(0, 0.0), (1, 0.0)], grade=0.02),
             notes='double-track railway: at grade under the town bridge, on a viaduct over the cabro road and the village road'))
    def straight(a, b): return Path(np.stack([np.linspace(a[0], b[0], 200), np.linspace(a[1], b[1], 200)], 1)).resample(1.0)
    c1, c2, c3, c4 = CROSS
    y = SPINE_Y
    add(Road('X1E', straight((c1['x'] + c1['E'], y), (-470.0, y)), 'tw2t', 'crossroads', notes='town road, 1 lane each way'))
    BULBS.append(('X1E', True))
    links = [('L12', c1, c2), ('L23', c2, c3), ('L34', c3, c4)]
    for rid, a, b in links:
        p = straight((a['x'] - a['E'], y), (b['x'] + b['E'], y))
        mid = p.L / 2 - 60
        r = add(Road(rid, p, b['xs'], 'crossroads', xs_sched=[(0, a['xs']), (mid, b['xs'], 120.0)],
                     notes=f"town road: {a['k']} lane(s) each way, widening to {b['k']}"))
        if rid == 'L23':      # this one bridges the railway
            r.rank = 3; r.z = dict(keys=[(0, 0.0), (p.L, 0.0)]); r.base_keys = True
    add(Road('X4W', straight((c4['x'] - c4['E'], y), (-2548.0, y)), 'tw8', 'crossroads', notes='town road, 4 lanes each way'))
    # north and south arms follow the ground, starting level with the junction
    hostE = {1: ('X1E', 0.0), 2: ('L12', None), 3: ('L23', None), 4: ('L34', None)}
    for c in CROSS:
        hid, hs = hostE[c['k']]; H = ROADS[hid]; hs = H.path.L if hs is None else hs
        rk = H.rank + 1
        pN = straight((c['x'], y + c['E']), (c['x'], 3100.0))
        add(Road(f"X{c['k']}N", pN, c['xs'], 'crossroads', follow=True, rank=rk, src=(hid, float(hs)), notes='town road north'))
        if c['k'] == 1:
            B = ROADS['B']; pe, te = B.path.at(B.path.L)
            pS = fillet([(c['x'], y - c['E']), (c['x'], 1460.0), tuple(pe + te * 70), tuple(pe)], [120, 60])
            add(Road('X1S', pS, 'tw2t', 'crossroads', follow=True, rank=rk, src=(hid, float(hs)), dst=('B', float(B.path.L)),
                     notes='town road south, joins the end of road B'))
        else:
            pS = straight((c['x'], y - c['E']), (c['x'], 1330.0))
            add(Road(f"X{c['k']}S", pS, c['xs'], 'crossroads', follow=True, rank=rk, src=(hid, float(hs)), notes='town road south, ends in a turning circle'))
            BULBS.append((f"X{c['k']}S", True))


# ==================================================================================================== split-level and deep cut on M1
# After the cloverleaf M1 bends south along x = SOUTH_X. First it climbs a hillside as a split-level dual carriageway:
# the uphill (east) carriageway rises, the downhill one drops, and a concrete retaining wall with a parapet on top
# separates them. Further south it cuts through a ridge in a deep walled cutting: retaining walls on both sides.
SOUTH_X = 2900.0
SPLIT_Y = (-1250.0, -700.0)      # split-level stretch (full height difference between these)
SPLIT_DZ = 3.0                   # each carriageway +/- this: 6 m between them
SUNK_Y = (-2300.0, -1650.0)      # deep walled cutting through the ridge
RIDGE_Y, RIDGE_H = -1975.0, 14.0

def landforms(X, Y):
    """extra ground for both variants: a hillside rising to the east across the split-level, a ridge across the cutting"""
    wy = np.clip((Y - (SPLIT_Y[0] - 250)) / 200, 0, 1) * np.clip(((SPLIT_Y[1] + 250) - Y) / 200, 0, 1)
    side = 10.0 * np.tanh((X - SOUTH_X) / 40.0) * wy * np.clip(1 - (np.abs(X - SOUTH_X) - 60) / 120, 0, 1)
    ridge = RIDGE_H * np.exp(-((Y - RIDGE_Y) / 300.0) ** 2) * np.clip(1 - np.abs(X - SOUTH_X) / 600, 0, 1) ** 0.5
    return side + ridge

def in_sunk(p): return (p[:, 1] > SUNK_Y[0]) & (p[:, 1] < SUNK_Y[1]) & (np.abs(p[:, 0] - SOUTH_X) < 40)

def m1_south_profiles(ROADS):
    """z keys for M1F (east carriageway going south: uphill side) and M1R (west, going north: downhill side)"""
    for rid, sgn in (('M1F', +1), ('M1R', -1)):
        r = ROADS[rid]; P = r.path
        sa = P.project(np.array([SOUTH_X, SPLIT_Y[1] + 220]))[0]; sb = P.project(np.array([SOUTH_X, SPLIT_Y[1]]))[0]
        sc_ = P.project(np.array([SOUTH_X, SPLIT_Y[0]]))[0]; sd = P.project(np.array([SOUTH_X, SPLIT_Y[0] - 220]))[0]
        ks = sorted([sa, sb, sc_, sd])
        r.z = dict(keys=[(0, 0.0), (ks[0], 0.0), (ks[1], sgn * SPLIT_DZ), (ks[2], sgn * SPLIT_DZ), (ks[3], 0.0), (P.L, 0.0)])
