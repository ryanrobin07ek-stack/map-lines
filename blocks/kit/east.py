"""East district: motorway M5 (north-south) with three new interchange types.
- Turbine where M5 crosses M3 (four-way, all free-flowing; the crossing turns spiral round the centre).
- Diverging diamond (DDI) where local road R9 crosses M5: R9's two directions swap sides over the bridge,
  so turns towards the motorway never cross oncoming traffic; signals at the two crossovers.
- Trumpet where M5 ends at M1 (three-way: one 270 degree loop, one flyover wrapped round it, two direct ramps).
Left-hand traffic throughout."""
import math, numpy as np
from geom import Path, fillet, join, rot
import net
from net import Road, D_CW

TURBINE = np.array([3900.0, 1500.0])
DDI = np.array([3900.0, -800.0])
TRUMPET = np.array([2900.0, -2900.0])
M5_X = 3900.0

def ss(u): u = np.clip(u, 0, 1); return u * u * (3 - 2 * u)

def _host(R, rid, pt):
    s, _ = R[rid].path.project(np.asarray(pt, float)); return (rid, float(s))

def _place(pts, k, c):
    """local quadrant points -> world, rotated k * 90 degrees about c"""
    return [tuple(rot(np.array(p, float), 90 * k) + c) for p in pts]

def build(R, add):
    # ---------------------------------------------------------------- M5: from the north edge, south, then west to M1
    pM5 = fillet([(M5_X, 3110.0), (M5_X, TRUMPET[1]), (TRUMPET[0] + 200.0, TRUMPET[1])], [500.0])
    net.corridor('M5', pM5, 'east_motorways')
    turbine(R, add, TURBINE, 'M3F', 'M5R', 'M3R', 'M5F')
    ddi(R, add)
    trumpet(R, add)

# ==================================================================================================== turbine
def turbine(R, add, c, EB, NB, WB, SB, off=15.5, t0=8.0, Ls=380.0, Rs=95.0, Lf=620.0, a=280.0, b=150.0):
    hosts = [EB, NB, WB, SB]
    for k in range(4):
        h_a, h_b, h_d = hosts[k], hosts[(k + 1) % 4], hosts[(k + 3) % 4]
        # left turn: a slip close in, as at the stack
        P = [(-Ls - 140, t0), (-Ls, off), (-off, off), (-off, Ls), (-t0, Ls + 140)]
        pts = _place(P, k, c)
        add(Road(f'TBs{k}', fillet(pts, [400, Rs, 400]), 'ramp', 'turbine', rank=2, src=_host(R, h_a, pts[0]),
                 dst=_host(R, h_b, pts[-1]), notes=f'turbine left-turn slip {h_a}->{h_b}'))
        # right turn: leave on the left, swing out, cross the other motorway a = 280 m out, curve round the
        # centre and cross this motorway b = 150 m out, then join on the left. Rotated copies cross each road at
        # different points, so the four ramps spiral round the centre like turbine blades.
        P = [(-Lf - 140, t0), (-Lf, off), (-520, 60), (-300, 60), (-84, a), (b, a), (b, -0.6 * a), (off, -Lf), (t0, -Lf - 140)]
        pts = _place(P, k, c)
        add(Road(f'TBf{k}', fillet(pts, [250, 250, 200, 150, 110, 150, 300]), 'ramp', 'turbine', rank=3 + (k % 2),
                 src=_host(R, h_a, pts[0]), dst=_host(R, h_d, pts[-1]), z=dict(keys=[(0, 0), (1, 0)], grade=0.055),
                 notes=f'turbine right-turn ramp {h_a}->{h_d}'))

# ==================================================================================================== diverging diamond
def ddi(R, add):
    x0, y0 = DDI
    # R9: local road, 2 lanes each way, one-way carriageways 6 m either side of its centre line.
    # Eastbound normally keeps left (north side); between the crossovers it runs on the south side.
    import fareast as FA
    xs = np.arange(3100.0, FA.EAST_EDGE, 1.0)
    swap = ss((xs - (x0 - 165)) / 70) - ss((xs - (x0 + 95)) / 70)
    yE = y0 + D_CW * (1 - 2 * swap)
    pE = Path(np.stack([xs, yE], 1)).resample(1.0)
    pW = Path(np.stack([xs, 2 * y0 - yE], 1)[::-1]).resample(1.0)
    def keys(p):
        sx = lambda x: float(p.project(np.array([x, y0]))[0])
        xt = FA.TL[0]           # and over the three-level roundabout further east
        k = sorted([(sx(x0 - 430), 0.0), (sx(x0 - 70), 6.9), (sx(x0 + 70), 6.9), (sx(x0 + 430), 0.0),
                    (sx(xt - 340), 0.0), (sx(xt - 130), 6.6), (sx(xt + 130), 6.6), (sx(xt + 340), 0.0)])
        return [(0, 0.0)] + k + [(p.L, 0.0)]
    rE = add(Road('R9E', pE, 'c2', 'diverging_diamond', z=dict(keys=keys(pE)), notes='local road R9 eastbound (diverging diamond)'))
    rW = add(Road('R9W', pW, 'c2', 'diverging_diamond', z=dict(keys=keys(pW)), notes='local road R9 westbound (diverging diamond)'))
    rE.base_keys = True; rW.base_keys = True
    rE.at_grade = {'R9W'}; rW.at_grade = {'R9E'}              # they cross each other at signals, on the level
    import features as FE
    FE.BULBS.append(('R9W', True))
    # four diamond ramps; each meets R9 at a T on the carriageway that lets it turn without crossing traffic
    hw = net.half_width('c2')[1] - 2.0
    ramps = [
        ('DXne', 'M5F', 'R9W', [(x0 + 14, y0 + 450), (x0 + 21.5, y0 + 320), (x0 + 70, y0 + 120), (x0 + 70, y0 + D_CW + hw)], 'off-ramp from M5 southbound to R9 westbound'),
        ('DXse', 'R9E', 'M5F', [(x0 + 70, y0 - D_CW - hw), (x0 + 70, y0 - 120), (x0 + 21.5, y0 - 320), (x0 + 14, y0 - 450)], 'on-ramp from R9 eastbound to M5 southbound'),
        ('DXsw', 'M5R', 'R9E', [(x0 - 14, y0 - 450), (x0 - 21.5, y0 - 320), (x0 - 70, y0 - 120), (x0 - 70, y0 - D_CW - hw)], 'off-ramp from M5 northbound to R9 eastbound'),
        ('DXnw', 'R9W', 'M5R', [(x0 - 70, y0 + D_CW + hw), (x0 - 70, y0 + 120), (x0 - 21.5, y0 + 320), (x0 - 14, y0 + 450)], 'on-ramp from R9 westbound to M5 northbound'),
    ]
    for rid, src, dst, pts, notes in ramps:
        add(Road(rid, fillet(pts, [150, 100]), 'ramp', 'diverging_diamond', rank=1,
                 src=_host(R, src, pts[0]), dst=_host(R, dst, pts[-1]), notes=notes))

# ==================================================================================================== trumpet
def trumpet(R, add, Rl=55.0):
    """local frame: the through motorway runs along x (EB on the +y side), the stem comes from -y.
    World = local rotated +90 degrees about TRUMPET: EB = M1 northbound (M1R), WB = M1F, the stem = M5."""
    c = TRUMPET; D = D_CW
    def W(pts): return _place(pts, 1, c)
    EB, WB, IN, OUT = 'M1R', 'M1F', 'M5F', 'M5R'
    # flyover: the stem's inbound side climbs straight over the motorway, then wraps round outside the loop
    pts = W([(-D, -200), (-D, -120), (-20, 40), (-20, 230), (260, 250), (440, D + 15.5), (580, D + 8)])
    add(Road('TRf', fillet(pts, [80, 80, 120, 150, 150]), 'ramp', 'trumpet', rank=2, src=(IN, float(R[IN].path.L)),
             dst=_host(R, EB, pts[-1]), notes='trumpet flyover: M5 to M1 northbound, round the outside of the loop'))
    # loop: M1 northbound leaves on the left, turns 270 degrees to the left, crosses over the motorway into M5
    xc, yc = 20 + Rl, D + 15.5 + Rl
    lead = [(xc - 160, D + 8), (xc - 110, D + 9), (xc - 50, D + 13)]
    ang = np.linspace(-math.pi / 2, math.pi, 220)
    arc = [(xc + Rl * math.cos(q), yc + Rl * math.sin(q)) for q in ang]
    leg = [(20, yc - 10 * i) for i in range(1, 16)] + [(20 - 14 * ss(i / 20), -100 - 5 * i) for i in range(1, 21)]
    P = Path(np.array(W(lead + arc + leg))).resample(1.0)
    add(Road('TRl', P, 'ramp', 'trumpet', rank=1, src=_host(R, EB, P.p[0]), dst=(OUT, 0.0),
             notes='trumpet loop: M1 northbound to M5, 270 degrees then over the motorway'))
    # the two easy turns
    pts = W([(-D - 8, -420), (-D - 15.5, -300), (-45, -D - 15.5), (-300, -D - 15.5), (-440, -D - 8)])
    add(Road('TRd1', fillet(pts, [150, 45, 150]), 'ramp', 'trumpet', rank=1, src=_host(R, IN, pts[0]), dst=_host(R, WB, pts[-1]),
             notes='trumpet: M5 to M1 southbound'))
    pts = W([(440, -D - 8), (300, -D - 15.5), (45, -D - 15.5), (30, -280), (D + 8, -420)])
    add(Road('TRd2', fillet(pts, [150, 45, 150]), 'ramp', 'trumpet', rank=1, src=_host(R, WB, pts[0]), dst=_host(R, OUT, pts[-1]),
             notes='trumpet: M1 southbound to M5'))
