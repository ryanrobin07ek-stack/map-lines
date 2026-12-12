"""Far east district: motorway M7 (north-south at x = 7600) with six more interchange types, and a parclo on M5.
North to south along M7:
- Roundabout flyover: M7 passes over a roundabout on local road R10.
- Directional T: M3 ends on M7; both right turns are flyovers that cross each other (3 levels).
- Diamond: M7 over local road R11, four short ramps ending at T-junctions.
- Three-level roundabout: R9 over the roundabout, the roundabout at ground level, M7 below it in a cutting.
- Single-point urban interchange (SPUI): M7 over town road R12; every turn meets at one signalled junction under the bridge.
- Dumbbell: M7 over local road R13, a small roundabout at each end of the bridge.
On M5, south of the diverging diamond: a partial cloverleaf (parclo A4) with local road R14 over M5.
Left-hand traffic: roundabouts run clockwise, right turns are the hard ones."""
import math, numpy as np
from geom import Path, fillet
import net
from net import Road, D_CW

X7 = 7600.0
NORTH, SOUTH = 3110.0, -3390.0
RF = np.array([X7, 2600.0])       # roundabout flyover
DT = np.array([X7, 1500.0])       # directional T
DM = np.array([X7, 350.0])        # diamond
TL = np.array([X7, -800.0])       # three-level roundabout (on R9)
SP = np.array([X7, -1900.0])      # SPUI
DB = np.array([X7, -2850.0])      # dumbbell
PC = np.array([3900.0, -1850.0])  # parclo on M5
WEST_END, EAST_EDGE = 6300.0, 8690.0
M3_END = X7 - 330.0               # M3 stops here and turns into the directional T's ramps
R_RF, R_TL, R_DB, DB_DX = 60.0, 110.0, 20.0, 65.0
RINGS = []          # (ring id, centre, radius, group): roundabouts other than the village one
SPUI_IDS = []

def _host(R, rid, pt):
    s, _ = R[rid].path.project(np.asarray(pt, float)); return (rid, float(s))

def u(a): a = math.radians(a); return np.array([math.cos(a), math.sin(a)])

def into(c, Rr, a, f1=80.0, f2=32.0):
    """approach points: radially into a ring, ending 1.8 m outside its centre line (inside its pavement)"""
    return [tuple(c + u(a) * (Rr + f1)), tuple(c + u(a) * (Rr + f2)), tuple(c + u(a) * (Rr + 1.8))]

def outof(c, Rr, a, f1=80.0, f2=32.0):
    return into(c, Rr, a, f1, f2)[::-1]

def straight(a, b): return Path(np.stack([np.linspace(a[0], b[0], 400), np.linspace(a[1], b[1], 400)], 1)).resample(1.0)

# M7 slip-road ends: southbound (M7F) is the east carriageway, northbound (M7R) the west one
def div(cw, y): return [(X7 + 14, y), (X7 + 21.5, y - 120)] if cw == 'F' else [(X7 - 14, y), (X7 - 21.5, y + 120)]
def mrg(cw, y): return [(X7 + 21.5, y + 120), (X7 + 14, y)] if cw == 'F' else [(X7 - 21.5, y - 120), (X7 - 14, y)]

def ring(add, rid, c, Rr, group):
    ang = np.linspace(0, -2 * math.pi, max(181, int(2 * math.pi * Rr)))
    p = Path(np.stack([c[0] + Rr * np.cos(ang), c[1] + Rr * np.sin(ang)], 1)).resample(1.0)
    add(Road(rid, p, 'circ', group, rank=0, notes='roundabout, clockwise'))
    RINGS.append((rid, np.asarray(c, float), Rr, group))

def pair(R, a, b, host):
    """an off-ramp ending and an on-ramp starting at the same T: they meet on the level"""
    for x, y in ((a, b), (b, a), (a, host), (host, a), (b, host), (host, b)): R[x].at_grade = R[x].at_grade | {y}

def ramp(R, add, rid, pts, group, src, dst, notes, radii=150.0, rank=1, **kw):
    r = add(Road(rid, fillet(pts, radii), 'ramp', group, rank=rank, src=src, dst=dst, notes=notes, **kw))
    return r

def build(R, add):
    import features as FE
    # ------------------------------------------------------------------ M7, humped over the local roads, dipped at the 3-level
    pM7 = straight((X7, NORTH), (X7, SOUTH))
    sy = lambda y: NORTH - y
    keys = [(0, 0.0)]
    for c, lo, hi, z in ((RF, R_RF + 20, R_RF + 220, 6.6), (DM, 30, 250, 6.6), (TL, 130, 340, -6.6), (SP, 60, 280, 6.6), (DB, 30, 250, 6.6)):
        y0 = c[1]; keys += [(sy(y0 + hi), 0.0), (sy(y0 + lo), z), (sy(y0 - lo), z), (sy(y0 - hi), 0.0)]
    keys.append((pM7.L, 0.0))
    f, r = net.corridor('M7', pM7, 'far_east', zkeys=sorted(keys))
    f.base_keys = True; r.base_keys = True
    f.open_cut = True; r.open_cut = True          # under the three-level roundabout: a cutting, the ring on bridges
    roundabout_flyover(R, add, FE)
    directional_t(R, add)
    diamond(R, add, FE)
    three_level(R, add)
    spui(R, add, FE)
    dumbbell(R, add, FE)
    parclo(R, add, FE)

# ================================================================================================ roundabout flyover
def roundabout_flyover(R, add, FE):
    c = RF; g = 'roundabout_flyover'; y0 = c[1]
    ring(add, 'RFR', c, R_RF, g)
    a = add(Road('R10W', straight((WEST_END, y0), tuple(c + u(180) * (R_RF + 1.8))), 'tw2', g, dst=_host(R, 'RFR', c + u(180) * R_RF),
                 notes='local road R10 into the roundabout under M7'))
    add(Road('R10E', straight(tuple(c + u(0) * (R_RF + 1.8)), (EAST_EDGE, y0)), 'tw2', g, src=_host(R, 'RFR', c + u(0) * R_RF),
             notes='local road R10 east of the roundabout'))
    FE.BULBS.append(('R10W', False))
    ramp(R, add, 'RFa', div('F', y0 + 400) + into(c, R_RF, 55), g, _host(R, 'M7F', div('F', y0 + 400)[0]), _host(R, 'RFR', c + u(55) * R_RF),
         'off-ramp from M7 southbound down to the roundabout', radii=[150, 90, 40])
    ramp(R, add, 'RFb', outof(c, R_RF, 305) + mrg('F', y0 - 400), g, _host(R, 'RFR', c + u(305) * R_RF), _host(R, 'M7F', mrg('F', y0 - 400)[-1]),
         'on-ramp from the roundabout up to M7 southbound', radii=[40, 90, 150])
    ramp(R, add, 'RFc', div('R', y0 - 400) + into(c, R_RF, 235), g, _host(R, 'M7R', div('R', y0 - 400)[0]), _host(R, 'RFR', c + u(235) * R_RF),
         'off-ramp from M7 northbound down to the roundabout', radii=[150, 90, 40])
    ramp(R, add, 'RFd', outof(c, R_RF, 125) + mrg('R', y0 + 400), g, _host(R, 'RFR', c + u(125) * R_RF), _host(R, 'M7R', mrg('R', y0 + 400)[-1]),
         'on-ramp from the roundabout up to M7 northbound', radii=[40, 90, 150])

# ================================================================================================ directional T
def directional_t(R, add):
    g = 'directional_t'; x0, y0 = DT
    E = M3_END
    # right turn M3 eastbound -> M7 southbound: carries straight on over M7, swings south on the east side (level 1)
    pts = [(E, y0 + D_CW), (E + 130, y0 + D_CW + 4), (x0 + 90, y0 + 30), (x0 + 90, y0 - 250), (x0 + 21.5, y0 - 400), (x0 + 14, y0 - 520)]
    add(Road('DTa', fillet(pts, [300, 200, 250, 300]), 'ramp', g, rank=2, src=('M3F', float(R['M3F'].path.L)),
             dst=_host(R, 'M7F', pts[-1]), z=dict(keys=[(0, 0), (1, 0)], grade=0.055),
             notes='directional T flyover: M3 eastbound to M7 southbound'))
    # right turn M7 southbound -> M3 westbound: leaves on the left, crosses the other flyover and M7 (level 2)
    pts = [(x0 + 14, y0 + 520), (x0 + 21.5, y0 + 400), (x0 + 170, y0 + 200), (x0 + 170, y0 - 50), (x0 - 150, y0 - 50), (E, y0 - D_CW)]
    add(Road('DTb', fillet(pts, [200, 200, 200, 150]), 'ramp', g, rank=3, src=_host(R, 'M7F', pts[0]),
             dst=('M3R', 0.0), z=dict(keys=[(0, 0), (1, 0)], grade=0.055),
             notes='directional T flyover: M7 southbound to M3 westbound'))
    # left turns: slips at ground level
    pts = [(E - 450, y0 + D_CW + 8), (E - 320, y0 + D_CW + 15.5), (x0 - 300, y0 + 60), (x0 - 21.5, y0 + 400), (x0 - 14, y0 + 520)]
    ramp(R, add, 'DTc', pts, g, _host(R, 'M3F', pts[0]), _host(R, 'M7R', pts[-1]), 'directional T slip: M3 eastbound to M7 northbound',
         radii=[200, 300, 200])
    pts = [(x0 - 14, y0 - 450), (x0 - 21.5, y0 - 330), (x0 - 120, y0 - 130), (x0 - 300, y0 - 90), (E - 320, y0 - D_CW - 15.5), (E - 450, y0 - D_CW - 8)]
    ramp(R, add, 'DTd', pts, g, _host(R, 'M7R', pts[0]), _host(R, 'M3R', pts[-1]), 'directional T slip: M7 northbound to M3 westbound',
         radii=[200, 150, 250, 200])

# ================================================================================================ diamond
def diamond(R, add, FE):
    g = 'diamond'; x0, y0 = DM; T = 110.0
    add(Road('R11', straight((WEST_END, y0), (EAST_EDGE, y0)), 'tw2', g, notes='local road R11 under M7 (diamond)'))
    FE.BULBS.append(('R11', False))
    ed = net.half_width('tw2')[0] - 2.0
    r = ramp(R, add, 'DMa', div('F', y0 + 450) + [(x0 + T, y0 + 130), (x0 + T, y0 + ed)], g, _host(R, 'M7F', div('F', y0 + 450)[0]),
             _host(R, 'R11', (x0 + T, y0)), 'diamond off-ramp: M7 southbound to R11', radii=[150, 120]); r.tee_end = True
    r = ramp(R, add, 'DMb', [(x0 + T, y0 - ed), (x0 + T, y0 - 130)] + mrg('F', y0 - 450), g, _host(R, 'R11', (x0 + T, y0)),
             _host(R, 'M7F', mrg('F', y0 - 450)[-1]), 'diamond on-ramp: R11 to M7 southbound', radii=[120, 150]); r.tee = True
    r = ramp(R, add, 'DMc', div('R', y0 - 450) + [(x0 - T, y0 - 130), (x0 - T, y0 - ed)], g, _host(R, 'M7R', div('R', y0 - 450)[0]),
             _host(R, 'R11', (x0 - T, y0)), 'diamond off-ramp: M7 northbound to R11', radii=[150, 120]); r.tee_end = True
    r = ramp(R, add, 'DMd', [(x0 - T, y0 + ed), (x0 - T, y0 + 130)] + mrg('R', y0 + 450), g, _host(R, 'R11', (x0 - T, y0)),
             _host(R, 'M7R', mrg('R', y0 + 450)[-1]), 'diamond on-ramp: R11 to M7 northbound', radii=[120, 150]); r.tee = True
    pair(R, 'DMa', 'DMb', 'R11'); pair(R, 'DMc', 'DMd', 'R11')

# ================================================================================================ three-level roundabout
def three_level(R, add):
    g = 'three_level_roundabout'; c = TL; x0, y0 = c; Rr = R_TL
    ring(add, 'TLR', c, Rr, g)
    yE, yW = y0 + D_CW, y0 - D_CW            # R9 eastbound keeps to the north side, westbound to the south
    spec = [  # id, entering?, angle, the road it leaves / joins, end points beside that road, notes
        ('TLa', True, 70, 'M7F', div('F', y0 + 560), 'M7 southbound'),
        ('TLb', False, 290, 'M7F', mrg('F', y0 - 560), 'M7 southbound'),
        ('TLc', True, 250, 'M7R', div('R', y0 - 560), 'M7 northbound'),
        ('TLd', False, 110, 'M7R', mrg('R', y0 + 560), 'M7 northbound'),
        ('TLe', True, 160, 'R9E', [(x0 - 560, yE + 8), (x0 - 440, yE + 15.5)], 'R9 eastbound'),
        ('TLf', False, 20, 'R9E', [(x0 + 440, yE + 15.5), (x0 + 560, yE + 8)], 'R9 eastbound'),
        ('TLg', True, 340, 'R9W', [(x0 + 560, yW - 8), (x0 + 440, yW - 15.5)], 'R9 westbound'),
        ('TLh', False, 200, 'R9W', [(x0 - 440, yW - 15.5), (x0 - 560, yW - 8)], 'R9 westbound'),
    ]
    for rid, entering, a, host, ends, nm in spec:
        if entering:
            pts = ends + into(c, Rr, a, 90, 35)
            ramp(R, add, rid, pts, g, _host(R, host, ends[0]), _host(R, 'TLR', c + u(a) * Rr), f'off-ramp from {nm} to the roundabout',
                 radii=[150, 120, 40])
        else:
            pts = outof(c, Rr, a, 90, 35) + ends
            ramp(R, add, rid, pts, g, _host(R, 'TLR', c + u(a) * Rr), _host(R, host, ends[-1]), f'on-ramp from the roundabout to {nm}',
                 radii=[40, 120, 150])

# ================================================================================================ SPUI
def spui(R, add, FE):
    g = 'spui'; x0, y0 = SP; Q = 60.0           # ramp arms meet the junction 60 m either side of M7
    add(Road('R12', straight((WEST_END, y0), (EAST_EDGE, y0)), 'tw4', g, notes='town road R12 under M7 (single-point interchange)'))
    FE.BULBS.append(('R12', False))
    o, i_ = 5.25, 1.75                          # lane centres: outer (nearside) and inner
    xa, xc = x0 + Q, x0 - Q
    def road(rid, pts, src, dst, notes, radii):
        r = add(Road(rid, fillet(pts, radii), 'ramp', g, rank=1, src=src, dst=dst, below=('M7F', 'M7R'), notes=notes)); SPUI_IDS.append(rid); return r
    # off-ramps down to the junction, then each splits into a left slip and a right turn through the middle
    pa = div('F', y0 + 450) + [(xa, y0 + 150), (xa, y0 + Q)]
    road('SPa', pa, _host(R, 'M7F', pa[0]), None, 'SPUI off-ramp from M7 southbound', [150, 120])
    road('SPa1', [(xa, y0 + Q), (xa, y0 + o), (xa + 110, y0 + o)], ('SPa', None), _host(R, 'R12', (xa + 110, y0)), 'SPUI: left turn to R12 eastbound', [30])
    road('SPa2', [(xa, y0 + Q), (xa, y0 - i_), (x0 - 100, y0 - i_)], ('SPa', None), _host(R, 'R12', (x0 - 100, y0)), 'SPUI: right turn to R12 westbound', [55])
    pc = div('R', y0 - 450) + [(xc, y0 - 150), (xc, y0 - Q)]
    road('SPc', pc, _host(R, 'M7R', pc[0]), None, 'SPUI off-ramp from M7 northbound', [150, 120])
    road('SPc1', [(xc, y0 - Q), (xc, y0 - o), (xc - 110, y0 - o)], ('SPc', None), _host(R, 'R12', (xc - 110, y0)), 'SPUI: left turn to R12 westbound', [30])
    road('SPc2', [(xc, y0 - Q), (xc, y0 + i_), (x0 + 100, y0 + i_)], ('SPc', None), _host(R, 'R12', (x0 + 100, y0)), 'SPUI: right turn to R12 eastbound', [55])
    # on-ramps: a left slip and a right turn through the middle merge, then climb to M7
    pb = [(xa, y0 - Q), (xa, y0 - 150)] + mrg('F', y0 - 450)
    road('SPb', pb, None, _host(R, 'M7F', pb[-1]), 'SPUI on-ramp to M7 southbound', [120, 150])
    road('SPb1', [(xa + 110, y0 - o), (xa, y0 - o), (xa, y0 - Q)], _host(R, 'R12', (xa + 110, y0)), ('SPb', 0.0), 'SPUI: left turn from R12 westbound', [30])
    road('SPb2', [(x0 - 100, y0 + i_), (xa, y0 + i_), (xa, y0 - Q)], _host(R, 'R12', (x0 - 100, y0)), ('SPb', 0.0), 'SPUI: right turn from R12 eastbound', [55])
    pd = [(xc, y0 + Q), (xc, y0 + 150)] + mrg('R', y0 + 450)
    road('SPd', pd, None, _host(R, 'M7R', pd[-1]), 'SPUI on-ramp to M7 northbound', [120, 150])
    road('SPd1', [(xc - 110, y0 + o), (xc, y0 + o), (xc, y0 + Q)], _host(R, 'R12', (xc - 110, y0)), ('SPd', 0.0), 'SPUI: left turn from R12 eastbound', [30])
    road('SPd2', [(x0 + 100, y0 - i_), (xc, y0 - i_), (xc, y0 + Q)], _host(R, 'R12', (x0 + 100, y0)), ('SPd', 0.0), 'SPUI: right turn from R12 westbound', [55])
    # the off-ramps' split: branches start at the end of their ramp
    for k in ('SPa1', 'SPa2'): R[k].src = ('SPa', float(R['SPa'].path.L))
    for k in ('SPc1', 'SPc2'): R[k].src = ('SPc', float(R['SPc'].path.L))
    # everything in the junction box meets on the level
    box = set(SPUI_IDS) | {'R12'}
    for k in box: R[k].at_grade = R[k].at_grade | (box - {k})

# ================================================================================================ dumbbell
def dumbbell(R, add, FE):
    g = 'dumbbell'; x0, y0 = DB; Rr = R_DB
    cw, ce = np.array([x0 - DB_DX, y0]), np.array([x0 + DB_DX, y0])
    ring(add, 'DBW', cw, Rr, g); ring(add, 'DBE', ce, Rr, g)
    add(Road('R13w', straight((WEST_END, y0), tuple(cw + u(180) * (Rr + 1.8))), 'tw2', g, dst=_host(R, 'DBW', cw + u(180) * Rr),
             notes='local road R13 into the west roundabout'))
    FE.BULBS.append(('R13w', False))
    add(Road('R13c', straight(tuple(cw + u(0) * (Rr + 1.8)), tuple(ce + u(180) * (Rr + 1.8))), 'tw2', g,
             src=_host(R, 'DBW', cw + u(0) * Rr), dst=_host(R, 'DBE', ce + u(180) * Rr), notes='R13 between the two roundabouts, under M7'))
    add(Road('R13e', straight(tuple(ce + u(0) * (Rr + 1.8)), (EAST_EDGE, y0)), 'tw2', g, src=_host(R, 'DBE', ce + u(0) * Rr),
             notes='local road R13 east of the dumbbell'))
    ramp(R, add, 'DBa', div('F', y0 + 430) + into(ce, Rr, 100, 70, 26), g, _host(R, 'M7F', div('F', y0 + 430)[0]), _host(R, 'DBE', ce + u(100) * Rr),
         'dumbbell off-ramp: M7 southbound to the east roundabout', radii=[150, 90, 25])
    ramp(R, add, 'DBb', outof(ce, Rr, 260, 70, 26) + mrg('F', y0 - 430), g, _host(R, 'DBE', ce + u(260) * Rr), _host(R, 'M7F', mrg('F', y0 - 430)[-1]),
         'dumbbell on-ramp: east roundabout to M7 southbound', radii=[25, 90, 150])
    ramp(R, add, 'DBc', div('R', y0 - 430) + into(cw, Rr, 280, 70, 26), g, _host(R, 'M7R', div('R', y0 - 430)[0]), _host(R, 'DBW', cw + u(280) * Rr),
         'dumbbell off-ramp: M7 northbound to the west roundabout', radii=[150, 90, 25])
    ramp(R, add, 'DBd', outof(cw, Rr, 80, 70, 26) + mrg('R', y0 + 430), g, _host(R, 'DBW', cw + u(80) * Rr), _host(R, 'M7R', mrg('R', y0 + 430)[-1]),
         'dumbbell on-ramp: west roundabout to M7 northbound', radii=[25, 90, 150])

# ================================================================================================ parclo
def parclo(R, add, FE, Rl=55.0):
    """local road R14 crosses over M5 at 6.6 m. Two loops (the right turns onto M5) sit in opposite quadrants;
    the off-ramps end at T-junctions outside them; the left turns onto M5 are direct slips. Local frame: x east, y north;
    the south-west half is the north-east half turned 180 degrees."""
    g = 'parclo'; c = PC; x0, y0 = c
    xs = np.arange(3480.0, 4650.0, 1.0)
    p14 = Path(np.stack([xs, np.full_like(xs, y0)], 1)).resample(1.0)
    sx = lambda x: float(x - 3480.0)
    r14 = add(Road('R14', p14, 'tw2', g, z=dict(keys=[(0, 0), (sx(x0 - 300), 0), (sx(x0 - 70), 6.6), (sx(x0 + 70), 6.6), (sx(x0 + 300), 0), (p14.L, 0)]),
                   notes='local road R14 over M5 (partial cloverleaf)'))
    r14.base_keys = True
    FE.BULBS.append(('R14', False)); FE.BULBS.append(('R14', True))
    ed = net.half_width('tw2')[0] - 2.0
    for k, sg in ((0, 1), (1, -1)):
        W = lambda pts: [(x0 + sg * a, y0 + sg * b) for a, b in pts]
        SB, NB = ('M5F', 'M5R') if k == 0 else ('M5R', 'M5F')
        # the loop: leaves R14 on its left just past the bridge, turns 270 degrees, joins M5 under R14
        xc, yc = 6 + 15.5 + Rl, 1.75 + Rl
        lead = [(40.0, 1.75), (xc - 12, 1.75)]
        ang = np.linspace(-math.pi / 2, math.pi, 260)
        arc = [(xc + Rl * math.cos(q), yc + Rl * math.sin(q)) for q in ang]
        leg = [(21.5, yc - 10 * i) for i in range(1, 19)] + [(21.5 - 7.5 * (i / 12) ** 2, yc - 180 - 10 * i) for i in range(1, 13)]
        P = Path(np.array(W(lead + arc + leg))).resample(1.0)
        add(Road(f'PCl{k}', P, 'ramp', g, rank=1, src=_host(R, 'R14', P.p[0]), dst=_host(R, SB, P.p[-1]), below=('R14',),
                 notes='parclo loop: R14 %s to %s' % (('eastbound', 'M5 southbound') if k == 0 else ('westbound', 'M5 northbound'))))
        # off-ramp, outside the loop, to a T on R14
        pts = W([(14, 480), (21.5, 360), (190, 190), (190, ed)])
        r = ramp(R, add, f'PCo{k}', pts, g, _host(R, SB, pts[0]), _host(R, 'R14', pts[-1]),
                 'parclo off-ramp: %s to R14' % ('M5 southbound' if k == 0 else 'M5 northbound'), radii=[150, 120]); r.tee_end = True
        # direct left-turn on-ramp from the other side of R14
        pts = W([(190, -ed), (190, -150), (21.5, -360), (14, -480)])
        r = ramp(R, add, f'PCn{k}', pts, g, _host(R, 'R14', pts[0]), _host(R, SB, pts[-1]),
                 'parclo on-ramp: R14 to %s' % ('M5 southbound' if k == 0 else 'M5 northbound'), radii=[120, 150]); r.tee = True
        pair(R, f'PCo{k}', f'PCn{k}', 'R14')
