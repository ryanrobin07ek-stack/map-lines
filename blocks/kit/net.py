"""The road network: one connected map, left-hand traffic.
Every carriageway is its own Road (one-way, or two-way for the minor roads) with a plan path,
a cross-section schedule and an elevation spec. Dual carriageways come from a corridor centreline."""
import numpy as np, math
from geom import fillet, turtle, join, Path, rot

LANE = 3.5
# cross-sections ------------------------------------------------------------------------------
# one-way carriageways: offsets measured from the lane-block centre, + = left (nearside in LHT)
XS = {
    'c2':   dict(lanes=2, near_sh=2.5, off_sh=1.0, kind='oneway'),             # motorway carriageway
    'c3':   dict(lanes=3, near_sh=2.5, off_sh=1.0, kind='oneway'),             # superhighway carriageway
    'c4':   dict(lanes=4, near_sh=2.5, off_sh=1.0, kind='oneway'),
    'ramp': dict(lanes=1, near_sh=1.5, off_sh=1.0, kind='oneway', lane_w=4.0),
    'svc':  dict(lanes=1, near_sh=0.5, off_sh=0.5, kind='oneway'),             # service lane
    'circ': dict(lanes=2, near_sh=0.8, off_sh=0.8, kind='oneway'),             # roundabout circulating
    'tw2':  dict(lanes=2, near_sh=1.0, off_sh=1.0, kind='twoway'),             # normal two-lane road
    'cabro': dict(lanes=2, near_sh=0.4, off_sh=0.4, kind='twoway', lane_w=3.0, cabro=True),   # interlocking paving blocks
    'tw4':  dict(lanes=4, near_sh=0.5, off_sh=0.5, kind='twoway', town=True),     # town roads, 2 / 3 / 4 lanes each way
    'tw6':  dict(lanes=6, near_sh=0.5, off_sh=0.5, kind='twoway', town=True),
    'tw8':  dict(lanes=8, near_sh=0.5, off_sh=0.5, kind='twoway', town=True),
    'tw2t': dict(lanes=2, near_sh=0.5, off_sh=0.5, kind='twoway', town=True),     # 1 lane each way, town
    'tw4j': dict(lanes=4, near_sh=1.0, off_sh=1.0, kind='twoway'),             # a two-lane road widened to 2 lanes each way at a junction
    'rail': dict(lanes=2, near_sh=1.25, off_sh=1.25, kind='rail', lane_w=4.5),   # double-track railway, 4.5 m track centres
    'dirt': dict(lanes=2, near_sh=0.0, off_sh=0.0, kind='twoway', lane_w=2.6, dirt=True),
}
def half_width(xs):
    x = XS[xs]; lw = x.get('lane_w', LANE); w = x['lanes'] * lw
    return w / 2 + x['near_sh'], w / 2 + x['off_sh']   # left (nearside), right (offside)

MEDIAN = 3.0                    # dual carriageway central reserve, barrier in the middle
D_CW = MEDIAN / 2 + 1.0 + LANE  # corridor centre -> 2-lane carriageway centre = 6.0
SVC_OFF = D_CW + LANE + 2.5 + 2.0 + 0.5 + LANE / 2   # corridor centre -> service lane centre

class Road:
    def __init__(self, rid, path, xs, group, z=None, rank=0, src=None, dst=None, below=(), follow=False,
                 xs_sched=None, corridor=None, side=None, notes=''):
        self.id = rid; self.path = path; self.xs = xs; self.group = group
        self.z = z or dict(keys=[(0, 0.0), (path.L, 0.0)])
        self.rank = rank; self.src = src; self.dst = dst          # (road_id, s_on_host) for junction ends
        self.below = set(below)                                    # roads this one must pass under
        self.follow = follow                                       # follow the terrain (minor roads)
        self.xs_sched = xs_sched or [(0, xs)]                      # [(s, xs)] changes along the road
        self.corridor = corridor; self.side = side; self.notes = notes
        self.prof = None; self.follow_base = None; self.tee = False; self.at_grade = set()
    def __repr__(self): return f'Road({self.id},{self.xs},L={self.path.L:.0f})'

ROADS = {}
def add(r): ROADS[r.id] = r; return r

def corridor(cid, path, group, xs='c2', zkeys=None, svc_ranges=(), rank=0):
    """dual carriageway: forward carriageway on the LEFT of the corridor (LHT), reverse on the right"""
    fwd = path.offset(D_CW); rev = path.offset(-D_CW).reversed()
    z = dict(keys=zkeys) if zkeys else None
    zr = dict(keys=[(path.L - s, v) for s, v in zkeys][::-1]) if zkeys else None
    a = add(Road(cid + 'F', fwd, xs, group, z=z, rank=rank, corridor=cid, side='F'))
    b = add(Road(cid + 'R', rev, xs, group, z=zr, rank=rank, corridor=cid, side='R'))
    return a, b

# -------------------------------------------------------------------------------- layout
RC = np.array([-1200.0, 0.0]); RR = 32.0           # roundabout centre / circulating radius
CL = np.array([1700.0, 0.0])                          # cloverleaf centre (M1 x M2)
HJ = np.array([1700.0, 1500.0])                       # stack interchange centre (M2 x M3)
SPLIT = np.array([0.0, 80.0])                         # Y split inside the mountain
MOUNTAIN = dict(c=(80.0, 150.0), r=430.0, h=75.0)     # the ridge the tunnel goes through

def tee(rid, hid, s_host, side, pts, xs, group, sched, notes, rel=False):
    """a road that starts at a T on host hid (side +1 = host's left, -1 = right), square to it, with 2 m into its pavement"""
    H = ROADS[hid]; p, t = H.path.at(s_host); nrm = np.array([-t[1], t[0]]) * side
    hw = half_width(H.xs_sched[-1][1] if H.xs_sched else H.xs)[0 if side > 0 else 1]
    if H.xs_sched and len(H.xs_sched) > 1:
        cur = [e for e in H.xs_sched if e[0] <= s_host][-1][1]; hw = half_width(cur)[0 if side > 0 else 1]
    start = p + nrm * (hw - 2.0)
    if rel: pts = [tuple(start + nrm * d + t * (0 if a is None else a)) for a, d in pts]
    path = fillet([tuple(start), tuple(start + nrm * 40)] + [tuple(q) for q in pts], [60] + [120] * (len(pts) - 1))
    r = add(Road(rid, path, xs, group, follow=True, rank=1 if hid in ('A', 'B', 'C') else 2, src=(hid, float(s_host)),
                 xs_sched=sched, notes=notes))
    r.tee = True
    return r

def host(rid, pt):
    s, d = ROADS[rid].path.project(np.asarray(pt, float)); return (rid, float(s))

def build():
    import junctions
    ROADS.clear()
    edge = RR + 4.8          # outer edge of the circulating carriageway
    # ---- roundabout: clockwise for left-hand traffic
    ang = np.linspace(0, -2 * math.pi, 721)
    circ = Path(np.stack([RC[0] + RR * np.cos(ang), RC[1] + RR * np.sin(ang)], 1)).resample(1.0)
    add(Road('RB', circ, 'circ', 'roundabout', rank=0))
    # ---- dirt road becoming the two-lane road, into the roundabout's west arm
    pA = fillet([(-2350, -260), (-2150, -170), (-1980, -205), (-1820, -120), (-1600, -80), (-1450, -150), (-1320, -20),
                 (RC[0] - edge + 3, 0)], [90, 110, 160, 220, 200, 160])
    sD = pA.project(np.array([-1820, -120]))[0]
    add(Road('A', pA, 'tw2', 'dirt_to_asphalt', xs_sched=[(0, 'dirt'), (sD, 'tw2')], follow=True, dst=host('RB', pA.p[-1]),
             notes='dirt track from the village, asphalt two-lane road from %.0f m' % sD))
    pB = fillet([(RC[0], RC[1] + edge - 3), (RC[0], 120), (-1120, 380), (-1260, 700), (-1150, 1050), (-900, 1250)], [120, 160, 180, 200])
    add(Road('B', pB, 'tw2', 'twolane', follow=True, src=host('RB', pB.p[0]), notes='two-lane road north into the hills'))
    pC = fillet([(RC[0], RC[1] - edge + 3), (RC[0], -150), (-1300, -420), (-1180, -700), (-1300, -950)], [150, 200, 180])
    add(Road('C', pC, 'tw2', 'twolane', follow=True, src=host('RB', pC.p[0]), notes='two-lane road south to the farms'))
    # ---- M1: dual carriageway from the roundabout's east arm, through the mountain, the cloverleaf, to the east edge
    pM1 = fillet([(RC[0] + edge - 3, 0), (-850, 0), (-560, 70), (-300, 85), SPLIT, (420, 40), (900, 0), CL, (2900, 0), (2900, -3370)],
                 [400, 500, 600, 800, 700, 900, 0, 450])
    f, r = corridor('M1', pM1, 'dual')
    f.src = host('RB', f.path.p[0]); r.dst = host('RB', r.path.p[-1])
    # ---- M2: north-south dual through the cloverleaf (over M1 at 6.5 m) and the stack (under M3)
    pM2 = Path(np.stack([np.full(421, CL[0]), np.linspace(-1300, 2900, 421)], 1)).resample(1.0)
    sCL = pM2.project(CL)[0]
    zM2 = [(0, 0), (sCL - 270, 0), (sCL - 60, 6.5), (sCL + 60, 6.5), (sCL + 270, 0), (pM2.L, 0)]
    corridor('M2', pM2, 'cloverleaf', zkeys=zM2)
    # ---- M3: the north-east branch, with service lanes, into the stack. Its carriageways are solved like ramps:
    # it splits off M1 in the tunnel (Y), the westbound one dives under both M1 carriageways and joins M1 from the south
    sS = pM1.project(SPLIT)[0]
    import fareast
    pC3 = fillet([(260, 300), (430, 720), (540, 1230), (660, 1500), HJ, (fareast.M3_END, 1500)], [500, 500, 350, 0])
    fwd = pC3.offset(D_CW); rev = pC3.offset(-D_CW).reversed()
    m1f = ROADS['M1F'].path; s0 = m1f.project(np.array([-200, 88]))[0]
    p0, t0 = m1f.at(s0); n0 = np.array([-t0[1], t0[0]])
    lead = [p0 + n0 * 5.0, p0 + n0 * 10.5 + t0 * 120]
    pF = fillet([tuple(q) for q in lead] + [tuple(fwd.p[0] - fwd.t[0] * 160), tuple(fwd.p[0])], [300, 400])
    pF = join(pF, fwd)
    add(Road('M3F', pF, 'c2', 'service', rank=1, src=('M1F', float(s0)), corridor='M3', side='F',
             notes='M3 eastbound: splits off M1 eastbound inside the tunnel'))
    m1r = ROADS['M1R'].path; s1 = m1r.project(np.array([-420, 76]))[0]
    p1, t1 = m1r.at(s1); n1 = np.array([-t1[1], t1[0]])
    tailp = [p1 - t1 * 150 + n1 * 10.5, p1 + n1 * 5.0]
    pR = fillet([tuple(rev.p[-1]), tuple(rev.p[-1] + rev.t[-1] * 90), (120, -40), (-120, 60)] + [tuple(q) for q in tailp], [200, 160, 260, 300])
    pR = join(rev, pR)
    add(Road('M3R', pR, 'c2', 'service', rank=1, dst=('M1R', float(s1)), below=('M1F', 'M1R'), corridor='M3', side='R',
             notes='M3 westbound: dives 6.5 m under M1 in the tunnel and joins M1 westbound on its nearside'))
    # service lanes alongside M3 between the tunnel and the stack: each peels off its carriageway's nearside,
    # runs behind a 2 m verge with a guardrail, and rejoins it
    for rid, sid, A, B in (('M3F', 'S3F', (330, 420), (600, 1340)), ('M3R', 'S3R', (600, 1340), (330, 420))):
        hp = ROADS[rid].path
        sa, sb = hp.project(np.array(A, float))[0], hp.project(np.array(B, float))[0]
        m = (hp.s >= sa) & (hp.s <= sb); ss = hp.s[m]
        u = np.clip(np.minimum(ss - sa, sb - ss) / 120.0, 0, 1); u = u * u * (3 - 2 * u)
        d = 7.0 + (SVC_OFF - D_CW - 7.0) * u
        p = Path(hp.p[m] + hp.n[m] * d[:, None]).resample(1.0)
        add(Road(sid, p, 'svc', 'service', rank=1, src=(rid, float(sa)), dst=(rid, float(sb)),
                 notes='service lane: leaves and rejoins %s on its nearside' % rid))
    # ---- interchanges
    junctions.cloverleaf(ROADS, CL, 'M1F', 'M2F', 'M1R', 'M2R')
    # M3 rides at level 1 (6.5 m) across the whole stack core, M2 stays at level 0
    for rid in ('M3F', 'M3R'):
        r = ROADS[rid]; sh = r.path.project(HJ)[0]
        st = r.path.project(np.array([3900.0, 1500.0]))[0]          # the turbine core: M3 over M5
        r.z = dict(keys=sorted([(0, 0), (sh - 430, 0), (sh - 260, 6.5), (sh + 260, 6.5), (sh + 430, 0),
                                (st - 560, 0), (st - 320, 6.5), (st + 320, 6.5), (st + 560, 0), (r.path.L, 0)]))
        r.base_keys = True
    junctions.stack(ROADS, HJ, 'M3F', 'M2F', 'M3R', 'M2R')
    import features
    features.superhighway(ROADS, add)
    # ---- T-junctions: an asphalt road off B that turns into a cabro estate road, a cabro side street, a dirt track off A
    a = tee('AS1', 'B', 500, +1, [(-1460, 470), (-1760, 540), (-2060, 480)], 'tw2', 'cabro_road', [(0, 'tw2'), (300, 'cabro', 30.0)],
            'asphalt side road off B at a T; becomes a cabro estate road after 300 m')
    tee('CB2', 'AS1', 560, -1, [(None, 230), (None, 420)], 'cabro', 'cabro_road', None, 'cabro side street at a T', rel=True)
    tee('D1', 'A', 350, -1, [(-2000, -420), (-2060, -620)], 'dirt', 'dirt_to_asphalt', None, 'dirt track off the village road at a T')
    features.crossroads_and_rail(ROADS, add)
    features.m1_south_profiles(ROADS)
    import east
    east.build(ROADS, add)
    fareast.RINGS.clear(); fareast.SPUI_IDS.clear()
    fareast.build(ROADS, add)
    # level 5: the airport expressway viaduct crossing the whole stack diagonally at 26 m
    dK = np.array([math.cos(math.radians(67.5)), math.sin(math.radians(67.5))])
    pK = fillet([tuple(HJ - dK * 950), tuple(HJ), tuple(HJ + dK * 950)], [0])
    add(Road('SKY', pK, 'tw2', 'stack', rank=6, z=dict(keys=[(0, 0), (1, 0)], grade=0.05),
             notes='airport expressway: two-lane viaduct over the stack at level 5'))
    return ROADS
