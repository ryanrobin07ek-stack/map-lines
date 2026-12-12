"""Turn highway roundabouts on the Africa map into interchanges that fit where they are.
usage: python -I -B -X utf8 interchanges.py <blocks folder> <backup folder> <report json> [dry] [blocks, comma separated]

Each roundabout where a dual carriageway passes through is looked at, and every interchange type that fits there is tried:
  flyover   roundabout flyover: one dual carriageway goes over the roundabout on a bridge, four slip roads join the ring
  three     three-level roundabout: two dual carriageways go through, one over the ring and one under it, eight slip roads
  diamond   the roundabout goes; the cross road passes under the dual carriageway, four short ramps end at T-junctions
  dumbbell  the roundabout goes; the cross road passes under, with a small roundabout on each side for the ramps
A type fits if every arm it changes is long enough, no slip road comes within MINSEP of another road or rail, and slip roads
do not touch.  Among the types that fit, the one used least so far in the block wins (so neighbours differ), then the
bigger one.  Roundabouts within 200 m of a block edge are left alone (the block next door continues the roads).
Heights are the recipe's: on top of the ground, the over road climbs to +6.6 m, the under road dips to -6.6 m."""
import sys, os, gzip, pickle, glob, json, math, copy, shutil, collections
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.environ.get('ROAD_KIT', os.path.join(HERE, 'kit'))
sys.path.insert(0, KIT)
import numpy as np
from scipy.spatial import cKDTree
from geom import Path, fillet

LC, LS, DECK = 125.0, 150.0, 6.6        # climb length, slip road set-back, deck height
MINSEP = 8.0
EDGE = 0.0
NEED_SLIPS = True
JKIND = 'signal'      # how the next T made is controlled: 'signal', 'lilo' (left-in left-out) or 'priority'
CROSS_MIN = 110.0


def cum(p): return np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])

def at(p, s):
    c = cum(p); s = min(max(s, 0), c[-1])
    i = min(max(int(np.searchsorted(c, s)) - 1, 0), len(p) - 2); u = (s - c[i]) / max(c[i + 1] - c[i], 1e-9)
    t = p[i + 1] - p[i]; t = t / max(np.hypot(*t), 1e-9)
    return p[i] + (p[i + 1] - p[i]) * u, t

def proj(p, q):
    """station of the point on polyline p nearest to q (on the segments, not just the corners)"""
    p = np.asarray(p, float); q = np.asarray(q, float); c = cum(p)
    a, b = p[:-1], p[1:]; ab = b - a; L2 = np.maximum((ab ** 2).sum(1), 1e-12)
    u = np.clip(((q - a) * ab).sum(1) / L2, 0, 1); d = np.hypot(*(a + ab * u[:, None] - q).T); i = int(np.argmin(d))
    return float(c[i] + u[i] * np.sqrt(L2[i]))
def unit(a): a = math.radians(a); return np.array([math.cos(a), math.sin(a)])
def left(t): return np.array([-t[1], t[0]])
def angdiff(a, b): d = abs(a - b) % 360; return min(d, 360 - d)


class Fail(Exception): pass


# ------------------------------------------------------------------------------------------------ reading a roundabout
def ring_arms(D, ring):
    roads = D['roads']; c = np.asarray([q[1] for q in D['rings'] if q[0] == ring][0], float)
    ins, outs, plains = [], [], []
    for rid, d in roads.items():
        r = d['rest']
        if r['xs'] in ('circ', 'rail'): continue
        for which, link in (('start', r['src']), ('end', r['dst'])):
            if not (link and link[0] == ring): continue
            p = np.asarray(d['pts'], float); e = p[0] if which == 'start' else p[-1]
            ang = math.degrees(math.atan2(*(e - c)[::-1])) % 360
            if r['xs'] in ('c2', 'c3') and r.get('corridor') is not None:
                (ins if which == 'end' else outs).append((ang, rid, r['corridor']))
            else:
                plains.append(dict(rid=rid, which=which, ang=ang, xs=r['xs']))
    # pair each inbound carriageway with the outbound one beside it (closest direction, same corridor first)
    arms = []; free = list(outs)
    for ang, rid, cor in sorted(ins):
        best = None
        for k, (a2, r2, c2) in enumerate(free):
            d = angdiff(ang, a2) + (0 if c2 == cor else 6)
            if d < 35 and (best is None or d < best[0]): best = (d, k)
        if best is None: continue
        a2, r2, c2 = free.pop(best[1])
        m = math.degrees(math.atan2(math.sin(math.radians(ang)) + math.sin(math.radians(a2)), math.cos(math.radians(ang)) + math.cos(math.radians(a2)))) % 360
        arms.append(dict(inn=rid, out=r2, ang=m, corr=cor))
    paired = {a['inn'] for a in arms} | {a['out'] for a in arms}
    singles = [dict(rid=rid, which='end', ang=ang) for ang, rid, _ in ins if rid not in paired] + \
              [dict(rid=rid, which='start', ang=ang) for ang, rid, _ in outs if rid not in paired]
    D.setdefault('_singles', {})[ring] = singles
    return c, arms, plains


def opposite_pairs(arms, tol=55):
    out = []
    for i in range(len(arms)):
        for j in range(i + 1, len(arms)):
            dev = abs(angdiff(arms[i]['ang'], arms[j]['ang']) - 180)
            if dev <= tol: out.append((dev, i, j))
    return sorted(out)


# ------------------------------------------------------------------------------------------------ building blocks
def make_rest(template, rid, **kw):
    r = copy.deepcopy(template); r['id'] = rid; r.update(kw); return r

def link_remap(D, remap):
    """remap[(old id)] = (new id, s offset, flip L or None)"""
    for rid, d in D['roads'].items():
        for k in ('src', 'dst'):
            l = d['rest'].get(k)
            if l and l[0] in remap:
                nid, off, flipL = remap[l[0]]
                s = l[1] if l[1] is not None else 0.0
                d['rest'][k] = (nid, (flipL - s) if flipL is not None else off + s)

def through(D, ring, c, R, A, B, deck, tag):
    """merge arm A's inbound, the stretch across the ring and arm B's outbound into one road at +deck (or -deck) over/under the ring"""
    roads = D['roads']
    pin = np.asarray(roads[A['inn']]['pts'], float); pout = np.asarray(roads[B['out']]['pts'], float)
    Lin, Lout = cum(pin)[-1], cum(pout)[-1]
    if min(Lin, Lout) < (LC + 15 + MERGE_PAR + MERGE_TAPER + 25 if (deck and NEED_SLIPS) else (LC + 20 if deck else 24)): raise Fail('a dual carriageway arm is too short for proper slip roads')
    e_in, e_out = pin[-1], pout[0]
    t_in = at(pin, Lin)[1]; t_out = at(pout, 0)[1]
    chord = e_out - e_in; dch = float(np.hypot(*chord))
    if dch < 20: raise Fail('the arms are too close together')
    uch = chord / dch
    d1 = math.acos(min(1.0, max(-1.0, float(np.dot(t_in, uch))))); d2 = math.acos(min(1.0, max(-1.0, float(np.dot(uch, t_out)))))
    # one smooth line: the inbound arm up to 40 m before its end, a filleted curve across, the outbound arm from 40 m after its start
    # (the old way could fold back on itself and put a second road surface across the first: cars hit it and flew)
    TR = 40.0 if deck else min(40.0, min(Lin, Lout) / 2 - 2)
    if min(Lin, Lout) < TR + 10: raise Fail('a dual carriageway arm is too short')
    a0, ta = at(pin, Lin - TR); b0, tb = at(pout, TR)
    corners = [tuple(a0), tuple(e_in), tuple(e_out), tuple(b0)]
    def turn(u, v): return math.acos(min(1.0, max(-1.0, float(np.dot(u, v)))))
    v1 = (e_in - a0) / max(np.hypot(*(e_in - a0)), 1e-9); v3 = (b0 - e_out) / max(np.hypot(*(b0 - e_out)), 1e-9)
    t1, t2 = turn(v1, uch), turn(uch, v3)
    room1, room2 = min(TR - 2, dch * 0.45), min(TR - 2, dch * 0.45)
    r1 = room1 / max(math.tan(t1 / 2), 1e-3); r2 = room2 / max(math.tan(t2 / 2), 1e-3)
    F = fillet(corners, [min(r1, 400.0), min(r2, 400.0)]).resample(2.0).p
    pin_keep = pin[cum(pin) < Lin - TR - 0.5]; pout_keep = pout[cum(pout) > TR + 0.5]
    path = np.vstack([pin_keep, F, pout_keep])
    path = path[np.concatenate([[True], np.hypot(*np.diff(path, axis=0).T) > 0.3])]
    tt = np.diff(path, axis=0); hd = np.unwrap(np.arctan2(tt[:, 1], tt[:, 0]))
    if len(hd) > 2 and np.abs(np.diff(hd)).max() > (0.35 if deck else 0.6): raise Fail('the road across would kink')
    Lf = float(cum(F)[-1]); Lt = Lf - 2 * TR
    if Lt < 5: raise Fail('the stretch across the ring is too short')
    psi, pzi = np.asarray(roads[A['inn']]['ps'], float), np.asarray(roads[A['inn']]['pz'], float)
    pso, pzo = np.asarray(roads[B['out']]['ps'], float), np.asarray(roads[B['out']]['pz'], float)
    lc = min(LC, Lin - 20, Lout - 20)
    ks = sorted(set(list(psi[psi < Lin - lc]) + [Lin - lc] + list(np.arange(Lin - lc, Lin, 10.0)) + [Lin]))
    z_in = [float(np.interp(s, psi, pzi)) * (1 - min(max((s - (Lin - lc)) / lc, 0), 1)) + deck * ss(min(max((s - (Lin - lc)) / lc, 0), 1)) for s in ks]
    ko = sorted(set([0.0] + list(np.arange(0, lc, 10.0)) + [lc] + list(pso[pso > lc]) + [Lout]))
    z_out = [float(np.interp(s, pso, pzo)) * (1 - min(max(1 - s / lc, 0), 1)) + deck * ss(min(max(1 - s / lc, 0), 1)) for s in ko]
    ps = np.array(ks + [Lin + 1e-3, Lin + Lt - 1e-3] + [Lin + Lt + s for s in ko]); pz = np.array(z_in + [deck, deck] + z_out)
    o = np.argsort(ps, kind='stable'); ps, pz = ps[o], pz[o]
    rest = make_rest(roads[A['inn']]['rest'], A['inn'])
    rest['dst'] = roads[B['out']]['rest']['dst']
    xa, xb = roads[A['inn']]['rest']['xs'], roads[B['out']]['rest']['xs']
    rest['xs_sched'] = [(0, xa)] + ([(Lin + Lt, xb)] if xa != xb else [])
    rest['notes'] = '%s: through %s the roundabout' % (tag, 'over' if deck > 0 else 'under')
    roads[A['inn']] = dict(rest=rest, pts=path, L=float(cum(path)[-1]), ps=ps, pz=pz)
    del roads[B['out']]
    link_remap(D, {B['out']: (A['inn'], Lin + Lt, None)})
    return dict(rid=A['inn'], Lin=Lin, Lt=Lt, A=A, B=B, lc=lc)

def ss(u): return u * u * (3 - 2 * u)

MERGE_PAR, MERGE_TAPER, MERGE_OUT = 100.0, 75.0, 11.0      # rulebook C3/C4 urban: auxiliary lane 100 m, taper 75 m      # parallel lane, taper, how far out the slip road is when it leaves

def nearside(xs): return 5.0 if xs != 'c3' else 6.75       # slip-road centre when it shares the edge of the carriageway (as the kit does)

def lane_lead(pth, s_from, xs, off=True):
    """points of a slip road that runs along the carriageway: off=True starts on its edge at s_from and eases out;
    off=False ends on its edge at s_from (an on-ramp), coming in from MERGE_OUT"""
    d0, L = nearside(xs), MERGE_PAR + MERGE_TAPER
    out = []
    for k in np.arange(0.0, L + 0.1, 10.0):
        u = 0.0 if k < MERGE_PAR else ss((k - MERGE_PAR) / MERGE_TAPER)
        s = s_from + k if off else s_from - k
        p, t = at(pth, s); out.append(tuple(p + left(t) * (d0 + (MERGE_OUT - d0) * u)))
    return out if off else out[::-1]

def host_xs(D, rid, s):
    sched = D['roads'][rid]['rest'].get('xs_sched') or [(0, D['roads'][rid]['rest']['xs'])]
    return [x for s0, x in sched if s0 <= s + 1e-6][-1] if any(s0 <= s + 1e-6 for s0, _ in sched) else sched[0][1]

def lead_radii(n_lead, tail): return [0.0] * (n_lead - 2) + [tail]

def ring_slips(D, ring, c, R, T, prefix, ramps, spread=28.0):
    """four slip roads between a through road (both directions) and the ring: each leaves from a parallel lane and a taper
    before the climb starts, and comes back the same way after it"""
    roads = D['roads']
    for th in T:
        fr, to = th['A'], th['B']
        pth = np.asarray(roads[th['rid']]['pts'], float); Lin, Lt, lc = th['Lin'], th['Lt'], th['lc']
        s_off = Lin - lc - 15 - MERGE_PAR - MERGE_TAPER
        if s_off < 20: raise Fail('no room for a proper slip road before the climb')
        lead = lane_lead(pth, s_off, host_xs(D, th['rid'], s_off), True)
        a_in = fr['ang'] - spread
        pts = [tuple(c + unit(a_in) * (R + 38.0)), tuple(c + unit(a_in) * (R + 1.8))]
        ramps.append(dict(lead=lead, pts=pts, radii=[90, 40], src=(th['rid'], 'at', s_off), dst=(ring, 'ring', pts[-1]), kind='off'))
        s_on = Lin + Lt + lc + 15 + MERGE_PAR + MERGE_TAPER
        if s_on > cum(pth)[-1] - 20: raise Fail('no room for a proper slip road after the climb')
        tail = lane_lead(pth, s_on, host_xs(D, th['rid'], s_on), False)
        a_out = to['ang'] + spread
        pts = [tuple(c + unit(a_out) * (R + 1.8)), tuple(c + unit(a_out) * (R + 38.0))]
        ramps.append(dict(tail=tail, pts=pts, radii=[40, 90], src=(ring, 'ring', pts[0]), dst=(th['rid'], 'at', s_on), kind='on'))


def ramp_path(r):
    """a slip road: the lane lead along the carriageway (exact points), then a filleted run to where it goes; or the reverse"""
    lead, tail, pts = r.get('lead'), r.get('tail'), list(r['pts'])
    core = list(pts)
    if lead:
        a, b = np.asarray(lead[-2], float), np.asarray(lead[-1], float); t = (b - a) / np.hypot(*(b - a))
        core = [tuple(b), tuple(b + t * 45)] + core
    if tail:
        a, b = np.asarray(tail[0], float), np.asarray(tail[1], float); t = (b - a) / np.hypot(*(b - a))
        core = core + [tuple(a - t * 45), tuple(a)]
    mid = fillet(core, r['radii']).resample(2.0).p
    parts = []
    if lead: parts.append(np.asarray(lead[:-1], float))
    parts.append(mid)
    if tail: parts.append(np.asarray(tail[1:], float))
    P = np.vstack(parts)
    keep = np.concatenate([[True], np.hypot(*np.diff(P, axis=0).T) > 0.5])
    return Path(P[keep]).resample(2.0).p

def write_ramps(D, ramps, prefix, group, template, ignore_close=()):
    roads = D['roads']; made = []
    paths = []
    for r in ramps:
        P = ramp_path(r)
        if len(P) < 8: raise Fail('a slip road could not be drawn')
        tt = np.diff(P, axis=0); hd = np.unwrap(np.arctan2(tt[:, 1], tt[:, 0]))
        if np.abs(np.diff(hd)).max() > 0.12: raise Fail('a slip road would bend too sharply')
        paths.append(P)
    # room
    skip = {r['src'][0] for r in ramps} | {r['dst'][0] for r in ramps} | set(ignore_close)
    # the other carriageway of the same road runs close beside the lane lead on purpose too
    for r in ramps:
        for k in ('src', 'dst'):
            h = roads.get(r[k][0])
            if h and h['rest'].get('corridor'):
                skip |= {rid for rid, d in roads.items() if d['rest'].get('corridor') == h['rest']['corridor']}
    others = []
    for rid, d in roads.items():
        if rid in skip: continue
        p = np.asarray(d['pts'], float)
        if len(p) < 2: continue
        cs = cum(p); q = np.arange(0, cs[-1], 5.0)
        others.append(np.stack([np.interp(q, cs, p[:, 0]), np.interp(q, cs, p[:, 1])], 1))
    if others:
        tree = cKDTree(np.concatenate(others))
        for P in paths:
            if tree.query(P)[0].min() < MINSEP: raise Fail('another road or rail is within %d m of a slip road' % MINSEP)
    for i in range(len(paths)):
        for j in range(i + 1, len(paths)):
            if ramps[i].get('pair') is not None and ramps[i].get('pair') == ramps[j].get('pair'): continue
            if cKDTree(paths[j]).query(paths[i])[0][3:-3].min() < 7.0: raise Fail('two slip roads touch')
    for k, (r, P) in enumerate(zip(ramps, paths)):
        rid = '%s%d' % (prefix, k); L = float(cum(P)[-1])
        rest = make_rest(template, rid, xs='ramp', group=group, rank=1, corridor=None, side=None, below=set(), follow=False,
                         xs_sched=[(0, 'ramp')], notes='%s slip road' % group, tee=bool(r.get('tee')), at_grade=set(),
                         z=dict(keys=[(0, 0.0), (L, 0.0)]))
        rest.pop('base_keys', None)
        if r.get('tee_end'): rest['tee_end'] = True
        else: rest.pop('tee_end', None)
        def link(spec):
            rid2, kind, pt = spec
            if kind == 'at': return (rid2, float(pt))
            return (rid2, proj(np.asarray(roads[rid2]['pts'], float), np.asarray(pt, float)))
        rest['src'] = link(r['src']); rest['dst'] = link(r['dst'])
        roads[rid] = dict(rest=rest, pts=P, L=L, ps=np.array([0.0, L]), pz=np.array([0.0, 0.0]))
        made.append(rid)
    return made


# ------------------------------------------------------------------------------------------------ the types
def spreads(fn):
    """try the slip roads closer to and further from the old arms"""
    def go(D, *a):
        last = None
        for sp in (22.0, 16.0, 30.0, 12.0):
            T = copy.deepcopy(D)
            try:
                made = fn(T, *a, spread=sp)
                D.clear(); D.update(T); return made
            except Fail as e: last = e
        raise last
    return go

def over_ring(D, ring, c, R, arms, plains, ctx, deck, group, spread=28.0):
    pairs = opposite_pairs(arms)
    if not pairs: raise Fail('no two dual carriageway arms nearly opposite')
    _, i, j = pairs[0]; A, B = arms[i], arms[j]
    T = [through(D, ring, c, R, A, B, deck, group.replace('_', ' ')), through(D, ring, c, R, B, A, deck, group.replace('_', ' '))]
    ramps = []; ring_slips(D, ring, c, R, T, 'FO', ramps, spread)
    tmpl = D['roads'][T[0]['rid']]['rest']
    return write_ramps(D, ramps, '%sX%s_' % ('RF' if deck > 0 else 'RU', ring), group, tmpl)

@spreads
def t_flyover(D, ring, c, R, arms, plains, ctx, spread=28.0): return over_ring(D, ring, c, R, arms, plains, ctx, DECK, 'roundabout_flyover', spread)
@spreads
def t_underpass(D, ring, c, R, arms, plains, ctx, spread=28.0): return over_ring(D, ring, c, R, arms, plains, ctx, -DECK, 'roundabout_underpass', spread)

def enlarge_ring(D, ring, c, R, R2):
    """a bigger roundabout: every arm is cut back to the new edge"""
    roads = D['roads']; dR = R2 - R
    for rid, d in list(roads.items()):
        r = d['rest']
        if rid == ring or r['xs'] == 'rail': continue
        p = np.asarray(d['pts'], float); cs = cum(p); L = cs[-1]
        ps, pz = np.asarray(d['ps'], float), np.asarray(d['pz'], float)
        for which, k in (('end', 'dst'), ('start', 'src')):
            l = r.get(k)
            if not (l and l[0] == ring): continue
            if L < dR + 60: raise Fail('an arm is too short for a bigger roundabout')
            if which == 'end':
                q = np.arange(0, L - dR, 2.0).tolist() + [L - dR]
                keep = ps <= L - dR
                ps2 = np.concatenate([ps[keep], [L - dR]]); pz2 = np.concatenate([pz[keep], [np.interp(L - dR, ps, pz)]])
            else:
                q = [dR] + np.arange(dR, L, 2.0).tolist()[1:] + [L]
                keep = ps >= dR
                ps2 = np.concatenate([[0.0], ps[keep] - dR]); pz2 = np.concatenate([[np.interp(dR, ps, pz)], pz[keep]])
                for rid2, d2 in roads.items():
                    for k2 in ('src', 'dst'):
                        l2 = d2['rest'].get(k2)
                        if l2 and l2[0] == rid and l2[1] is not None: d2['rest'][k2] = (rid, max(0.0, l2[1] - dR))
            P = np.stack([np.interp(q, cs, p[:, 0]), np.interp(q, cs, p[:, 1])], 1)
            d['pts'] = P; d['L'] = float(cum(P)[-1]); d['ps'] = ps2; d['pz'] = pz2
            p = P; cs = cum(P); L = cs[-1]; ps, pz = ps2, pz2
            e = P[-1] if which == 'end' else P[0]
            r[k] = (ring, None)
    ang = np.linspace(0, -2 * math.pi, int(2 * math.pi * R2 / 2))
    P = np.stack([c[0] + R2 * np.cos(ang), c[1] + R2 * np.sin(ang)], 1)
    d = roads[ring]; d['pts'] = P; d['L'] = float(cum(P)[-1]); d['ps'] = np.array([0.0, d['L']]); d['pz'] = np.array([0.0, 0.0])
    d['rest']['z'] = dict(keys=[(0, 0.0), (d['L'], 0.0)])
    D['rings'] = [(q[0], q[1], R2 if q[0] == ring else q[2], q[3]) for q in D['rings']]
    # links into the ring: re-project the arm ends
    for rid, d2 in roads.items():
        for k in ('src', 'dst'):
            l = d2['rest'].get(k)
            if l and l[0] == ring:
                e = np.asarray(d2['pts'][0] if k == 'src' else d2['pts'][-1], float)
                d2['rest'][k] = (ring, proj(P, c + (e - c) / max(np.hypot(*(e - c)), 1e-6) * R2))

@spreads
def t_three(D, ring, c, R, arms, plains, ctx, spread=28.0):
    pairs = opposite_pairs(arms, 80)
    best = None
    for a in range(len(pairs)):
        for b in range(a + 1, len(pairs)):
            (d1, i1, j1), (d2, i2, j2) = pairs[a], pairs[b]
            if len({i1, j1, i2, j2}) < 4: continue
            if min(d1, d2) > 55: continue
            if best is None or d1 + d2 < best[0]: best = (d1 + d2, (i1, j1), (i2, j2))
    if best is None: raise Fail('needs two dual carriageways crossing')
    _, (i1, j1), (i2, j2) = best
    R2 = 95.0
    enlarge_ring(D, ring, c, R, R2); R = R2
    ramps = []
    T1 = [through(D, ring, c, R, arms[i1], arms[j1], DECK, 'three-level roundabout'), through(D, ring, c, R, arms[j1], arms[i1], DECK, 'three-level roundabout')]
    T2 = [through(D, ring, c, R, arms[i2], arms[j2], -DECK, 'three-level roundabout'), through(D, ring, c, R, arms[j2], arms[i2], -DECK, 'three-level roundabout')]
    ring_slips(D, ring, c, R, T1, 'U', ramps, spread); ring_slips(D, ring, c, R, T2, 'L', ramps, spread)
    tmpl = D['roads'][T1[0]['rid']]['rest']
    return write_ramps(D, ramps, 'TLX%s_' % ring, 'three_level_roundabout', tmpl)

def cross_road(D, ring, c, P1, P2, tag, minlen=None):
    """join two plain arms into one road passing straight through where the ring was (P1 runs in, P2 runs out)"""
    roads = D['roads']
    def oriented(arm, toward):
        d = roads[arm['rid']]; p = np.asarray(d['pts'], float); L = float(d['L'])
        flip = (arm['which'] == 'start') if toward else (arm['which'] == 'end')
        if not flip: return d, p, np.asarray(d['ps'], float), np.asarray(d['pz'], float), False
        p = p[::-1]; ps = L - np.asarray(d['ps'], float)[::-1]; pz = np.asarray(d['pz'], float)[::-1]
        return d, p, ps, pz, True
    d1, p1, ps1, pz1, f1 = oriented(P1, True); d2, p2, ps2, pz2, f2 = oriented(P2, False)
    L1 = cum(p1)[-1]; L2 = cum(p2)[-1]
    lim = CROSS_MIN if minlen is None else minlen
    if min(L1, L2) < lim: raise Fail('a cross road arm is shorter than %d m' % lim)
    da, db = float(np.hypot(*(c - p1[-1]))), float(np.hypot(*(p2[0] - c)))
    u1, u2 = (c - p1[-1]) / max(da, 1e-9), (p2[0] - c) / max(db, 1e-9)
    tw = math.acos(min(1.0, max(-1.0, float(np.dot(u1, u2)))))
    rad = min(da, db) * 0.85 / max(math.tan(tw / 2), 1e-3)
    mid = fillet([tuple(p1[-1]), tuple(c), tuple(p2[0])], [min(rad, 2000.0)]).resample(2.0).p[1:-1]     # a smooth bend, not a corner
    path = np.vstack([p1, mid, p2]); Lm = cum(np.vstack([p1[-1:], mid, p2[:1]]))[-1]
    ps = np.concatenate([ps1, [L1 + 1e-3, L1 + Lm - 1e-3], L1 + Lm + ps2]); pz = np.concatenate([pz1, [0.0, 0.0], pz2])
    o = np.argsort(ps, kind='stable')
    r1 = d1['rest']; r2 = d2['rest']
    rest = make_rest(r1, P1['rid'])
    rest['src'] = (r1['dst'] if f1 else r1['src']); rest['dst'] = (r2['src'] if f2 else r2['dst'])
    if rest['src'] and rest['src'][0] == ring: rest['src'] = None
    if rest['dst'] and rest['dst'][0] == ring: rest['dst'] = None
    rest['xs_sched'] = [(0, r1['xs'])] + ([(L1 + Lm, r2['xs'])] if r1['xs'] != r2['xs'] else [])
    rest['notes'] = '%s: the cross road, under the dual carriageway' % tag
    roads[P1['rid']] = dict(rest=rest, pts=path, L=float(cum(path)[-1]), ps=ps[o], pz=pz[o])
    del roads[P2['rid']]
    # links to the two old roads
    remap = {P2['rid']: (P1['rid'], L1 + Lm, None)}
    if f2: remap[P2['rid']] = (P1['rid'], 0.0, L1 + Lm + L2)        # a link at s on the old (reversed) P2 is at L1+Lm+(L2-s)
    link_remap(D, remap)
    if f1: link_remap(D, {P1['rid']: (P1['rid'], 0.0, L1)})
    # turning circles at the far ends
    B = []
    for rid, at_end in D['bulbs']:
        if rid == P1['rid']: B.append((P1['rid'], (not at_end) if f1 else at_end))
        elif rid == P2['rid']: B.append((P1['rid'], (not at_end) if f2 else at_end))
        else: B.append((rid, at_end))
    D['bulbs'] = B
    return P1['rid'], path, L1 + Lm / 2

def remove_ring(D, ring):
    del D['roads'][ring]; D['rings'] = [q for q in D['rings'] if q[0] != ring]

def diamondish(D, ring, c, R, arms, plains, ctx, small_rings):
    if len(arms) != 2 or len(plains) != 2: raise Fail('needs one dual carriageway through and one cross road')
    A, B = arms
    if abs(angdiff(A['ang'], B['ang']) - 180) > 40: raise Fail('the dual carriageway bends too much here')
    P1, P2 = plains
    if abs(angdiff(P1['ang'], P2['ang']) - 180) > 40: raise Fail('the cross road bends too much here')
    if min(angdiff(P1['ang'], A['ang']), angdiff(P1['ang'], B['ang'])) < 50: raise Fail('the roads cross at too sharp an angle')
    tag = 'dumbbell' if small_rings else 'diamond'
    roads = D['roads']
    remove_ring(D, ring)
    # the dual carriageway, both directions, straight over the crossing at +6.6 m (no ring now: the 'ring' radius is 0)
    T = [through(D, ring, c, 0.0, A, B, DECK, tag), through(D, ring, c, 0.0, B, A, DECK, tag)]
    xr, xpath, sx = cross_road(D, ring, c, P1, P2, tag)
    xd = roads[xr]; xhw = 4.5 if xd['rest']['xs'] == 'tw2' else 7.5
    v_out = unit(P2['ang'])                         # along the cross road, from P1's side to P2's side
    tmpl = roads[T[0]['rid']]['rest']
    ramps = []
    Tq = 95.0 if not small_rings else 72.0
    new_rings = []
    for side_k, th in enumerate(T):
        fr, to = th['A'], th['B']
        pth = np.asarray(roads[th['rid']]['pts'], float); Lin, Lt = th['Lin'], th['Lt']
        u = unit(to['ang']) - unit(fr['ang']); u /= np.hypot(*u)            # travel direction across the crossing
        n = left(u)
        xp = np.asarray(roads[xr]['pts'], float)
        cand_q = [at(xp, sx + Tq)[0], at(xp, sx - Tq)[0]]
        q = max(cand_q, key=lambda qq: float(np.dot(qq - c, n)))                  # the terminal (or small ring) on this side
        lc = th['lc']
        s_off = Lin - lc - 15 - MERGE_PAR - MERGE_TAPER; s_on = Lin + Lt + lc + 15 + MERGE_PAR + MERGE_TAPER
        if s_off < 20 or s_on > cum(pth)[-1] - 20: raise Fail('no room for proper slip roads on the dual carriageway')
        lead = lane_lead(pth, s_off, host_xs(D, th['rid'], s_off), True)
        tail = lane_lead(pth, s_on, host_xs(D, th['rid'], s_on), False)
        if small_rings:
            rc = q; rr = 20.0
            new_rings.append((rc, rr))
            a_in = math.degrees(math.atan2(*(-u)[::-1])); a_out = math.degrees(math.atan2(*u[::-1]))
            off = [tuple(rc + unit(a_in + 25) * (rr + d)) for d in (45.0, 1.8)]
            on = [tuple(rc + unit(a_out - 25) * (rr + d)) for d in (1.8, 45.0)]
            ramps.append(dict(lead=lead, pts=off, radii=[90, 30], src=(th['rid'], 'at', s_off), dst=('__ring%d' % side_k, 'ring', off[-1])))
            ramps.append(dict(tail=tail, pts=on, radii=[30, 90], src=('__ring%d' % side_k, 'ring', on[0]), dst=(th['rid'], 'at', s_on)))
        else:
            ed = xhw - 2.0
            a = q - u * ed; b = q + u * ed
            off = [tuple(a - u * 60), tuple(a)]
            on = [tuple(b), tuple(b + u * 60)]
            ramps.append(dict(lead=lead, pts=off, radii=[90, 50], src=(th['rid'], 'at', s_off), dst=(xr, 'host', off[-1]), tee_end=True, pair=side_k))
            ramps.append(dict(tail=tail, pts=on, radii=[50, 90], src=(xr, 'host', on[0]), dst=(th['rid'], 'at', s_on), tee=True, pair=side_k))
    if small_rings:
        # the cross road is cut at both small rings: outer parts join the rings, the middle runs under the dual carriageway
        pts = np.asarray(roads[xr]['pts'], float); cs = cum(pts)
        ring_ids = []
        for k, (rc, rr) in enumerate(new_rings):
            rid = 'DBR%s_%d' % (ring, k); ring_ids.append(rid)
            ang = np.linspace(0, -2 * math.pi, 140)
            P = np.stack([rc[0] + rr * np.cos(ang), rc[1] + rr * np.sin(ang)], 1)
            D['roads'][rid] = dict(rest=make_rest(D['roads'][xr]['rest'], rid, xs='circ', group='dumbbell', rank=0, src=None, dst=None, corridor=None,
                                                  side=None, xs_sched=[(0, 'circ')], notes='dumbbell roundabout', tee=False, at_grade=set(),
                                                  z=dict(keys=[(0, 0.0), (float(cum(P)[-1]), 0.0)])),
                                    pts=P, L=float(cum(P)[-1]), ps=np.array([0.0, float(cum(P)[-1])]), pz=np.array([0.0, 0.0]))
            D['rings'].append((rid, np.asarray(rc, float), rr, 'dumbbell'))
        for r in ramps:
            for k in ('src', 'dst'):
                if r[k][0].startswith('__ring'): r[k] = (ring_ids[int(r[k][0][-1])], 'ring', r[k][2])
        split_at_rings(D, xr, new_rings, ring_ids)
        ignore = set(ring_ids)
    else:
        ignore = {xr}
    made = write_ramps(D, ramps, '%sX%s_' % ('DB' if small_rings else 'DM', ring), tag, tmpl, ignore_close=ignore)
    if not small_rings:
        for a_, b_ in zip(made[0::2], made[1::2]):
            for x, y in ((a_, b_), (b_, a_), (a_, xr), (xr, a_), (b_, xr), (xr, b_)):
                roads[x]['rest']['at_grade'] = set(roads[x]['rest'].get('at_grade') or set()) | {y}
    return made

def split_at_rings(D, xr, rings_, ring_ids):
    roads = D['roads']; d = roads[xr]; p = np.asarray(d['pts'], float); cs = cum(p); L = cs[-1]
    ss_ = sorted([(proj(p, rc), rr, rid) for (rc, rr), rid in zip(rings_, ring_ids)])
    (sa, ra, ia), (sb, rb, ib) = ss_
    cuts = [(0.0, sa - ra - 1.8, None, ia), (sa + ra + 1.8, sb - rb - 1.8, ia, ib), (sb + rb + 1.8, L, ib, None)]
    base = d['rest']; ps, pz = np.asarray(d['ps'], float), np.asarray(d['pz'], float)
    del roads[xr]
    names = [xr, xr + 'm', xr + 'b']
    for (s0, s1, a, b), nm in zip(cuts, names):
        q = np.arange(s0, s1, 2.0).tolist() + [s1]
        P = np.stack([np.interp(q, cs, p[:, 0]), np.interp(q, cs, p[:, 1])], 1)
        rest = make_rest(base, nm)
        rest['src'] = (a, proj(np.asarray(roads[a]['pts'], float), P[0])) if a else base['src']
        rest['dst'] = (b, proj(np.asarray(roads[b]['pts'], float), P[-1])) if b else base['dst']
        rest['xs_sched'] = [(0, base['xs'])]
        k = (ps >= s0) & (ps <= s1)
        pps = np.concatenate([[0.0], ps[k] - s0, [s1 - s0]]); ppz = np.concatenate([[np.interp(s0, ps, pz)], pz[k], [np.interp(s1, ps, pz)]])
        roads[nm] = dict(rest=rest, pts=P, L=float(cum(P)[-1]), ps=pps, pz=ppz)
    # links that pointed into the old cross road
    for rid, dd in roads.items():
        for k in ('src', 'dst'):
            l = dd['rest'].get(k)
            if l and l[0] == xr and rid not in names:
                s = l[1] or 0.0
                for (s0, s1, a, b), nm in zip(cuts, names):
                    if s0 - 3 <= s <= s1 + 3: dd['rest'][k] = (nm, min(max(s - s0, 0), s1 - s0))
    D['bulbs'] = [(nm, at_end) for rid, at_end in D['bulbs'] for nm in ([names[2]] if (rid == xr and at_end) else [names[0]] if rid == xr else [rid])]

def t_diamond(D, ring, c, R, arms, plains, ctx): return diamondish(D, ring, c, R, arms, plains, ctx, False)
def t_dumbbell(D, ring, c, R, arms, plains, ctx): return diamondish(D, ring, c, R, arms, plains, ctx, True)

# ------------------------------------------------------------------------------------------------ plain intersections
def make_tee(D, arm, host, ring, c, target=None):
    """a side road that now starts at the edge of the through road, with kerb corners and a give-way line"""
    roads = D['roads']; d = roads[arm['rid']]; p = np.asarray(d['pts'], float); L = float(d['L'])
    flip = arm['which'] == 'end'
    ps, pz = np.asarray(d['ps'], float), np.asarray(d['pz'], float)
    if flip:
        p = p[::-1]; ps = L - ps[::-1]; pz = pz[::-1]
        link_remap(D, {arm['rid']: (arm['rid'], 0.0, L)})
        D['bulbs'] = [(r, (not e) if r == arm['rid'] else e) for r, e in D['bulbs']]
    hp = np.asarray(roads[host]['pts'], float)
    # the side road stopped at the old ring's edge: carry it on to the through road with a smooth curve that meets it square
    tree = cKDTree(hp); cs_h = cum(hp); qq = np.arange(0, cs_h[-1], 1.0)
    dense = np.stack([np.interp(qq, cs_h, hp[:, 0]), np.interp(qq, cs_h, hp[:, 1])], 1)
    H = dense[int(np.argmin(np.hypot(*(dense - p[0]).T)))]
    # the last stretch bent into the ring: drop it and steer from where the road still ran straight
    cs_a = cum(p); cut = int(np.searchsorted(cs_a, 25.0))
    if 0 < cut < len(cs_a) and cs_a[-1] - cs_a[cut] > 80:
        p = p[cut:]; keepz = ps >= cs_a[cut]; ps = np.concatenate([[0.0], ps[keepz] - cs_a[cut]]); pz = np.concatenate([[pz[keepz][0] if keepz.any() else 0.0], pz[keepz]])
        link_remap(D, {arm['rid']: (arm['rid'], -float(cs_a[cut]), None)}); L = L - float(cs_a[cut])
    aim = np.asarray(c[:2] if target is None else target, float)
    H = dense[int(np.argmin(np.hypot(*(dense - aim).T)))]   # meet the through road where the ring was (or at the given spot)
    gap = float(np.hypot(*(p[0] - H)))
    if gap > 3.0:
        u = p[0] - p[min(int(np.searchsorted(cum(p), 12.0)), len(p) - 1)]; u = u / max(np.hypot(*u), 1e-9)
        n = (p[0] - H) / gap; a = gap * 0.35
        t = np.linspace(0, 1, max(4, int(gap / 1.0)))[:, None]
        B0, B1, B2, B3 = H, H + n * a, p[0] + u * a, p[0]
        bez = (1 - t) ** 3 * B0 + 3 * (1 - t) ** 2 * t * B1 + 3 * (1 - t) * t ** 2 * B2 + t ** 3 * B3
        ext = float(cum(bez)[-1])
        p = np.concatenate([bez[:-1], p]); ps = np.concatenate([[0.0], ps + ext]); pz = np.concatenate([[0.0], pz])
        link_remap(D, {arm['rid']: (arm['rid'], ext, None)})
        L = L + ext
    # start on the through road's edge: drop the part inside it
    dist = tree.query(p)[0]
    hw = 4.5 if roads[host]['rest']['xs'] == 'tw2' else 7.5
    k = int(np.argmax(dist > hw - 2.0))
    if k == 0 and dist[0] > hw: k = 0
    cs = cum(p); s0 = cs[k]
    if cs[-1] - s0 < 60: raise Fail('a side road is too short')
    q = [s0] + np.arange(s0, cs[-1], 2.0).tolist()[1:] + [cs[-1]]
    P = np.stack([np.interp(q, cs, p[:, 0]), np.interp(q, cs, p[:, 1])], 1)
    # start square to the through road: back up the first point onto the through road's edge along the side road's own line
    keep = ps >= s0
    ps2 = np.concatenate([[0.0], ps[keep] - s0]); pz2 = np.concatenate([[0.0], pz[keep]])
    rest = make_rest(d['rest'], arm['rid'])
    other = d['rest']['src'] if flip else d['rest']['dst']
    rest['src'] = (host, proj(hp, P[0])); rest['dst'] = other if not (other and other[0] == ring) else None
    rest['tee'] = True; rest['xs_sched'] = [(0, d['rest']['xs'])]
    rest['notes'] = 'side road at a T-junction'
    roads[arm['rid']] = dict(rest=rest, pts=P, L=float(cum(P)[-1]), ps=ps2, pz=pz2)
    for rid2, d2 in roads.items():
        for k2 in ('src', 'dst'):
            l2 = d2['rest'].get(k2)
            if l2 and l2[0] == arm['rid'] and l2[1] is not None and rid2 != arm['rid']: d2['rest'][k2] = (arm['rid'], max(0.0, l2[1] - s0))
    rest['at_grade'] = set(rest.get('at_grade') or set()) | {host}
    roads[host]['rest']['at_grade'] = set(roads[host]['rest'].get('at_grade') or set()) | {arm['rid']}
    D.setdefault('junctions', []).append(dict(pt=[float(H[0]), float(H[1])], host=host, side=arm['rid'], kind=JKIND))

def plain_junction(D, ring, c, R, arms, plains, ctx):
    """a roundabout of ordinary roads becomes a T-junction (3 arms) or a crossroads (4 arms): the straightest pair becomes the
    through road, the others give way to it"""
    if arms or len(plains) not in (3, 4): raise Fail('only for three or four ordinary roads')
    best = None
    for i in range(len(plains)):
        for j in range(i + 1, len(plains)):
            dev = abs(angdiff(plains[i]['ang'], plains[j]['ang']) - 180)
            if best is None or dev < best[0]: best = (dev, i, j)
    if best[0] > 30: raise Fail('no two roads nearly straight across')
    _, i, j = best; rest_ = [p for k, p in enumerate(plains) if k not in (i, j)]
    for p in rest_:
        if min(angdiff(p['ang'], plains[i]['ang']), angdiff(p['ang'], plains[j]['ang'])) < 45: raise Fail('a side road meets at too sharp an angle')
    if len(rest_) == 2 and abs(angdiff(rest_[0]['ang'], rest_[1]['ang']) - 180) > 35: raise Fail('the side roads are not across from each other')
    remove_ring(D, ring)
    xr, xpath, sx = cross_road(D, ring, c, plains[i], plains[j], 'junction')
    D['roads'][xr]['rest']['notes'] = 'through road at a %s' % ('crossroads' if len(rest_) == 2 else 'T-junction')
    for p in rest_: make_tee(D, p, xr, ring, c)
    return [p['rid'] for p in rest_]

def t_tjunction(D, ring, c, R, arms, plains, ctx):
    if len(plains) != 3: raise Fail('a T-junction needs three roads')
    return plain_junction(D, ring, c, R, arms, plains, ctx)

def t_crossroads(D, ring, c, R, arms, plains, ctx):
    if len(plains) != 4: raise Fail('a crossroads needs four roads')
    return plain_junction(D, ring, c, R, arms, plains, ctx)


def t_leftin(D, ring, c, R, arms, plains, ctx):
    """a dual carriageway with one side road: no roundabout and no bridge. Both carriageways run straight on, and the side road
    joins the nearer one at a T, left in and left out, the way most side roads meet Mombasa Road or Thika Road"""
    if len(arms) != 2 or len(plains) != 1: raise Fail('needs a dual carriageway straight through and one side road')
    A, B = arms
    if abs(angdiff(A['ang'], B['ang']) - 180) > 35: raise Fail('the dual carriageway bends too much here')
    P = plains[0]
    if min(angdiff(P['ang'], A['ang']), angdiff(P['ang'], B['ang'])) < 45: raise Fail('the side road meets at too sharp an angle')
    remove_ring(D, ring)
    T = [through(D, ring, c, 0.0, A, B, 0.0, 'left-in left-out junction'), through(D, ring, c, 0.0, B, A, 0.0, 'left-in left-out junction')]
    side = unit(P['ang'])
    def lateral(rid):
        p = np.asarray(D['roads'][rid]['pts'], float); q = p[int(np.argmin(np.hypot(*(p - c).T)))]
        return float(np.dot(q - c, side))
    host = max((t['rid'] for t in T), key=lateral)           # the carriageway on the side road's side
    for t in T: D['roads'][t['rid']]['rest']['notes'] = 'dual carriageway straight through a left-in left-out junction'
    global JKIND
    JKIND = 'lilo'
    try: make_tee(D, P, host, ring, c)
    finally: JKIND = 'signal'
    return [P['rid']]

def tee_oneway_end(D, rid, host, ring, c, target):
    """an inbound one-way carriageway that ended at the ring now ends at the edge of the road it meets (giving way there)"""
    roads = D['roads']
    make_tee(D, dict(rid=rid, which='end'), host, ring, c, target)      # comes back turned round, starting at the host
    d = roads[rid]; L = float(d['L'])
    d['pts'] = np.asarray(d['pts'], float)[::-1]
    ps = np.asarray(d['ps'], float); pz = np.asarray(d['pz'], float); d['ps'] = L - ps[::-1]; d['pz'] = pz[::-1]
    link_remap(D, {rid: (rid, 0.0, L)})
    D['bulbs'] = [(r, (not e) if r == rid else e) for r, e in D['bulbs']]
    r = d['rest']; r['src'], r['dst'] = r['dst'], r['src']
    r['tee'] = False; r['tee_end'] = True; r['notes'] = 'carriageway ending at a junction'

def t_atgrade(D, ring, c, R, arms, plains, ctx):
    """any roundabout becomes an ordinary junction, the way most Nairobi junctions are: the straightest pair of roads runs
    through, every other road meets it square at the same level (a crossroads where two meet from opposite sides). A dual
    carriageway runs through as two carriageways; a side road joins the carriageway on its side."""
    singles = D.get('_singles', {}).get(ring, [])
    units = [dict(kind='dual', arm=a, ang=a['ang']) for a in arms] + [dict(kind='plain', arm=p, ang=p['ang']) for p in plains] + \
            [dict(kind='one', arm=o, ang=o['ang']) for o in singles]
    if len(units) < 3: raise Fail('fewer than three roads meet here')
    cands = []
    for i in range(len(units)):
        for j in range(i + 1, len(units)):
            a, b = units[i], units[j]
            if a['kind'] != b['kind'] or a['kind'] == 'one': continue
            dev = abs(angdiff(a['ang'], b['ang']) - 180)
            if dev <= 140: cands.append(((0 if a['kind'] == 'dual' and dev <= 60 else 1, dev), i, j))
    if not cands: raise Fail('no two roads run across the junction')
    cands.sort()
    last = None
    for rank, i, j in cands:
        T = copy.deepcopy(D)
        try:
            made = _atgrade_with(T, ring, c, R, units, i, j, ctx)
            D.clear(); D.update(T); return made
        except Fail as e:
            last = e
    raise last

def _atgrade_with(D, ring, c, R, units, i, j, ctx):
    main = (units[i], units[j]); sides = [u for k, u in enumerate(units) if k not in (i, j)]
    for u in sides:
        if min(angdiff(u['ang'], main[0]['ang']), angdiff(u['ang'], main[1]['ang'])) < 20: raise Fail('a side road meets at too sharp an angle')
    remove_ring(D, ring)
    if main[0]['kind'] == 'dual':
        A, B = main[0]['arm'], main[1]['arm']
        T = [through(D, ring, c, 0.0, A, B, 0.0, 'junction'), through(D, ring, c, 0.0, B, A, 0.0, 'junction')]
        hosts = [t['rid'] for t in T]
        for t in T: D['roads'][t['rid']]['rest']['notes'] = 'dual carriageway through an ordinary junction'
    else:
        xr, xpath, sx = cross_road(D, ring, c, main[0]['arm'], main[1]['arm'], 'junction', minlen=25.0)
        hosts = [xr]; D['roads'][xr]['rest']['notes'] = 'through road at a junction'
    def side_host(ang):
        if len(hosts) == 1: return hosts[0]
        v = unit(ang)
        def lat(rid):
            p = np.asarray(D['roads'][rid]['pts'], float); q = p[int(np.argmin(np.hypot(*(p - c).T)))]
            return float(np.dot(q - c, v))
        return max(hosts, key=lat)
    made = []
    for u in sides:
        opposite = any(abs(angdiff(u['ang'], w['ang']) - 180) <= 35 for w in sides if w is not u)
        target = c if opposite else c + unit(u['ang']) * min(R, 30.0)
        h = side_host(u['ang'])
        if u['kind'] == 'plain':
            make_tee(D, u['arm'], h, ring, c, target); made.append(u['arm']['rid'])
        elif u['kind'] == 'dual':
            tee_oneway_end(D, u['arm']['inn'], h, ring, c, target)
            make_tee(D, dict(rid=u['arm']['out'], which='start'), h, ring, c, target)
            made += [u['arm']['inn'], u['arm']['out']]
        else:
            if u['arm']['which'] == 'end': tee_oneway_end(D, u['arm']['rid'], h, ring, c, target)
            else: make_tee(D, dict(rid=u['arm']['rid'], which='start'), h, ring, c, target)
            made.append(u['arm']['rid'])
    ctx['label'] = 'crossroads' if len(sides) >= 2 else 'T-junction'
    return made

PLAIN_TYPES = [('crossroads', t_crossroads, 2), ('tjunction', t_tjunction, 1)]


def raise_cross(D, rid, s_c, deck=DECK, plateau=32.0, climb=125.0):
    """the cross road climbs over the dual carriageway: level top across both carriageways, smooth climbs either side"""
    d = D['roads'][rid]; L = float(d['L'])
    if s_c - plateau - climb < 15 or s_c + plateau + climb > L - 15: raise Fail('the cross road is too short to climb over')
    ps, pz = np.asarray(d['ps'], float), np.asarray(d['pz'], float)
    k = np.unique(np.concatenate([ps, np.arange(0.0, L, 5.0), [L]]))
    z = np.interp(k, ps, pz)
    t = np.clip(1 - (np.abs(k - s_c) - plateau) / climb, 0, 1)
    d['ps'], d['pz'] = k, z + deck * ss(t)

def t_service(style):
    """a dual carriageway crossing a road with no roundabout at all:
       diamond: the dual carriageway goes over; a slip road off and on in each direction meets the cross road at a T
       spui:    the same, but all four slip roads meet the cross road at one point under the bridge (a single-point interchange)
       parclo:  the cross road goes over; outer slip roads off, loop slip roads on (a partial cloverleaf)"""
    def build(D, ring, c, R, arms, plains, ctx):
        if len(arms) != 2 or not plains: raise Fail('needs one dual carriageway through and a road crossing it')
        A, B = arms
        if abs(angdiff(A['ang'], B['ang']) - 180) > 40: raise Fail('the dual carriageway bends too much here')
        extra = []
        if len(plains) == 1:
            # a side road from one side only: carry it under (or over) the dual carriageway to the slip roads on the far side,
            # where it ends in a turning circle
            P = plains[0]; far = (P['ang'] + 180) % 360
            p0 = c + unit(far) * R; p1 = c + unit(far) * 215.0
            if any(np.hypot(*(np.asarray(d['pts'], float) - p1).T).min() < 25 for rid, d in D['roads'].items() if rid != ring and d['rest'].get('xs') not in ('circ',)):
                raise Fail('no room to carry the side road across')
            sid = 'XS' + ring; P_ = Path(np.stack([np.linspace(p0[0], p1[0], 60), np.linspace(p0[1], p1[1], 60)], 1)).resample(2.0).p
            Ls = float(cum(P_)[-1]); tmpl0 = D['roads'][P['rid']]['rest']
            D['roads'][sid] = dict(rest=make_rest(tmpl0, sid, src=(ring, 0.0), dst=None, tee=False, at_grade=set(), xs_sched=[(0, tmpl0['xs'])],
                                                  notes='side road carried across to the far slip roads'),
                                   pts=P_, L=Ls, ps=np.array([0.0, Ls]), pz=np.array([0.0, 0.0]))
            D['bulbs'].append((sid, True))
            P1, P2 = P, dict(rid=sid, which='start', ang=far, xs=tmpl0['xs'])
        else:
            best = None
            for i in range(len(plains)):
                for j in range(i + 1, len(plains)):
                    dev = abs(angdiff(plains[i]['ang'], plains[j]['ang']) - 180)
                    if best is None or dev < best[0]: best = (dev, i, j)
            P1, P2 = plains[best[1]], plains[best[2]]
            extra = [p for k, p in enumerate(plains) if k not in (best[1], best[2])]
            for p in extra:
                if min(angdiff(p['ang'], A['ang']), angdiff(p['ang'], B['ang'])) < 35: raise Fail('a side road runs too close alongside the dual carriageway')
        if abs(angdiff(P1['ang'], P2['ang']) - 180) > 40: raise Fail('the cross road bends too much here')
        if min(angdiff(P1['ang'], A['ang']), angdiff(P1['ang'], B['ang'])) < 55: raise Fail('the roads cross at too sharp an angle')
        roads = D['roads']
        remove_ring(D, ring)
        over = style != 'parclo'
        T = [through(D, ring, c, 0.0, A, B, DECK if over else 0.0, style), through(D, ring, c, 0.0, B, A, DECK if over else 0.0, style)]
        xr, xpath, sx = cross_road(D, ring, c, P1, P2, style)
        if not over:
            if min(sx, float(roads[xr]['L']) - sx) < 175: raise Fail('the cross road is too short to climb over the dual carriageway')
            raise_cross(D, xr, sx)
        xhw = 4.5 if roads[xr]['rest']['xs'] == 'tw2' else 7.5
        tmpl = roads[T[0]['rid']]['rest']; ramps = []
        xp = np.asarray(roads[xr]['pts'], float)
        for side_k, th in enumerate(T):
            fr, to = th['A'], th['B']
            pth = np.asarray(roads[th['rid']]['pts'], float); Lin, Lt = th['Lin'], th['Lt']
            u = unit(to['ang']) - unit(fr['ang']); u /= np.hypot(*u); n = left(u)
            def on_cross(dist):                      # the point on the cross road `dist` m from the centre, on this carriageway's side
                cand = [at(xp, sx + dist)[0], at(xp, sx - dist)[0]]
                return max(cand, key=lambda qq: float(np.dot(qq - c, n)))
            S0 = proj(pth, c); Lp = cum(pth)[-1]; xs_h = host_xs(D, th['rid'], S0)
            if style == 'parclo':
                s_off = S0 - 330 - MERGE_PAR - MERGE_TAPER          # the outer off-ramp leaves well before the loop comes in
                s_loop = S0 - 5 + MERGE_PAR + MERGE_TAPER            # loop on-ramp: its added lane starts at the bridge
                s_on_d = s_loop + 60 + MERGE_PAR + MERGE_TAPER       # outer on-ramp merges after the loop's lane has ended (rulebook C5)
            else:
                s_off = Lin - th['lc'] - 15 - MERGE_PAR - MERGE_TAPER
                s_on_d = Lin + Lt + th['lc'] + 15 + MERGE_PAR + MERGE_TAPER
            if s_off < 20 or s_on_d > Lp - 20: raise Fail('no room for proper slip roads on the dual carriageway')
            lead = lane_lead(pth, s_off, host_xs(D, th['rid'], s_off), True)
            tail = lane_lead(pth, s_on_d, host_xs(D, th['rid'], s_on_d), False)
            ed = xhw - 2.0
            if style == 'diamond':
                q = on_cross(95.0); a = q - u * ed; b = q + u * ed
                off = [tuple(a - u * 60), tuple(a)]; on = [tuple(b), tuple(b + u * 60)]
                ramps.append(dict(lead=lead, pts=off, radii=[90, 50], src=(th['rid'], 'at', s_off), dst=(xr, 'host', off[-1]), tee_end=True))
                ramps.append(dict(tail=tail, pts=on, radii=[50, 90], src=(xr, 'host', on[0]), dst=(th['rid'], 'at', s_on_d), tee=True))
            elif style == 'spui':
                q = on_cross(24.0); a = q - u * ed; b = q + u * ed
                off = [tuple(a - u * 55 + n * 30), tuple(a - u * 12), tuple(a)]; on = [tuple(b), tuple(b + u * 12), tuple(b + u * 55 + n * 30)]
                ramps.append(dict(lead=lead, pts=off, radii=[90, 40, 20], src=(th['rid'], 'at', s_off), dst=(xr, 'host', off[-1]), tee_end=True))
                ramps.append(dict(tail=tail, pts=on, radii=[20, 40, 90], src=(xr, 'host', on[0]), dst=(th['rid'], 'at', s_on_d), tee=True))
            else:   # parclo
                qo = on_cross(150.0); a = qo - u * ed
                off = [tuple(a - u * 185), tuple(a)]
                ramps.append(dict(lead=lead, pts=off, radii=[150, 110], src=(th['rid'], 'at', s_off), dst=(xr, 'host', off[-1]), tee_end=True))
                qd = on_cross(150.0); b = qd + u * ed
                on = [tuple(b), tuple(b + u * 90)]
                ramps.append(dict(tail=tail, pts=on, radii=[80, 150], src=(xr, 'host', on[0]), dst=(th['rid'], 'at', s_on_d), tee=True))
                # the loop (rulebook C6: radius 46-61 m): leaves the cross road just past the bridge, turns left through 270
                # degrees as one round loop and joins the dual carriageway as an added lane that runs on under the bridge
                tl = lane_lead(pth, s_loop, host_xs(D, th['rid'], s_loop), False)
                Ls = np.asarray(tl[0], float); lat_L = float(np.dot(Ls - c, n))
                ql = on_cross(lat_L + 2 * 48.0 + 6.0); b2 = ql - u * ed
                lat_b = float(np.dot(b2 - c, n)); Rl = (lat_b - lat_L) / 2.0
                if not 32.0 <= Rl <= 62.0: raise Fail('the loop would be the wrong size')
                u_b = float(np.dot(b2 - c, u))
                C_l = c + u * (u_b - Rl - 12.0) + n * (lat_L + Rl)      # loop centre, just before the cross road
                if float(np.dot(Ls - c, u)) < float(np.dot(C_l - c, u)) + 20: raise Fail('no room for the loop to come out')
                th_ = np.radians(np.arange(90.0, 270.1, 3.0))
                arc = [tuple(C_l + Rl * (math.cos(a_) * u + math.sin(a_) * n)) for a_ in th_]
                loop = [tuple(b2)] + arc
                ramps.append(dict(tail=tl, pts=loop, radii=[0.0] * (len(loop) - 2) + [0.0, 30.0], src=(xr, 'host', loop[0]), dst=(th['rid'], 'at', s_loop), tee=True))
        made = write_ramps(D, ramps, '%s%s_' % ({'diamond': 'DM', 'spui': 'SP', 'parclo': 'PC'}[style], ring), style, tmpl, ignore_close={xr})
        # any other side road meets the cross road at a T, between the bridge and the slip roads
        for p in extra:
            side = unit(p['ang'])
            cand = [at(xp, sx + 62.0)[0], at(xp, sx - 62.0)[0]]
            tgt = max(cand, key=lambda qq: float(np.dot(qq - c, side)))
            make_tee_kind(D, p, xr, ring, c, tgt, 'priority'); made.append(p['rid'])
        for m in made:
            for x, y in ((m, xr), (xr, m)): roads[x]['rest']['at_grade'] = set(roads[x]['rest'].get('at_grade') or set()) | {y}
        return made
    build.__name__ = 't_' + style
    return build

def t_dualcross(D, ring, c, R, arms, plains, ctx):
    """two dual carriageways crossing: the straighter, busier one goes over; slip roads off it meet the other dual carriageway's
    near carriageway at a T, and slip roads on leave it the same way"""
    if len(arms) != 4 or plains: raise Fail('needs two dual carriageways crossing')
    prs = opposite_pairs(arms, 40)
    if len(prs) < 2: raise Fail('the two dual carriageways do not run straight across')
    (_, i, j) = prs[0]; rest_ = [k for k in range(4) if k not in (i, j)]
    k1, k2 = rest_
    if abs(angdiff(arms[k1]['ang'], arms[k2]['ang']) - 180) > 40: raise Fail('the other dual carriageway bends too much')
    if min(angdiff(arms[k1]['ang'], arms[i]['ang']), angdiff(arms[k1]['ang'], arms[j]['ang'])) < 55: raise Fail('the roads cross at too sharp an angle')
    roads = D['roads']
    remove_ring(D, ring)
    A, B, C_, E_ = arms[i], arms[j], arms[k1], arms[k2]
    T = [through(D, ring, c, 0.0, A, B, DECK, 'interchange'), through(D, ring, c, 0.0, B, A, DECK, 'interchange')]
    X = [through(D, ring, c, 0.0, C_, E_, 0.0, 'interchange'), through(D, ring, c, 0.0, E_, C_, 0.0, 'interchange')]
    xids = [x['rid'] for x in X]
    tmpl = roads[T[0]['rid']]['rest']; ramps = []
    for th in T:
        fr, to = th['A'], th['B']
        pth = np.asarray(roads[th['rid']]['pts'], float); Lin, Lt = th['Lin'], th['Lt']
        u = unit(to['ang']) - unit(fr['ang']); u /= np.hypot(*u); n = left(u)
        s_off = Lin - th['lc'] - 15 - MERGE_PAR - MERGE_TAPER; s_on = Lin + Lt + th['lc'] + 15 + MERGE_PAR + MERGE_TAPER
        if s_off < 20 or s_on > cum(pth)[-1] - 20: raise Fail('no room for proper slip roads')
        lead = lane_lead(pth, s_off, host_xs(D, th['rid'], s_off), True)
        tail = lane_lead(pth, s_on, host_xs(D, th['rid'], s_on), False)
        def point_on(rid):
            xp = np.asarray(roads[rid]['pts'], float); s = proj(xp, c)
            cand = [at(xp, s + 95)[0], at(xp, s - 95)[0]]
            return max(cand, key=lambda qq: float(np.dot(qq - c, n)))
        before = min(xids, key=lambda rid: float(np.dot(point_on(rid) - c, u)))
        after = max(xids, key=lambda rid: float(np.dot(point_on(rid) - c, u)))
        if before == after: raise Fail('the other dual carriageway is not laid out across this one')
        a = point_on(before) - u * 5.5; b = point_on(after) + u * 5.5
        off = [tuple(a - u * 60), tuple(a)]; on = [tuple(b), tuple(b + u * 60)]
        ramps.append(dict(lead=lead, pts=off, radii=[90, 50], src=(th['rid'], 'at', s_off), dst=(before, 'host', off[-1]), tee_end=True))
        ramps.append(dict(tail=tail, pts=on, radii=[50, 90], src=(after, 'host', on[0]), dst=(th['rid'], 'at', s_on), tee=True))
    made = write_ramps(D, ramps, 'DX%s_' % ring, 'interchange', tmpl, ignore_close=set(xids))
    for m in made:
        for x in xids:
            roads[m]['rest']['at_grade'] = set(roads[m]['rest'].get('at_grade') or set()) | {x}
            roads[x]['rest']['at_grade'] = set(roads[x]['rest'].get('at_grade') or set()) | {m}
    return made


def t_overpass(D, ring, c, R, arms, plains, ctx):
    """the next interchange is too close (rulebook row 9): the dual carriageway simply bridges the cross road, no slip roads"""
    if len(arms) != 2 or len(plains) < 2: raise Fail('needs a dual carriageway and a road crossing it')
    A, B = arms
    if abs(angdiff(A['ang'], B['ang']) - 180) > 40: raise Fail('the dual carriageway bends too much here')
    best = None
    for i in range(len(plains)):
        for j in range(i + 1, len(plains)):
            dev = abs(angdiff(plains[i]['ang'], plains[j]['ang']) - 180)
            if best is None or dev < best[0]: best = (dev, i, j)
    if best[0] > 40: raise Fail('the cross road bends too much here')
    P1, P2 = plains[best[1]], plains[best[2]]
    extra = [p for k, p in enumerate(plains) if k not in (best[1], best[2])]
    if min(angdiff(P1['ang'], A['ang']), angdiff(P1['ang'], B['ang'])) < 55: raise Fail('the roads cross at too sharp an angle')
    roads = D['roads']
    remove_ring(D, ring)
    global NEED_SLIPS
    NEED_SLIPS = False
    try:
        T = [through(D, ring, c, 0.0, A, B, DECK, 'overpass'), through(D, ring, c, 0.0, B, A, DECK, 'overpass')]
    finally:
        NEED_SLIPS = True
    xr, xpath, sx = cross_road(D, ring, c, P1, P2, 'overpass', minlen=40.0)
    for t in T: roads[t['rid']]['rest']['notes'] = 'dual carriageway bridging a road (no slip roads: the next interchange is close)'
    made = []
    for p in extra:
        side = unit(p['ang']); cand = [at(xpath, sx + 45.0)[0], at(xpath, sx - 45.0)[0]]
        tgt = max(cand, key=lambda qq: float(np.dot(qq - c, side)))
        make_tee_kind(D, p, xr, ring, c, tgt, 'priority'); made.append(p['rid'])
    return made

def t_trumpet(D, ring, c, R, arms, plains, ctx):
    """a road that ends at the dual carriageway (rulebook row 3): it climbs over both carriageways and ends in a trumpet.
    Near side: a slip road off and one on, meeting the side road at T-junctions before it climbs. Far side: traffic coming off
    the far carriageway leaves on the left, passes under the bridge and loops 270 degrees up to the bridge end; traffic going
    onto it leaves the bridge end, swings round outside the loop and merges from the left."""
    if len(arms) != 2 or len(plains) != 1: raise Fail('needs a dual carriageway and one road ending at it')
    A, B = arms
    if abs(angdiff(A['ang'], B['ang']) - 180) > 40: raise Fail('the dual carriageway bends too much here')
    P = plains[0]
    if min(angdiff(P['ang'], A['ang']), angdiff(P['ang'], B['ang'])) < 45: raise Fail('the side road meets at too sharp an angle')
    if float(D['roads'][P['rid']]['L']) < 230: raise Fail('the side road is too short for a trumpet')
    roads = D['roads']; v = unit((P['ang'] + 180) % 360)      # from the side road's side towards the far side
    Ye, Rl = 80.0, 46.0
    remove_ring(D, ring)
    T = [through(D, ring, c, 0.0, A, B, 0.0, 'trumpet'), through(D, ring, c, 0.0, B, A, 0.0, 'trumpet')]
    def lat(t):
        p = np.asarray(roads[t['rid']]['pts'], float); q = p[int(np.argmin(np.hypot(*(p - c).T)))]
        return float(np.dot(q - c, v))
    far, near = max(T, key=lat), min(T, key=lat)
    # the side road carried across to the bridge end
    p0 = c + v * R; p1 = c + v * Ye
    sid = 'TS' + ring; P_ = Path(np.stack([np.linspace(p0[0], p1[0], 30), np.linspace(p0[1], p1[1], 30)], 1)).resample(2.0).p
    Ls = float(cum(P_)[-1]); tmpl0 = roads[P['rid']]['rest']
    roads[sid] = dict(rest=make_rest(tmpl0, sid, src=(ring, 0.0), dst=None, tee=False, at_grade=set(), xs_sched=[(0, tmpl0['xs'])],
                                     notes='trumpet: the side road on its bridge over the dual carriageway'),
                      pts=P_, L=Ls, ps=np.array([0.0, Ls]), pz=np.array([0.0, 0.0]))
    xr, xpath, sx = cross_road(D, ring, c, P, dict(rid=sid, which='start', ang=(P['ang'] + 180) % 360, xs=tmpl0['xs']), 'trumpet', minlen=25.0)
    d = roads[xr]; L = float(d['L'])
    if sx < 32 + 125 + 15: raise Fail('the side road is too short to climb over the dual carriageway')
    ps, pz = np.asarray(d['ps'], float), np.asarray(d['pz'], float)
    k = np.unique(np.concatenate([ps, np.arange(0.0, L, 5.0), [L]])); z = np.interp(k, ps, pz)
    t_ = np.clip(1 - ((sx - k) - 32.0) / 125.0, 0, 1); t_[k >= sx - 32] = 1.0
    d['ps'], d['pz'] = k, z + DECK * ss(t_)
    xp = np.asarray(d['pts'], float); E = xp[-1]
    tmpl = roads[T[0]['rid']]['rest']; ramps = []
    xhw = 4.5 if d['rest']['xs'] == 'tw2' else 7.5; ed = xhw - 2.0
    # near side: off and on like a diamond, meeting the side road 165 m out, before it starts to climb
    pth = np.asarray(roads[near['rid']]['pts'], float); u = unit(near['B']['ang']) - unit(near['A']['ang']); u /= np.hypot(*u)
    Lin, Lt = near['Lin'], near['Lt']; S0 = proj(pth, c)
    s_off = S0 - 60 - MERGE_PAR - MERGE_TAPER - 140; s_on = S0 + 60 + MERGE_PAR + MERGE_TAPER + 140
    if s_off < 20 or s_on > cum(pth)[-1] - 20: raise Fail('no room for proper slip roads on the near carriageway')
    q = at(xp, sx - 165.0)[0]; a = q - u * ed; b = q + u * ed
    ramps.append(dict(lead=lane_lead(pth, s_off, host_xs(D, near['rid'], s_off), True), pts=[tuple(a - u * 70), tuple(a)], radii=[100, 55],
                      src=(near['rid'], 'at', s_off), dst=(xr, 'host', tuple(a)), tee_end=True))
    ramps.append(dict(tail=lane_lead(pth, s_on, host_xs(D, near['rid'], s_on), False), pts=[tuple(b), tuple(b + u * 70)], radii=[55, 100],
                      src=(xr, 'host', tuple(b)), dst=(near['rid'], 'at', s_on), tee=True))
    # far side: the loop and the outer swing
    pf = np.asarray(roads[far['rid']]['pts'], float); uf = unit(far['B']['ang']) - unit(far['A']['ang']); uf /= np.hypot(*uf); nf = left(uf)
    if float(np.dot(nf, v)) < 0.5: raise Fail('the trumpet would face the wrong way')
    Sf = proj(pf, c)
    C_l = E + uf * (2.25 + Rl)
    entry = C_l - nf * Rl
    s_loff = Sf - 40 - MERGE_PAR - MERGE_TAPER - 60
    if s_loff < 20: raise Fail('no room for the loop slip road')
    lead = lane_lead(pf, s_loff, host_xs(D, far['rid'], s_loff), True)
    th = np.radians(np.arange(-90.0, 180.1, 3.0))
    arc = [tuple(C_l + Rl * (math.cos(a_) * uf + math.sin(a_) * nf)) for a_ in th]
    endp = E + uf * 2.25
    loop = dict(lead=lead, pts=[tuple(entry - uf * 25)] + arc + [tuple(endp)], radii=[80.0, 40.0] + [0.0] * len(arc),
                src=(far['rid'], 'at', s_loff), dst=(xr, 'end', tuple(endp)))
    swing_out = Ye + Rl + 30.0; ux = 2.25 + 2 * Rl + 50.0
    s_son = Sf + ux + 150 + MERGE_PAR + MERGE_TAPER
    if s_son > cum(pf)[-1] - 20: raise Fail('no room for the far merge')
    tail = lane_lead(pf, s_son, host_xs(D, far['rid'], s_son), False)
    st = E - uf * 2.25; O = c
    t0 = np.asarray(tail[0], float); lat_t = float(np.dot(t0 - O, nf))
    swing = dict(tail=tail, pts=[tuple(st), tuple(st + nf * (swing_out - Ye)), tuple(O + uf * ux + nf * swing_out), tuple(O + uf * ux + nf * lat_t)],
                 radii=[60.0, 60.0, 55.0, 30.0], src=(xr, 'end', tuple(st)), dst=(far['rid'], 'at', s_son))
    ramps += [loop, swing]
    made = write_ramps(D, ramps, 'TP%s_' % ring, 'trumpet', tmpl, ignore_close={xr})
    for m in made:
        for x, y in ((m, xr), (xr, m)): roads[x]['rest']['at_grade'] = set(roads[x]['rest'].get('at_grade') or set()) | {y}
    return made

def compact_too(fn):
    """where the dual carriageway's arm is short (the next junction is close), try again with a shorter climb and merge lane"""
    def go(D, *a):
        global LC, MERGE_PAR, MERGE_TAPER
        snap = copy.deepcopy(D)
        try:
            return fn(D, *a)
        except Fail as e:
            if 'too short' not in str(e) and 'no room' not in str(e): raise
            keep = (LC, MERGE_PAR, MERGE_TAPER); LC, MERGE_PAR, MERGE_TAPER = 110.0, 60.0, 75.0
            try:
                made = fn(snap, *a); D.clear(); D.update(snap); return made
            finally:
                LC, MERGE_PAR, MERGE_TAPER = keep
    return go

TYPES = [('diamond', compact_too(t_service('diamond')), 4), ('spui', compact_too(t_service('spui')), 4), ('parclo', t_service('parclo'), 4),
         ('overpass', t_overpass, 3), ('leftin', t_leftin, 4)]     # no roundabouts in any of them
INTERCHANGES = {'diamond', 'spui', 'parclo'}
SPACING = 650.0          # map metres between interchanges on one dual carriageway (slip roads of real length need it; map is squeezed 1:5)
PREFER = {'diamond': 0, 'spui': 0, 'parclo': 0, 'dualcross': 0, 'leftin': 0}



def clean_paths(D, report=None):
    """the original map has a few roads whose line doubles back on itself for a metre or two (a mapping slip); the car meets that
    as a fold of road surface. Drop the points that make a road turn back by more than 100 degrees."""
    n = 0
    for rid, d in D['roads'].items():
        p = np.asarray(d['pts'], float)
        changed = True
        while changed and len(p) > 3:
            changed = False
            t = np.diff(p, axis=0); L = np.hypot(*t.T)
            keep = np.ones(len(p), bool); keep[1:][L < 0.05] = False
            p = p[keep]; t = np.diff(p, axis=0); L = np.maximum(np.hypot(*t.T), 1e-9)
            cosang = (t[1:] * t[:-1]).sum(1) / (L[1:] * L[:-1])
            short = np.minimum(L[1:], L[:-1]) < 3.0
            bad = np.flatnonzero((cosang < -0.17) | ((cosang < 0.5) & short))   # turns of more than ~100 degrees, or 60 on a tiny step
            if len(bad):
                p = np.delete(p, bad[0] + 1, axis=0); changed = True; n += 1
        if len(p) != len(np.asarray(d['pts'])):
            Lnew = float(cum(p)[-1]); k = Lnew / max(float(d['L']), 1e-9)
            d['pts'] = p; d['ps'] = np.asarray(d['ps'], float) * k; d['L'] = Lnew
            if report is not None: report.append(dict(road=rid))
    return n

def fix_links(D, report=None):
    """every join must point at the spot where the two roads really meet: re-measure any join whose recorded spot is off"""
    roads = D['roads']; ring_ids = {q[0] for q in D['rings']}
    for rid, d in roads.items():
        p = np.asarray(d['pts'], float)
        for which, end in (('src', p[0]), ('dst', p[-1])):
            l = d['rest'].get(which)
            if not l or l[0] not in roads or l[0] in ring_ids or l[1] is None: continue
            hp = np.asarray(roads[l[0]]['pts'], float); ch = cum(hp); s = float(l[1])
            q = np.array([np.interp(s, ch, hp[:, 0]), np.interp(s, ch, hp[:, 1])])
            if np.hypot(*(q - end)) > 25:
                s2 = proj(hp, end); d['rest'][which] = (l[0], s2)
                if report is not None: report.append(dict(road=rid, end=which, joins=l[0], was=round(s, 1), now=round(s2, 1)))

def make_tee_kind(D, p, host, ring, c, tgt, kind):
    global JKIND
    JKIND = kind
    try: make_tee(D, p, host, ring, c, tgt)
    finally: JKIND = 'signal'

WIDER = {'tw2': 'tw4j', 'c2': 'c3'}     # a junction approach gains a lane (rulebook rows 10-12: turn lanes)

def plan_junctions(D, report=None):
    """the ordinary junctions that replaced roundabouts get traffic lights, stop lines, turn arrows and an extra lane on every
    approach (rulebook rows 10 and 12); left-in left-out and the side roads at interchanges keep a give-way line"""
    roads = D['roads']; J = D.pop('junctions', [])
    groups = []
    for j in J:
        for g in groups:
            if np.hypot(*(np.asarray(g['pt']) - j['pt'])) < 30: g['recs'].append(j); break
        else: groups.append(dict(pt=j['pt'], recs=[j]))
    windows = collections.defaultdict(list); n_sig = 0
    for g in groups:
        pt = np.asarray(g['pt'], float)
        sides = [r['side'] for r in g['recs'] if r['side'] in roads]
        if not sides: continue
        hosts = [r['host'] for r in g['recs'] if r['host'] in roads]
        if not hosts:
            cand = [(float(np.hypot(*(np.asarray(d['pts'], float) - pt).T).min()), rid) for rid, d in roads.items()
                    if d['rest'].get('xs') in ('tw2', 'tw4', 'c2', 'c3') and rid not in sides]
            if not cand or min(cand)[0] > 8: continue
            hosts = [min(cand)[1]]
        host = hosts[0]
        signal = all(r['kind'] == 'signal' for r in g['recs'])
        if not signal: continue
        n_sig += 1
        hd = roads[host]; hp = np.asarray(hd['pts'], float); sj = proj(hp, pt)
        hd['rest'].setdefault('signals', []).append([float(pt[0]), float(pt[1])])
        hxs = hd['rest'].get('xs')
        if hxs == 'tw2': windows[host].append((sj - 130.0, sj + 130.0))
        elif hxs == 'c2': windows[host].append((sj - 170.0, sj + 15.0))
        for sid in sides:
            sd = roads[sid]; sd['rest']['signal'] = True
            if sd['rest'].get('xs') == 'tw2' and float(sd['L']) > 140 and sd['rest'].get('tee'):
                windows[sid].append((-1.0, 70.0))
    # widen: each window becomes the wider cross-section with 40 m transitions either side
    for rid, ws in windows.items():
        d = roads[rid]; base = d['rest'].get('xs'); wide = WIDER.get(base)
        if not wide: continue
        L = float(d['L']); ws = sorted((max(0.0, a), min(L, b)) for a, b in ws)
        merged = []
        for a, b in ws:
            if merged and a <= merged[-1][1] + 60: merged[-1] = (merged[-1][0], max(merged[-1][1], b))
            else: merged.append((a, b))
        sched = [] if merged and merged[0][0] <= 0.5 else [(0, base)]
        for a, b in merged:
            sched.append((a if a > 0.5 else 0, wide, 40.0) if a > 0.5 else (0, wide))
            if b < L - 45: sched.append((b, base, 40.0))
        d['rest']['xs_sched'] = sched
    # a side road that now meets a wider road starts further out, at the new edge
    for rid, d in roads.items():
        r = d['rest']
        if not (r.get('tee') and r.get('signal')) or not r.get('src') or r['src'][0] not in roads: continue
        h = roads[r['src'][0]]
        if h['rest'].get('xs') not in WIDER or not any(len(e) > 1 and e[1] == WIDER[h['rest']['xs']] for e in h['rest'].get('xs_sched', [])): continue
        cut = 3.5 if h['rest']['xs'] == 'tw2' else 1.75
        p = np.asarray(d['pts'], float); cs = cum(p)
        if cs[-1] < cut + 60: continue
        k = int(np.searchsorted(cs, cut)); q = np.arange(cut, cs[-1], 2.0).tolist() + [cs[-1]]
        P = np.stack([np.interp(q, cs, p[:, 0]), np.interp(q, cs, p[:, 1])], 1)
        ps, pz = np.asarray(d['ps'], float), np.asarray(d['pz'], float)
        keep = ps > cut
        d['ps'] = np.concatenate([[0.0], ps[keep] - cut]); d['pz'] = np.concatenate([[float(np.interp(cut, ps, pz))], pz[keep]])
        d['pts'] = P; d['L'] = float(cum(P)[-1])
        link_remap(D, {rid: (rid, -cut, None)})
        r['src'] = (r['src'][0], proj(np.asarray(h['pts'], float), P[0]))
    if report is not None: report.append(dict(signalled=n_sig, widened=len(windows)))

def match_heights(D, report=None):
    """a road that joins another must arrive at that road's height: where the joined road is raised or lowered at the join
    (a bridge, a climb), ease the joining road's own height offset to meet it, so the car never meets a step"""
    roads = D['roads']; fixed = 0
    for rid, d in roads.items():
        if d['rest'].get('xs') == 'rail': continue
        for which in ('src', 'dst'):
            link = d['rest'].get(which)
            if not link or link[0] not in roads or link[1] is None: continue
            h = roads[link[0]]
            hz = float(np.interp(link[1] * (float(cum(np.asarray(h['pts'], float))[-1]) / max(float(h['L']), 1e-6)), h['ps'], h['pz']))
            ps, pz = np.asarray(d['ps'], float), np.asarray(d['pz'], float); L = float(d['L'])
            end_s = 0.0 if which == 'src' else L
            dz = hz - float(np.interp(end_s, ps, pz))
            if abs(dz) < 0.15: continue
            run = min(max(abs(dz) / 0.05, 60.0), L * 0.45)          # at most a 5 % slope to meet it
            k = np.unique(np.concatenate([ps, np.linspace(end_s, end_s + (run if which == 'src' else -run), 25)]))
            k = k[(k >= 0) & (k <= L)]
            z = np.interp(k, ps, pz)
            w = np.clip(1 - np.abs(k - end_s) / run, 0, 1); z = z + dz * ss(w)
            d['ps'], d['pz'] = k, z; fixed += 1
            if report is not None: report.append(dict(road=rid, end=which, joins=link[0], step_m=round(dz, 2)))
    return fixed

# ------------------------------------------------------------------------------------------------ driver
def candidates(D):
    hx, hy = D['frame'][4], D['frame'][5]
    out = []
    for q in D['rings']:
        rid, c, R = q[0], np.asarray(q[1], float), q[2]
        if q[3] != 'roundabout': continue
        if max(abs(c[0]) - hx, abs(c[1]) - hy) > -EDGE: continue
        cc, arms, plains = ring_arms(D, rid)
        out.append(((0 if len(arms) == 2 and len(plains) >= 2 else 1), -len(arms), rid))   # crossings that can take an interchange first
    return [r for *_, r in sorted(out)]

def run_block(path, report, used):
    D = pickle.load(gzip.open(path, 'rb')); block = os.path.basename(path)[:-5]
    built = []
    for ring in candidates(D):
        if ring not in D['roads']: continue
        c, arms, plains = ring_arms(D, ring)
        R = [q[2] for q in D['rings'] if q[0] == ring][0]
        fits = []
        plain = len(arms) < 2
        # no roundabouts left on their own: ordinary roads get a T-junction or crossroads; a dual carriageway gets an
        # interchange where one fits, otherwise an ordinary junction too
        near_ic = any(np.hypot(*(np.asarray(b['at'], float) - c)) < SPACING for b in built if b['type'] in INTERCHANGES)
        for name, fn, size in (PLAIN_TYPES if plain else TYPES):
            if plain and arms: continue
            if name in INTERCHANGES and near_ic:
                report['skipped'].append(dict(block=block, ring=ring, type=name, why='another interchange is closer than %d m' % SPACING)); continue
            T = copy.deepcopy(D)
            try:
                made = fn(T, ring, c, R, arms, plains, None)
                fits.append((used[name], -size, name, T, made))
            except Exception as e:
                report['skipped'].append(dict(block=block, ring=ring, type=name, why=repr(e)))
        if fits and fits[0][2] == 'overpass' and used['overpass'] > used['atgrade_dual']:
            fits = []
        if not fits:
            T = copy.deepcopy(D); ctx = {}
            try:
                made = t_atgrade(T, ring, c, R, arms, plains, ctx)
                name = 'crossroads' if ctx.get('label') == 'crossroads' else 'tjunction'
                if len(arms) >= 2: used['atgrade_dual'] += 1
                fits.append((0, 0, name, T, made))
            except Exception as e:
                report['skipped'].append(dict(block=block, ring=ring, type='junction', why=repr(e)))
        if not fits:
            used['kept_roundabout'] += 1; report['kept'] = report.get('kept', []) + [dict(block=block, ring=ring, at=[round(float(c[0])), round(float(c[1]))])]
            continue
        if plain: fits.sort(key=lambda f: (f[0], f[1]))
        else:
            fits.sort(key=lambda f: (f[2] not in INTERCHANGES, f[2] == 'leftin', f[0], f[1]))   # an interchange where one fits (least used type first)
        _, _, name, T, made = fits[0]
        D = T; used[name] += 1
        built.append(dict(block=block, ring=ring, type=name, at=[round(float(c[0])), round(float(c[1]))], arms=len(arms), plain_arms=len(plains), slips=len(made)))
    folds = []; clean_paths(D, folds)
    report.setdefault('folds_fixed', []).extend(dict(block=block, **x) for x in folds)
    jp = []; plan_junctions(D, jp)
    report.setdefault('junction_plan', []).extend(dict(block=block, **x) for x in jp)
    relinked = []; fix_links(D, relinked)
    report.setdefault('links_fixed', []).extend(dict(block=block, **x) for x in relinked)
    steps = []; match_heights(D, steps)
    report.setdefault('steps_fixed', []).extend(dict(block=block, **x) for x in steps)
    report['built'] += built
    return D, built


if __name__ == '__main__':
    BLOCKS, BACKUP, REPORT = sys.argv[1:4]
    DRY = len(sys.argv) > 4 and sys.argv[4] == 'dry'
    only = set(sys.argv[-1].split(',')) if len(sys.argv) > 4 and sys.argv[-1] != 'dry' else None
    files = sorted(glob.glob(os.path.join(BLOCKS, 'b_*.tile')))
    if only: files = [f for f in files if os.path.basename(f)[:-5] in only]
    report = dict(built=[], skipped=[]); used = collections.Counter({n: 0 for n, _, _ in TYPES + PLAIN_TYPES}); used['kept_roundabout'] = 0
    for f in files:
        D, built = run_block(f, report, used)
        if (built or report.get('steps_fixed') or report.get('folds_fixed')) and not DRY:
            os.makedirs(BACKUP, exist_ok=True)
            dst = os.path.join(BACKUP, os.path.basename(f))
            if not os.path.exists(dst): shutil.copy2(f, dst)
            with gzip.open(f, 'wb', compresslevel=6) as fh: pickle.dump(D, fh, protocol=pickle.HIGHEST_PROTOCOL)
        print(os.path.basename(f), len(built), dict(collections.Counter(b['type'] for b in built)))
    json.dump(report, open(REPORT, 'w'), indent=1, default=str)
    print('built', dict(used))
