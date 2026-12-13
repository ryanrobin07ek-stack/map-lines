"""Step 2: the user's road kit v7 as ready-made pieces.  Pick a piece for every junction spot, place it there, run one
smooth road between pieces, solve heights with the kit's own solver and check it with the kit's own checker.
usage: python -I -B -X utf8 build_area.py <kit source> <big roads .json.gz> <map_data> <out folder> <name> <W> <E> <S> <N> <town|country>
Saves <out>/<name>.pkl (the road network, used by mesh3d.py), <out>/<name>/data.json and a report."""
import sys, os, json, math, pickle, collections, time
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
KIT, BIG, MAPDATA, OUT, NAME = sys.argv[1:6]
WIN = tuple(float(v) for v in sys.argv[6:10])
URBAN = sys.argv[10] == 'town'
sys.path[:0] = [HERE, KIT]
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
import shapely
from shapely.geometry import LineString
import layout
import net, geom, profile, junctions, features as FE, east as EA, fareast as FA
from geom import Path
from net import Road, D_CW, LANE, MEDIAN, half_width

D3 = MEDIAN / 2 + 1.0 + 1.5 * LANE
REACH = dict(cloverleaf=690.0, trumpet=640.0, roundabout_flyover=470.0, diamond=500.0, roundabout=125.0, tee=85.0, end=0.0, bend=0.0)
BIGONES = ('cloverleaf', 'trumpet', 'roundabout_flyover', 'diamond')
NICE = dict(cloverleaf='Cloverleaf', trumpet='Trumpet', roundabout_flyover='Roundabout flyover', diamond='Diamond', roundabout='Roundabout',
            tee='T-junction', end='Road ends at a place', bend='Bend')
t0 = time.time()
LOG = []


def log(msg):
    print(msg, flush=True); LOG.append(msg)


def unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else np.array([1.0, 0.0])


def left(v):
    return np.array([-v[1], v[0]])


F, places, centre, edges, rail, rules = layout.load(BIG, MAPDATA, WIN, log)


def soften(p, k=12):
    q = layout.dense(p, 10.0)
    for _ in range(3):
        k_ = min(k, (len(q) - 1) // 2)
        if k_ < 2: break
        pad = np.concatenate([2 * q[0] - q[1:k_ + 1][::-1], q, 2 * q[-1] - q[-k_ - 1:-1][::-1]])
        q = np.stack([np.convolve(pad[:, i], np.ones(2 * k_ + 1) / (2 * k_ + 1), 'valid') for i in (0, 1)], 1)
    return q


rail_met = rail
rail = [soften(p) for p in rail]
towns = np.array([p[0] for p in places if p[1] <= 1]) if any(p[1] <= 1 for p in places) else np.zeros((0, 2))


def urban_at(C):
    return URBAN or (len(towns) and float(np.hypot(*(towns - C).T).min()) < 1500)


# ================================================================================================ which piece goes where
def incident():
    inc = collections.defaultdict(list)
    for e in edges:
        inc[e['a']].append((e, 'a')); inc[e['b']].append((e, 'b'))
    return inc


def arm_dir(e, end, C):
    q = e['p'] if end == 'a' else e['p'][::-1]
    d = layout.dense(q, 20.0)
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(d, axis=0).T))])
    far = min(350.0, 0.7 * s[-1])
    return unit(np.array([np.interp(far, s, d[:, 0]), np.interp(far, s, d[:, 1])]) - C)


def angle_between(a, b):
    return math.degrees(math.acos(float(np.clip(a @ b, -1, 1))))


def straightest(arms, among):
    best = None
    for i in range(len(among)):
        for j in range(i + 1, len(among)):
            a = angle_between(arms[among[i]]['d'], arms[among[j]]['d'])
            if best is None or a > best[0]: best = (a, among[i], among[j])
    return best


def choose(n, arms):
    """-> (piece, [through pairs of arm numbers])"""
    C = centre[n]
    duals = [i for i, a in enumerate(arms) if a['e']['dual']]
    others = [i for i in range(len(arms)) if i not in duals]
    k = len(arms)
    if k == 1: return 'end', []
    if k == 2:
        if arms[0]['e']['dual'] == arms[1]['e']['dual']: return 'bend', [(0, 1)]
        return 'roundabout', []
    if k == 3 and not duals:
        t = straightest(arms, [0, 1, 2])
        side = [i for i in range(3) if i not in t[1:]][0]
        main = unit(arms[t[1]]['d'] - arms[t[2]]['d'])
        if t[0] > 135 and 50 < angle_between(arms[side]['d'], main) < 130: return 'tee', [(t[1], t[2])]
    return 'roundabout', []


def classify():
    inc = incident()
    J = {}
    for n, lst in inc.items():
        arms = [dict(e=e, end=end, d=arm_dir(e, end, centre[n])) for e, end in lst]
        piece, through = choose(n, arms)
        J[n] = dict(n=n, C=centre[n], arms=arms, piece=piece, through=through)
    return J


def contract(keep, gone, via):
    global edges
    edges = [e for e in edges if e is not via]
    for e in edges:
        if e['a'] == gone: e['a'] = keep; e['p'] = np.concatenate([[centre[keep]], e['p'][1:]])
        if e['b'] == gone: e['b'] = keep; e['p'] = np.concatenate([e['p'][:-1], [centre[keep]]])
    edges = [e for e in edges if e['a'] != e['b']]


def nearest_on(p, c):
    a, v = p[:-1], np.diff(p, axis=0)
    L2 = (v * v).sum(1); L2[L2 == 0] = 1.0
    s = np.clip(((c - a) * v).sum(1) / L2, 0, 1)
    q = a + v * s[:, None]
    d = np.hypot(*(q - c).T)
    i = int(np.argmin(d))
    return float(d[i]), i, q[i]


def absorb():
    """a road that runs through a junction it is not part of gets joined to it"""
    global edges
    count = 0
    for n in list(centre):
        if n in layout.PINNED: continue
        C = centre[n]
        mine = [e for e in edges if n in (e['a'], e['b'])]
        if not mine: continue
        has_dual = any(e['dual'] for e in mine)
        for e in list(edges):
            if n in (e['a'], e['b']): continue
            reach = 150.0 if (e['dual'] or has_dual) else 80.0
            p = e['p']
            if (p.min(0) - reach > C).any() or (p.max(0) + reach < C).any(): continue
            d, i, q = nearest_on(p, C)
            if d > reach or min(np.linalg.norm(q - centre[e['a']]), np.linalg.norm(q - centre[e['b']])) < 200: continue
            head, tail = p[1:i + 1], p[i + 1:-1]
            head = head[np.hypot(*(head - C).T) > 90]; tail = tail[np.hypot(*(tail - C).T) > 90]
            one = dict(e, b=n, p=np.concatenate([[centre[e['a']]], head, [C]]))
            two = dict(e, a=n, p=np.concatenate([[C], tail, [centre[e['b']]]]))
            one['L'], two['L'] = layout.length(one['p']), layout.length(two['p'])
            edges = [x for x in edges if x is not e] + [one, two]
            count += 1
    return count


def dedupe():
    """two roads between the same two junctions, close together, are one road"""
    global edges
    keep = []
    for e in sorted(edges, key=lambda e: (not e['dual'], -e['rank'], e['L'])):
        if e['a'] == e['b']: continue
        twin = False
        for k in keep:
            if {k['a'], k['b']} != {e['a'], e['b']}: continue
            mid = lambda p: layout.dense(p, 20.0)[len(layout.dense(p, 20.0)) // 2]
            if min(e['L'], k['L']) < 900 or np.linalg.norm(mid(e['p']) - mid(k['p'])) < 500: twin = True; break
        if not twin: keep.append(e)
    gone = len(edges) - len(keep)
    edges = keep
    return gone


def move_node(n, C):
    if n in layout.PINNED: return
    centre[n] = C
    for e in edges:
        if e['a'] == n: e['p'] = np.concatenate([[C], e['p'][1:]])
        if e['b'] == n: e['p'] = np.concatenate([e['p'][:-1], [C]])


def off_the_rail(J):
    """slide junctions sideways so the railway does not run through them"""
    clear = dict(roundabout=75.0, roundabout_flyover=95.0, tee=65.0, diamond=150.0, cloverleaf=120.0, trumpet=120.0, end=35.0, bend=30.0)
    count = 0
    for n, j in J.items():
        C = centre[n].copy(); moved = False
        need = clear[j['piece']]
        for _ in range(4):
            hit = None
            for p in rail:
                if (p.min(0) - need > C).any() or (p.max(0) + need < C).any(): continue
                d, i, q = nearest_on(p, C)
                if d < need - 1 and (hit is None or d < hit[0]): hit = (d, q, p[i + 1] - p[i])
            if hit is None: break
            d, q, along = hit
            away = (C - q) / d if d > 2 else left(unit(along))
            C = q + away * need; moved = True
        if moved and float(np.linalg.norm(C - centre[n])) < 220: move_node(n, C); count += 1
    return count


def cross_split():
    """roads that cross get a junction there"""
    global edges
    ls = [LineString(e['p']) for e in edges]
    tree_ = shapely.STRtree(ls)
    cuts = collections.defaultdict(list)
    made = []
    for i, line_ in enumerate(ls):
        for k in tree_.query(line_, predicate='intersects'):
            if k <= i: continue
            hit = line_.intersection(ls[k])
            for gm in getattr(hit, 'geoms', [hit]):
                if gm.geom_type != 'Point': continue
                C = np.array([gm.x, gm.y])
                if any(np.linalg.norm(centre[n] - C) < 150 for n in (edges[i]['a'], edges[i]['b'], edges[k]['a'], edges[k]['b'])): continue
                n = next((n for n in made if np.linalg.norm(centre[n] - C) < 150), None)
                if n is None:
                    n = max(centre) + 1; centre[n] = C; made.append(n)
                for m in (i, k):
                    if n not in [c[1] for c in cuts[m]]: cuts[m].append((float(ls[m].project(gm)), n))
    new = []
    for m, e in enumerate(edges):
        if m not in cuts: new.append(e); continue
        d = layout.dense(e['p'], 10.0)
        s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(d, axis=0).T))])
        marks = [(0.0, e['a'])] + sorted(cuts[m]) + [(float(s[-1]), e['b'])]
        for (s0, n0), (s1, n1) in zip(marks, marks[1:]):
            if n0 == n1: continue
            p = np.concatenate([[centre[n0]], d[(s > s0 + 40) & (s < s1 - 40)], [centre[n1]]])
            new.append(dict(e, a=n0, b=n1, p=p, L=layout.length(p)))
    edges = new
    return len(made)


a0 = absorb(); d0 = dedupe()
log('junctions added where roads cross: %d' % cross_split())
d0 += dedupe()
log('roads joined to a junction they ran through: %d | doubled roads removed: %d' % (a0, d0))
merged = 0
for turn in range(400):                              # a piece needs room: neighbours inside its footprint become part of it
    J = classify()
    inside = lambda C: abs(C[0]) < F.hx + 300 and abs(C[1]) < F.hy + 300
    worst = None
    for e in edges:
        a, b = J[e['a']], J[e['b']]
        if len(a['arms']) < 2 or len(b['arms']) < 2 or e['a'] in layout.PINNED or e['b'] in layout.PINNED: continue
        need = REACH[a['piece']] + REACH[b['piece']] + 60
        gap = float(np.linalg.norm(a['C'] - b['C']))
        if gap < need and (a['piece'] in BIGONES or b['piece'] in BIGONES or gap < 260):
            if worst is None or gap / need < worst[0]: worst = (gap / need, e, a, b)
    if worst is None: break
    _, e, a, b = worst
    rank = lambda j: (sum(x['e']['dual'] for x in j['arms']), max(x['e']['rank'] for x in j['arms']), len(j['arms']))
    keep, gone = (a, b) if rank(a) >= rank(b) else (b, a)
    contract(keep['n'], gone['n'], e); merged += 1
a1 = absorb(); d1 = dedupe()
moved = off_the_rail(classify())
a2 = absorb(); d2 = dedupe()
log('after merging: %d more joined, %d more doubled | junctions slid off the railway: %d' % (a1 + a2, d1 + d2, moved))
J = classify()

def still_linked(a, b, without):
    inc_ = collections.defaultdict(list)
    for x in edges:
        if x is not without: inc_[x['a']].append(x['b']); inc_[x['b']].append(x['a'])
    seen_, todo = {a}, [a]
    while todo:
        for m in inc_[todo.pop()]:
            if m == b: return True
            if m not in seen_: seen_.add(m); todo.append(m)
    return False


def over_full(j):
    arms = j['arms']
    if j['piece'] == 'roundabout' and len(arms) > 6: return list(range(len(arms)))
    if j['piece'] == 'roundabout_flyover':
        i, k = j['through'][0]
        main = unit(arms[i]['d'] - arms[k]['d'])
        for sign in (1, -1):
            side = [x for x in range(len(arms)) if x not in (i, k) and (float(left(main) @ arms[x]['d']) >= 0) == (sign > 0)]
            if len(side) > 2: return side
    return []


pruned = []
for turn in range(600):
    degree = collections.Counter()
    for e in edges: degree[e['a']] += 1; degree[e['b']] += 1
    victim = None
    for n, j in J.items():
        side = over_full(j)
        if not side: continue
        for x in sorted(side, key=lambda x: (j['arms'][x]['e']['dual'], j['arms'][x]['e']['rank'], -j['arms'][x]['e']['L'])):
            e = j['arms'][x]['e']
            other = e['b'] if e['a'] == n else e['a']
            if degree[other] >= 3 and still_linked(n, other, e): victim = e; break
        if victim is not None: break
    if victim is None: break
    pruned.append(victim)
    edges = [e for e in edges if e is not victim]
    J = classify()
crowded = sum(1 for j in J.values() if over_full(j))
log('roads dropped at over-full junctions: %d (%.0f km) | junctions still over-full: %d' % (len(pruned), sum(e['L'] for e in pruned) / 1000, crowded))

shrunk = collections.Counter()                       # two big pieces too close without a road between them: the lesser gets a roundabout
order = sorted([j for j in J.values() if j['piece'] in BIGONES], key=lambda j: (-sum(a['e']['dual'] for a in j['arms']), -len(j['arms'])))
placed = []
for j in order:
    if any(float(np.linalg.norm(j['C'] - p['C'])) < (REACH[j['piece']] + REACH[p['piece']]) * 0.8 for p in placed):
        shrunk[j['piece']] += 1; j['piece'] = 'roundabout'; j['through'] = []
    else:
        placed.append(j)
log('neighbouring junctions merged into one: %d | big pieces with no room, made roundabouts: %d %s' % (merged, sum(shrunk.values()), dict(shrunk)))


# ================================================================================================ ports: where roads leave each piece
def spread(angles, gap):
    """move angles apart until neighbours are at least gap apart, keeping their order"""
    n = len(angles)
    if n < 2: return np.array(angles, float)
    turn = 2 * math.pi
    a = np.mod(np.array(angles, float), turn)
    order = np.argsort(a)
    cut = int(np.argmax(np.diff(np.concatenate([a[order], [a[order][0] + turn]]))))
    order = np.roll(order, -(cut + 1))
    s = a[order].copy()
    s[s < s[0] - 1e-12] += turn
    gap = min(gap, turn / n * 0.95)
    blocks = []                                   # pool adjacent violators
    for v in s - np.arange(n) * gap:
        blocks.append([v, 1])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            v2, c2 = blocks.pop(); blocks[-1][0] += v2; blocks[-1][1] += c2
    fitted = np.concatenate([np.full(c, v / c) for v, c in blocks]) + np.arange(n) * gap
    out = np.empty(n); out[order] = fitted
    return out


for j in J.values():
    C, arms, piece = j['C'], j['arms'], j['piece']
    for a in arms: a['straight'] = None; a['ring'] = None; a['tee'] = None; a['dir'] = a['d']
    through = {i for pair in j['through'] for i in pair}
    if piece in ('diamond', 'roundabout_flyover', 'cloverleaf', 'trumpet', 'tee'):
        i, k = j['through'][0]
        main = unit(arms[i]['d'] - arms[k]['d'])                    # points towards arm i
        if piece == 'trumpet':
            stem = [x for x in range(len(arms)) if x not in (i, k)][0]
            if float(left(main) @ arms[stem]['d']) > 0: main, i, k = -main, k, i
        j['main'] = main; j['hw'] = (i, k)
        n = left(main)
        reach_a = {'diamond': 500.0, 'roundabout_flyover': 470.0, 'cloverleaf': 690.0, 'trumpet': 520.0, 'tee': 85.0}[piece]
        arms[i]['straight'] = (C + main * (640.0 if piece == 'trumpet' else reach_a), C); arms[i]['dir'] = main
        arms[k]['straight'] = (C - main * reach_a, C); arms[k]['dir'] = -main
        rest = [x for x in range(len(arms)) if x not in (i, k)]
        if piece == 'cloverleaf':
            u, v = j['through'][1]
            if float(n @ arms[u]['d']) < 0: u, v = v, u
            arms[u]['straight'] = (C + n * 690, C); arms[u]['dir'] = n
            arms[v]['straight'] = (C - n * 690, C); arms[v]['dir'] = -n
            j['cross'] = (u, v)
        elif piece == 'trumpet':
            x = rest[0]
            arms[x]['straight'] = (C - n * 470, C - n * 200); arms[x]['dir'] = -n
        elif piece == 'diamond':
            for x in rest:
                side = n if float(n @ arms[x]['d']) > 0 else -n
                arms[x]['straight'] = (C + side * 230, C); arms[x]['dir'] = side
        elif piece == 'tee':
            x = rest[0]
            side = n if float(n @ arms[x]['d']) > 0 else -n
            arms[x]['tee'] = side; arms[x]['dir'] = side
    if piece in ('roundabout', 'roundabout_flyover'):
        R = FA.R_RF if piece == 'roundabout_flyover' else (45.0 if any(a['e']['dual'] for a in arms) or len(arms) > 4 else 30.0)
        j['R'] = R
        spin = [i for i in range(len(arms)) if i not in through]
        angles = [math.atan2(arms[i]['d'][1], arms[i]['d'][0]) for i in spin]
        if piece == 'roundabout_flyover':
            base = math.atan2(j['main'][1], j['main'][0])           # keep ring arms away from the bridge and its slips
            angles = [base + (1 if math.sin(a - base) >= 0 else -1) * float(np.clip(abs(math.atan2(math.sin(a - base), math.cos(a - base))), math.radians(70), math.radians(110))) for a in angles]
        if piece == 'roundabout_flyover':                           # two fixed places on each side of the bridge
            base = math.atan2(j['main'][1], j['main'][0])
            rel = [math.atan2(math.sin(a - base), math.cos(a - base)) for a in angles]
            for sign in (1, -1):
                mine = sorted([x for x in range(len(rel)) if (rel[x] >= 0) == (sign > 0)], key=lambda x: abs(rel[x]))
                if len(mine) == 2:
                    angles[mine[0]] = base + sign * math.radians(70); angles[mine[1]] = base + sign * math.radians(110)
        gap = 42 if piece != 'roundabout_flyover' else 38
        for i, a in zip(spin, spread(angles, math.radians(gap))):
            u = np.array([math.cos(a), math.sin(a)])
            arms[i]['ring'] = u; arms[i]['dir'] = u


if len(sys.argv) > 11:
    for n in [int(v) for v in sys.argv[11].split(',')]:
        j = J[n]; base = math.atan2(j['main'][1], j['main'][0]) if 'main' in j else 0.0
        print('node', n, j['piece'], 'R', j.get('R'), [round(float(v)) for v in j['C']])
        for a in j['arms']:
            e = a['e']; o = e['b'] if a['end'] == 'a' else e['a']
            deg = lambda v: round(math.degrees(math.atan2(math.sin(math.atan2(v[1], v[0]) - base), math.cos(math.atan2(v[1], v[0]) - base))))
            print('    to', o, J[o]['piece'], 'dual' if e['dual'] else 'road', 'len', round(e['L']), 'real', deg(a['d']), 'ring', None if a['ring'] is None else deg(a['ring']))
    sys.exit()

# ================================================================================================ roads between the pieces
def partner(n, i):
    for a, b in J[n]['through']:
        if a == i: return b
        if b == i: return a
    return None


def arm_no(n, e, end):
    for i, a in enumerate(J[n]['arms']):
        if a['e'] is e and a['end'] == end: return i
    raise KeyError


def end_points(n, i):
    """the fixed bit of road inside the piece, listed from the inside outwards: [(point, ...)]"""
    j = J[n]; a = j['arms'][i]; C = j['C']
    if a['straight'] is not None:
        port, inner = a['straight']
        k = max(2, int(np.linalg.norm(port - inner) / 5.0) + 1)
        return list(inner + (port - inner) * (np.arange(k) / (k - 1))[:, None])
    if a['ring'] is not None:
        u, R = a['ring'], j['R']
        r = np.arange(R + 1.8, R + 91.0, 5.0)
        return list(C + u * r[:, None])
    if a['tee'] is not None:
        m = a['tee']
        host_half = half_width('tw2')[0]
        r = np.arange(host_half - 2.0, 80.0, 5.0)
        return list(C + m * r[:, None])
    return [C.copy()]


def radius_of(p, span=4):
    """turning radius at every sample of a line sampled about every 5 m"""
    d = np.diff(p, axis=0)
    h = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    out = np.full(len(p), 1e9)
    if len(h) <= span: return out
    seg = np.hypot(*d.T)
    s = np.concatenate([[0], np.cumsum(seg)])
    for i in range(len(h) - span):
        run = s[i + span] - s[i]
        turn = abs(h[i + span] - h[i])
        if turn > 1e-6: out[i + span // 2 + 1] = min(out[i + span // 2 + 1], run / turn)
    return out


def smooth_line(target, fixed, step, lam, rmin):
    """least bending line near the target that keeps the fixed samples exactly; where it still turns tighter than rmin,
    let it stray further from the real road there and try again"""
    n = len(target)
    if n < 5 or fixed.all(): return target
    D = sparse.diags([np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)], [0, 1, 2], shape=(n - 2, n)).tocsc()
    mu = np.full(n, (step / lam) ** 4)
    free = np.flatnonzero(~fixed); fix = np.flatnonzero(fixed)
    out = target.copy()
    for turn in range(9):
        A = (D.T @ D + sparse.diags(mu)).tocsr()
        rhs = mu[free, None] * target[free] - (A[free][:, fix] @ target[fix] if len(fix) else 0)
        out[free] = spsolve(A[free][:, free].tocsc(), rhs).reshape(len(free), 2)
        tight = np.flatnonzero(radius_of(out) < rmin)
        if not len(tight): break
        soft = np.zeros(n, bool)
        reach = int((60 + 30 * turn) / step)
        for i in tight: soft[max(0, i - reach):i + reach + 1] = True
        mu[soft] /= 6.0
    return out


def edge_line(e):
    """one edge as a smooth line from its piece at 'a' to its piece at 'b'"""
    a, b = J[e['a']], J[e['b']]
    ia, ib = arm_no(e['a'], e, 'a'), arm_no(e['b'], e, 'b')
    head, tail = end_points(e['a'], ia), end_points(e['b'], ib)[::-1]
    real = layout.dense(e['p'], 5.0)
    ra = max(float(np.linalg.norm(head[-1] - a['C'])) if len(head) > 1 else 0.0, 0.0)
    rb = max(float(np.linalg.norm(tail[0] - b['C'])) if len(tail) > 1 else 0.0, 0.0)
    keep = (np.hypot(*(real - a['C']).T) > ra * 1.3 + 45) & (np.hypot(*(real - b['C']).T) > rb * 1.3 + 45)
    mid = real[keep]
    start, stop = head[-1], tail[0]
    full = np.concatenate([[start], mid, [stop]]) if len(mid) else np.array([start, stop])
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(full, axis=0).T))])
    q = np.linspace(0, s[-1], max(3, int(s[-1] / 5.0) + 1))
    full = np.stack([np.interp(q, s, full[:, 0]), np.interp(q, s, full[:, 1])], 1)
    target = np.concatenate([np.array(head)[:-1], full, np.array(tail)[1:]])
    fixed = np.zeros(len(target), bool)
    fixed[:max(len(head), 2)] = True; fixed[-max(len(tail), 2):] = True
    line = smooth_line(target, fixed, 5.0, 170.0 if e['dual'] else 100.0, 220.0 if e['dual'] else 55.0)
    return line, len(head), len(tail)


lines = {id(e): edge_line(e) for e in edges}
seen = set()
routes = []                                           # each: dict(points, dual, lanes, rank, ends, passes)


def main_name(kinds):
    by = collections.Counter()
    for x in kinds: by[x['name']] += x['L']
    return by.most_common(1)[0][0]


def walk(e, end):
    """follow through pairs starting at the given end of e"""
    pts, passes, cur, cur_end = [], [], e, end
    kinds = []
    while True:
        seen.add(id(cur)); kinds.append(cur)
        line, nh, nt = lines[id(cur)]
        line = line if cur_end == 'a' else line[::-1]
        if pts:
            nh2 = nh if cur_end == 'a' else nt
            line = line[nh2 - 1:] if nh2 > 1 else line
            pts[-1] = pts[-1][:-1]
        pts.append(line)
        far = 'b' if cur_end == 'a' else 'a'
        n = cur[far]
        i = arm_no(n, cur, far)
        k = partner(n, i)
        if k is None: return pts, passes, kinds, (n, i)
        nxt = J[n]['arms'][k]
        if id(nxt['e']) in seen or nxt['e']['dual'] != cur['dual']: return pts, passes, kinds, (n, i)
        # the straight bit of this piece: from this arm's inner point to the next arm's inner point
        passes.append((n, i, k))
        cur, cur_end = nxt['e'], nxt['end']


def start_of(e, end):
    n = e[end]; i = arm_no(n, e, end); k = partner(n, i)
    return k is None or J[n]['arms'][k]['e']['dual'] != e['dual']


for e in sorted(edges, key=lambda e: (not e['dual'], -e['rank'])):
    for end in ('a', 'b'):
        if id(e) in seen or not start_of(e, end): continue
        n0 = e[end]; first = (n0, arm_no(n0, e, end))
        pts, passes, kinds, last = walk(e, end)
        line = np.concatenate(pts)
        step = np.concatenate([[1.0], np.hypot(*np.diff(line, axis=0).T)])
        line = line[step > 0.05]
        routes.append(dict(line=line, dual=e['dual'], lanes=max(x['lanes'] for x in kinds), rank=max(x['rank'] for x in kinds), ends=(first, last),
                           passes=passes, name=main_name(kinds)))
for e in edges:                                       # closed rings of through roads
    if id(e) not in seen:
        pts, passes, kinds, last = walk(e, 'a')
        routes.append(dict(line=np.concatenate(pts), dual=e['dual'], lanes=e['lanes'], rank=e['rank'], ends=((e['a'], arm_no(e['a'], e, 'a')), last), passes=passes, name=e['name']))
log('roads between pieces: %d (%d highway, %d normal)' % (len(routes), sum(r['dual'] for r in routes), sum(not r['dual'] for r in routes)))

def end_at_ring(line, n):
    # cut what goes on past the roundabout at the END of this line
    j = J[n]
    if j['piece'] != 'roundabout': return line, False
    q = layout.dense(line, 2.0)
    d = np.hypot(*(q - j['C']).T)
    far = np.flatnonzero(d > j['R'] + 40.0)
    if not len(far): return line, False
    near = np.flatnonzero((d <= j['R'] + 1.0) & (np.arange(len(q)) > far[0]))
    if not len(near) or near[0] >= len(q) - 15: return line, False
    return q[:near[0] + 1], True


def own_side(line, n, me):
    # bring the END of a trimmed line into the ring at least 60 degrees from every other road
    j = J[n]; C = j['C']; Rr = j['R']
    taken = []
    for o in routes:
        for end, idx in ((0, 0), (1, -1)):
            if o is not me and o['ends'][end][0] == n:
                q_ = layout.dense(o['line'], 2.0)
                v = q_[idx] - C
                taken.append(math.atan2(v[1], v[0]))
    q = layout.dense(line, 2.0)
    d = np.hypot(*(q - C).T)
    out = np.flatnonzero(d > Rr + 170.0)
    if not len(out): return line
    i = int(out[-1])
    P0 = q[i]; T0 = unit(q[i] - q[max(i - 10, 0)])
    pref = math.atan2(*(P0 - C)[::-1])
    gap = lambda a, b: abs((a - b + math.pi) % (2 * math.pi) - math.pi)
    free = [pref + math.radians(k) for k in range(-180, 181, 2) if all(gap(pref + math.radians(k), x) >= math.radians(60) for x in taken)]
    if not free: return line
    a = min(free, key=lambda a: gap(a, pref))
    u = np.array([math.cos(a), math.sin(a)])
    P3 = C + Rr * u
    h = float(np.linalg.norm(P3 - P0)) * 0.4
    P1 = P0 + T0 * h; P2 = P3 + u * h
    s = np.linspace(0, 1, 90)[:, None]
    curve = (1 - s) ** 3 * P0 + 3 * (1 - s) ** 2 * s * P1 + 3 * (1 - s) * s ** 2 * P2 + s ** 3 * P3
    return np.concatenate([q[:i], curve])


trimmed = 0
for r in routes:
    line, a = end_at_ring(r['line'], r['ends'][1][0])
    r['line'] = own_side(line, r['ends'][1][0], r) if a else line
    back, b = end_at_ring(r['line'][::-1], r['ends'][0][0])
    r['line'] = (own_side(back, r['ends'][0][0], r) if b else back)[::-1]
    trimmed += a + b
log('road ends trimmed so they stop at their roundabout: %d' % trimmed)

# ================================================================================================ side by side means apart
RAIL_HALF = max(half_width('rail'))
ROAD_HALF = max(half_width('tw2'))


def is_thika(r):
    return r['name'] in ('Thika Road', 'Thika Rd')


def route_half(r):
    if not r['dual']: return ROAD_HALF
    wide = is_thika(r)
    return (D3 if wide else D_CW) + max(half_width('c3' if wide else 'c2'))


def obstacles(list_, extra):
    Q, T, W = [], [], []
    fly = np.array([j['C'] for j in J.values() if j['piece'] in ('roundabout_flyover', 'diamond')])
    for r in list_:
        q = layout.dense(r['line'], 10.0)
        tn = np.gradient(q, axis=0); tn /= np.maximum(np.hypot(*tn.T), 1e-9)[:, None]
        w = np.full(len(q), route_half(r) + extra)
        if r['dual'] and len(fly): w[cKDTree(fly).query(q)[0] < 470] = np.maximum(w[0], 34.0 + extra)
        Q.append(q); T.append(tn); W.append(w)
    if not Q: return None
    Q = np.concatenate(Q)
    return cKDTree(Q), Q, np.concatenate(T), np.concatenate(W)


def push_aside(line, obst, keep_ends, min_run):
    if obst is None: return layout.dense(line, 10.0)                  # no road here to keep clear of
    tree_, Q, T, W = obst
    q = layout.dense(line, 10.0)
    for turn in range(3):
        tn = np.gradient(q, axis=0); tn /= np.maximum(np.hypot(*tn.T), 1e-9)[:, None]
        s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(q, axis=0).T))])
        d, k = tree_.query(q)
        dot = (T[k] * tn).sum(1)
        tq = T[k] * np.where(dot >= 0, 1.0, -1.0)[:, None]
        close = (d < W[k]) & (np.abs(dot) > math.cos(math.radians(25)))
        edge = np.flatnonzero(np.diff(np.concatenate([[0], close.astype(np.int8), [0]])))
        runs = []
        for a, b in zip(edge[0::2], edge[1::2]):
            if runs and s[a] - s[runs[-1][1] - 1] < 150: runs[-1][1] = b
            else: runs.append([a, b])
        mag = np.zeros(len(q)); V = np.zeros_like(q)
        for a, b in runs:
            if s[b - 1] - s[a] < min_run: continue
            idx = np.arange(a, b)
            nrm = np.stack([-tq[idx, 1], tq[idx, 0]], 1)
            off = ((q[idx] - Q[k[idx]]) * nrm).sum(1)
            side = 1.0 if off.sum() >= 0 else -1.0
            want = np.where(d[idx] < W[k[idx]] + 25, np.clip(W[k[idx]] - side * off, 0, 90), 0)
            for i, m, v in zip(idx, want, nrm * side):
                if m <= 0.5: continue
                env = np.maximum(m + 2.0 - 0.08 * np.abs(s - s[i]), 0)
                better = env > mag
                mag[better] = env[better]; V[better] = v
        if mag.max() <= 0: break
        shift = V * mag[:, None]
        pad = np.concatenate([np.repeat(shift[:1], 8, 0), shift, np.repeat(shift[-1:], 8, 0)])
        shift = np.stack([np.convolve(pad[:, i], np.ones(17) / 17, 'valid') for i in (0, 1)], 1)
        if keep_ends: shift *= np.clip((np.minimum(s, s[-1] - s) - 40) / 120.0, 0, 1)[:, None]
        q = q + shift
    return q


high = [r for r in routes if r['dual']]
if high:
    ob = obstacles(high, ROAD_HALF + 4.0)
    for r in routes:
        if not r['dual']: r['line'] = push_aside(r['line'], ob, True, 120.0)
if rail:
    ob = obstacles(routes, RAIL_HALF + 4.0)
    rail = layout.rails.rejoin(rail_met, [push_aside(p, ob, False, 90.0) for p in rail])

# ================================================================================================ heights: bridges over rail and over each other
for r in routes:
    r['L'] = LineString(r['line']); r['humps'] = []
    r['at'] = {}
    for n, i, k in r['passes']: r['at'][n] = float(r['L'].project(shapely.Point(J[n]['C'])))
for k, r in enumerate(routes):
    for n, s in r['at'].items():
        j = J[n]
        arms_here = [x for x in r['passes'] if x[0] == n]
        i = arms_here[0][1]
        if j['piece'] in ('diamond', 'roundabout_flyover') and i in j['hw']:
            lo, hi = (30.0, 250.0) if j['piece'] == 'diamond' else (80.0, 280.0)
            r['humps'].append((s - lo, s + lo, hi - lo))
        if j['piece'] == 'cloverleaf' and i in j['cross']: r['humps'].append((s - 60, s + 60, 210.0))
rail_l = [LineString(p) for p in rail]
problems = []


def spots(geom_):
    return [geom_] if geom_.geom_type == 'Point' else [q for g in getattr(geom_, 'geoms', []) for q in spots(g)]


rail_bridges = road_bridges = 0
tree = shapely.STRtree([r['L'] for r in routes])
rail_l = [LineString(p) for p in rail]


def span(top, other, reach, p):
    """the stretch of the upper road that has the other one under it"""
    part = top['L'].intersection(other.buffer(reach))
    pieces = [g for g in getattr(part, 'geoms', [part]) if g.geom_type == 'LineString' and not g.is_empty]
    if not pieces: s = float(top['L'].project(p)); return s - 20, s + 20
    g = min(pieces, key=lambda g: g.distance(p))
    v = [float(top['L'].project(shapely.Point(c))) for c in g.coords]
    return min(v) - 8, max(v) + 8


for rl in rail_l:
    for k in tree.query(rl, predicate='intersects'):
        r = routes[k]
        for p in spots(r['L'].intersection(rl)):
            s0, s1 = span(r, rl, route_half(r) + RAIL_HALF + 1, p); r['humps'].append((s0, s1, 210.0)); rail_bridges += 1
for k, r in enumerate(routes):
    for m in tree.query(r['L'], predicate='intersects'):
        if m <= k: continue
        o = routes[m]
        for p in spots(r['L'].intersection(o['L'])):
            C = np.array([p.x, p.y])
            shared = {r['ends'][0][0], r['ends'][1][0], *r['at']} & {o['ends'][0][0], o['ends'][1][0], *o['at']}
            if any(float(np.linalg.norm(C - J[n]['C'])) < max(110.0, J[n].get('R', 0) + 50) for n in shared): continue
            if r['dual'] or o['dual']: road_bridges += 1; continue
            top, low = (r, o) if (r['rank'], r['L'].length) >= (o['rank'], o['L'].length) else (o, r)
            s0, s1 = span(top, low['L'], route_half(top) + route_half(low) + 1, p); top['humps'].append((s0, s1, 210.0)); road_bridges += 1
def joined_without(r):
    adj_ = collections.defaultdict(set)
    for o in routes:
        if o is r: continue
        chain = [o['ends'][0][0]] + [p_[0] for p_ in o['passes']] + [o['ends'][1][0]]
        for u, v in zip(chain, chain[1:]): adj_[u].add(v); adj_[v].add(u)
    start, goal = r['ends'][0][0], r['ends'][1][0]
    seen_, todo = {start}, [start]
    while todo:
        for m in adj_[todo.pop()]:
            if m == goal: return True
            if m not in seen_: seen_.add(m); todo.append(m)
    return False


removed = kept_steep = 0
dips = []                                  # where a road has no room to climb, the railway goes under it instead
for r in routes:
    tight = [h for h in r['humps'] if h[0] < 205 or h[1] > r['L'].length - 205]
    if not tight: continue
    for s0, s1, _ in tight:
        p_ = r['L'].interpolate(min(max((s0 + s1) / 2, 0.0), r['L'].length))
        dips.append((np.array([p_.x, p_.y]), route_half(r) + 14.0))
    r['humps'] = [h for h in r['humps'] if h not in tight]
log('crossings where the railway dips under the road: %d' % len(dips))
log('roads removed because they could not climb gently: %d | short climbs that had to stay: %d' % (removed, kept_steep))
log('bridges added: %d over the railway, %d where roads cross without a junction' % (rail_bridges, road_bridges))


def height_keys(L, humps):
    spans = []
    for a, b, ramp in sorted(humps):
        if spans and a - ramp <= spans[-1][1] + spans[-1][2]:
            spans[-1] = [spans[-1][0], max(spans[-1][1], b), max(spans[-1][2], ramp)]
        else:
            spans.append([a, b, ramp])
    keys = [(0.0, 0.0)]
    for a, b, ramp in spans:
        a2, b2 = max(a, 0.0), min(b, L)
        if a - ramp > keys[-1][0] + 0.5: keys.append((a - ramp, 0.0))
        elif a < 1: keys[0] = (0.0, 6.6)
        keys.append((max(a2, keys[-1][0] + 0.1), 6.6)); keys.append((max(b2, keys[-1][0] + 0.1), 6.6))
        if b + ramp < L: keys.append((b + ramp, 0.0))
    if keys[-1][0] < L - 0.5: keys.append((L, keys[-1][1] if keys[-1][1] and spans and spans[-1][1] > L - 1 else 0.0))
    return keys


# ================================================================================================ build the kit roads
net.ROADS.clear(); FA.RINGS.clear(); FA.SPUI_IDS.clear(); FE.BULBS.clear()
R = net.ROADS
ring_of = {}
for n, j in J.items():
    if j['piece'] in ('roundabout', 'roundabout_flyover'):
        rid = 'RB%d' % n
        FA.ring(net.add, rid, j['C'], j['R'], 'roundabout'); ring_of[n] = rid

for k, r in enumerate(routes):
    base = Path(r['line']).resample(2.0)
    keys = height_keys(base.L, [(a * base.L / r['L'].length, b * base.L / r['L'].length, ramp) for a, b, ramp in r['humps']])
    if r['dual']:
        wide = is_thika(r)
        cid = ('SHr%d' if wide else 'M2r%d') % k
        D = D3 if wide else D_CW
        fwd = Path(base.p + base.n * D).resample(1.0); rev = Path((base.p - base.n * D)[::-1]).resample(1.0)
        zf = dict(keys=[(s * fwd.L / base.L, z) for s, z in keys])
        zr = dict(keys=[((base.L - s) * rev.L / base.L, z) for s, z in keys][::-1])
        a = net.add(Road(cid + 'F', fwd, 'c3' if wide else 'c2', 'dual', z=zf, rank=0, corridor=cid, side='F'))
        b = net.add(Road(cid + 'R', rev, 'c3' if wide else 'c2', 'dual', z=zr, rank=0, corridor=cid, side='R'))
        a.base_keys = b.base_keys = True
        a.rank = b.rank = 0.5
        r['ids'] = [a.id, b.id]; r['D'] = D
    else:
        p = base.resample(1.0)
        a = net.add(Road('Tr%d' % k, p, 'tw2', 'twolane', z=dict(keys=[(s * p.L / base.L, z) for s, z in keys]), rank=0))
        a.base_keys = True
        r['ids'] = [a.id]
    r['base'] = base


def host(rid, pt):
    return (rid, float(R[rid].path.project(np.asarray(pt, float))[0]))


route_at = collections.defaultdict(list)              # node -> [(route, arm, 'start'|'pass'|'end')]
for r in routes:
    for side, (n, i) in zip(('start', 'end'), r['ends']): route_at[n].append((r, i, side))
    for n, i, k in r['passes']: route_at[n].append((r, i, 'pass')); route_at[n].append((r, k, 'pass'))

for n, j in J.items():
    for r, i, side in route_at[n]:
        if side == 'pass': continue
        arm = j['arms'][i]
        road = R[r['ids'][0]]
        if arm['ring'] is not None:
            rb = ring_of[n]
            if r['dual']:
                f, b = R[r['ids'][0]], R[r['ids'][1]]
                if side == 'start': f.src = host(rb, f.path.p[0]); b.dst = host(rb, b.path.p[-1])
                else: f.dst = host(rb, f.path.p[-1]); b.src = host(rb, b.path.p[0])
            elif side == 'start': road.src = host(rb, road.path.p[0])
            else: road.dst = host(rb, road.path.p[-1])
        elif arm['tee'] is not None and not r['dual']:
            main_i = j['hw'][0]
            mains = [x for x in route_at[n] if x[1] == main_i]
            if mains:
                hid = mains[0][0]['ids'][0]
                if side == 'start': road.src = host(hid, road.path.p[0]); road.tee = True
                else: road.dst = host(hid, road.path.p[-1]); road.tee_end = True
        elif j['piece'] == 'end' and abs(j['C'][0]) < F.hx - 300 and abs(j['C'][1]) < F.hy - 300 and not r['dual']:
            FE.BULBS.append((road.id, side == 'end'))
        elif arm['straight'] is None and j['piece'] in ('bend',):
            pass


# ------------------------------------------------------------------------------------------------ the kit's own interchange designs
def template(piece):
    """call the kit's generator on a bare stage at the origin and hand back its roads"""
    saved = net.ROADS, FA.X7, FA.DM, FA.RF, FA.WEST_END, FA.EAST_EDGE, list(FA.RINGS), EA.TRUMPET, list(FE.BULBS)
    stage = {}
    net.ROADS = stage
    add = net.add
    straight = lambda a, b: Path(np.stack([np.linspace(a[0], b[0], 600), np.linspace(a[1], b[1], 600)], 1)).resample(1.0)
    try:
        if piece in ('diamond', 'roundabout_flyover'):
            FA.X7 = 0.0; FA.DM = np.array([0.0, 0.0]); FA.RF = np.array([0.0, 0.0]); FA.WEST_END, FA.EAST_EDGE = -230.0, 230.0
            net.corridor('M7', straight((0, 700), (0, -700)), 'x')
            keep = set(stage)
            (FA.diamond if piece == 'diamond' else FA.roundabout_flyover)(stage, add, FE)
        elif piece == 'cloverleaf':
            net.corridor('A', straight((-800, 0), (800, 0)), 'x'); net.corridor('B', straight((0, -800), (0, 800)), 'x')
            keep = set(stage)
            junctions.cloverleaf(stage, np.array([0.0, 0.0]), 'AF', 'BF', 'AR', 'BR')
        else:                                             # trumpet, in the kit's own turned frame
            EA.TRUMPET = np.array([0.0, 0.0]); D = D_CW
            for rid, a, b in (('M1R', (-D, -800), (-D, 800)), ('M1F', (D, 800), (D, -800)), ('M5F', (800, -D), (200, -D)), ('M5R', (200, D), (800, D))):
                add(Road(rid, straight(a, b), 'c2', 'x'))
            keep = set(stage)
            EA.trumpet(stage, add)
        made = {k: v for k, v in stage.items() if k not in keep}
        return made, stage
    finally:
        net.ROADS, FA.X7, FA.DM, FA.RF, FA.WEST_END, FA.EAST_EDGE = saved[:6]
        FA.RINGS[:] = saved[6]; EA.TRUMPET = saved[7]; FE.BULBS[:] = saved[8]


TEMPLATES = {p: template(p) for p in BIGONES}


def carriageways(n, i):
    """the two carriageways passing this arm of the piece, as (forward = driving towards the arm, backward)"""
    for r, k, side in route_at[n]:
        if k != i or not r['dual']: continue
        f, b = R[r['ids'][0]], R[r['ids'][1]]
        s, _ = f.path.project(J[n]['C'])
        _, t = f.path.at(min(max(s, 5.0), f.path.L - 5.0))
        if float(t @ J[n]['arms'][i]['dir']) < 0: f, b = b, f
        if side != 'pass':
            _, t = f.path.at(f.path.L / 2)
        return f, b, r
    return None


placed_count = collections.Counter(); failed = collections.Counter()
for n, j in J.items():
    piece = j['piece']
    if piece not in BIGONES:
        placed_count[piece] += 1; continue
    made, stage = TEMPLATES[piece]
    C, main = j['C'], j['main']
    nn = left(main)
    i, k = j['hw']
    got = carriageways(n, i)
    host_ids = {}
    if got is None:
        failed[piece] += 1; continue
    toward_i, away_i, route = got                          # toward_i drives along +main
    if piece in ('diamond', 'roundabout_flyover'):
        # template highway path runs towards -y, so its F carriageway runs along +main and x is to the left of main
        world = lambda p, ex=left(main), ey=-main: C + p[:, :1] * ex + p[:, 1:] * ey
        host_ids = {'M7F': toward_i.id, 'M7R': away_i.id}
        if piece == 'diamond':
            side_i = [x for x in range(len(j['arms'])) if x not in j['hw']][0]
            sides = [r for r, a, s in route_at[n] if a == side_i]
            if not sides: failed[piece] += 1; continue
            host_ids['R11'] = sides[0]['ids'][0]
        else:
            host_ids['RFR'] = ring_of[n]
        shift = (route['D'] - D_CW)
    elif piece == 'cloverleaf':
        world = lambda p, ex=main, ey=nn: C + p[:, :1] * ex + p[:, 1:] * ey
        u, v = j['cross']
        other = carriageways(n, u)
        if other is None: failed[piece] += 1; continue
        host_ids = {'AF': toward_i.id, 'AR': away_i.id, 'BF': other[0].id, 'BR': other[1].id}
        shift = 0.0
    else:
        # kit frame -> piece frame: (x, y) = (w_y, -w_x); then x along main, y to its left
        world = lambda p, ex=main, ey=nn: C + p[:, 1:] * ex + (-p[:, :1]) * ey
        stem_i = [x for x in range(len(j['arms'])) if x not in j['hw']][0]
        stem = [(r, side) for r, a, side in route_at[n] if a == stem_i and r['dual']]
        if not stem: failed[piece] += 1; continue
        r_s, side = stem[0]
        f, b = R[r_s['ids'][0]], R[r_s['ids'][1]]
        inbound, outbound = (b, f) if side == 'start' else (f, b)
        host_ids = {'M1R': toward_i.id, 'M1F': away_i.id, 'M5F': inbound.id, 'M5R': outbound.id}
        shift = 0.0
    names = {rid: 'J%d%s' % (n, rid) for rid in made if rid not in host_ids}
    full = dict(names, **host_ids)
    drop = {rid for rid in made if piece in ('diamond', 'roundabout_flyover') and rid in ('R11', 'R10W', 'R10E', 'RFR')}
    new = []
    for rid, t in made.items():
        if rid in drop: continue
        pts = t.path.p.copy()
        if shift and piece in ('diamond', 'roundabout_flyover'):
            pts[:, 0] = pts[:, 0] + np.sign(pts[:, 0]) * shift * np.clip((np.abs(pts[:, 0]) - 6) / 8, 0, 1) * (np.abs(pts[:, 0]) < 30)
        p = Path(world(pts)).resample(1.0)
        road = Road(names[rid], p, t.xs, 'ramp', rank=t.rank, z=dict(t.z), notes=t.notes)
        road.tee = t.tee; road.tee_end = getattr(t, 'tee_end', False)
        road.below = {full.get(x, x) for x in t.below}
        road.at_grade = {full.get(x, x) for x in t.at_grade}
        if t.src: road.src = (full.get(t.src[0]), p.p[0])
        if t.dst: road.dst = (full.get(t.dst[0]), p.p[-1])
        new.append(road)
    for road in new: net.add(road)
    for road in new:
        for attr in ('src', 'dst'):
            h = getattr(road, attr)
            if h is None: continue
            if h[0] not in R: setattr(road, attr, None); continue
            setattr(road, attr, host(h[0], h[1]))
        for x in road.at_grade:
            if x in R: R[x].at_grade = R[x].at_grade | {road.id}
    placed_count[piece] += 1

for k, p in enumerate(rail):
    pth = Path(p).resample(2.0)
    spans = []
    for pt, half in dips:
        s_, d_ = pth.project(pt)[:2]
        if abs(float(d_)) < 25.0: spans.append([float(s_) - half, float(s_) + half])
    spans.sort()
    low = []
    for a_, b_ in spans:
        if low and a_ - low[-1][1] < 660: low[-1][1] = max(low[-1][1], b_)
        else: low.append([a_, b_])
    keys = [(0.0, 0.0)]
    for a_, b_ in low:
        if a_ - 330 > keys[-1][0] + 1: keys.append((a_ - 330, 0.0))
        elif a_ < 1: keys[0] = (0.0, -6.6)
        keys.append((min(max(a_, keys[-1][0] + 0.1), pth.L - 0.2), -6.6))
        keys.append((min(max(b_, keys[-1][0] + 0.1), pth.L - 0.1), -6.6))
        if b_ + 330 < pth.L: keys.append((b_ + 330, 0.0))
    if keys[-1][0] < pth.L - 0.5: keys.append((pth.L, keys[-1][1] if low and low[-1][1] > pth.L - 1 else 0.0))
    rr = net.add(Road('RAIL%d' % k, pth, 'rail', 'railway', rank=0, z=dict(keys=keys)))
    rr.base_keys = True
log('pieces placed: %s' % {NICE[k]: v for k, v in sorted(placed_count.items())})
if failed: log('pieces that could not be fitted: %s' % dict(failed))

# ================================================================================================ heights and checks, with the kit's own code
boxes = {}
_overlap = profile.overlap_events


def overlap(A, B, sA, sB):
    for r in (A, B):
        if r.id not in boxes: boxes[r.id] = (*(r.path.p.min(0) - 25), *(r.path.p.max(0) + 25))
    a, b = boxes[A.id], boxes[B.id]
    if a[0] > b[2] or b[0] > a[2] or a[1] > b[3] or b[1] > a[3]: return []
    return _overlap(A, B, sA, sB)


profile.overlap_events = overlap
log('solving heights for %d road pieces, %.0f km ...' % (len(R), sum(r.path.L for r in R.values()) / 1000))
unsolved = []
profile.solve(R, log=lambda m: unsolved.append(m))
log('heights done in %.0f s' % (time.time() - t0))
bad = [c for c in profile.check(R) if not c['ok']]
at = lambda rid, s: [float(v) for v in R[rid].path.at(s)[0]]
for c in bad:
    p = at(c['a'], (c['sa'][0] + c['sa'][1]) / 2)
    if abs(p[0]) > F.hx or abs(p[1]) > F.hy: continue
    kinds = (R[c['a']].xs, R[c['b']].xs)
    problems.append(dict(x=p[0], y=p[1], what='road and rail in each other' if 'rail' in kinds else 'roads in each other', a=c['a'], b=c['b']))
for r in routes:
    base = r['base']
    if base.L < 40: continue
    s = np.arange(0, base.L, 5.0)
    p = np.stack([np.interp(s, base.s, base.p[:, 0]), np.interp(s, base.s, base.p[:, 1])], 1)
    h = np.unwrap(np.arctan2(*np.diff(p, axis=0).T[::-1]))
    if len(h) < 5: continue
    turn = np.abs(h[4:] - h[:-4]) / 20.0
    limit = 1 / (180.0 if r['dual'] else 45.0)
    over = turn > limit
    edge = np.flatnonzero(np.diff(np.concatenate([[0], over.astype(np.int8), [0]])))
    for a, b in zip(edge[0::2], edge[1::2]):
        q = p[min((a + b) // 2 + 2, len(p) - 1)]
        if abs(q[0]) > F.hx or abs(q[1]) > F.hy: continue
        problems.append(dict(x=float(q[0]), y=float(q[1]), what='bend too sharp', a=r['ids'][0], radius=round(1 / float(turn[a:b].max()))))
for rid, road in R.items():
    if road.xs == 'rail': continue
    s, z = road.prof.s, road.prof.z
    if len(s) < 6: continue
    g = np.abs(z[5:] - z[:-5]) / np.maximum(s[5:] - s[:-5], 1e-6)
    i = int(np.argmax(g))
    if g[i] > 0.075:
        p = at(rid, s[i])
        if abs(p[0]) <= F.hx and abs(p[1]) <= F.hy: problems.append(dict(x=p[0], y=p[1], what='too steep', a=rid, grade=round(float(g[i]) * 100, 1)))
count = collections.Counter(p['what'] for p in problems)
log('problems found: %s' % (dict(count) or 'none'))

# ================================================================================================ save
os.makedirs(os.path.join(OUT, NAME), exist_ok=True)
roads_out = []
for rid, road in R.items():
    n = max(2, int(road.path.L / (8.0 if road.xs != 'ramp' and road.xs != 'circ' else 5.0)) + 1)
    s = np.linspace(0, road.path.L, n)
    p = np.stack([np.interp(s, road.path.s, road.path.p[:, 0]), np.interp(s, road.path.s, road.path.p[:, 1])], 1)
    hl, hr = half_width(road.xs)
    kind = 'rail' if road.xs == 'rail' else 'ramp' if road.xs == 'ramp' else 'ring' if road.xs == 'circ' else 'dual' if road.xs in ('c2', 'c3') else 'road'
    z = road.prof(s)
    roads_out.append(dict(k=kind, w=round(hl + hr, 1), p=np.round(p).astype(int).ravel().tolist(), z=[int(v) for v in np.round(z)]))
junc = [dict(n=int(n), x=round(float(j['C'][0])), y=round(float(j['C'][1])), piece=j['piece'], name=NICE[j['piece']], arms=len(j['arms']))
        for n, j in J.items() if j['piece'] not in ('bend',) and abs(j['C'][0]) <= F.hx and abs(j['C'][1]) <= F.hy]
inw = lambda p: abs(p[0]) <= F.hx and abs(p[1]) <= F.hy
report = dict(name=NAME, size_km=[round(2 * F.hx / 1000, 1), round(2 * F.hy / 1000, 1)], rules=rules, merged=merged, no_room=dict(shrunk),
              pieces=dict(collections.Counter(j['piece'] for j in junc)), problems=dict(count),
              km=round(sum(r.path.L for r in R.values() if r.xs != 'rail') / 1000), log=LOG)
data = dict(window=[-F.hx, F.hx, -F.hy, F.hy], roads=roads_out, junctions=junc, problems=problems, report=report,
            places=[[nm, round(float(p[0])), round(float(p[1])), int(k)] for p, k, nm in places if inw(p) and (k <= 1 or URBAN)][:400])
json.dump(data, open(os.path.join(OUT, NAME, 'data.json'), 'w'), separators=(',', ':'))
pickle.dump(dict(roads=dict(R), rings=list(FA.RINGS), bulbs=list(FE.BULBS), junctions=junc, window=(F.hx, F.hy), frame=(F.lon0, F.lat0, F.mx, F.my)),
            open(os.path.join(OUT, NAME + '.pkl'), 'wb'), protocol=4)
json.dump(report, open(os.path.join(OUT, NAME + '_report.json'), 'w'), indent=1)
log('saved %s in %.0f s' % (NAME, time.time() - t0))
