"""Step 1: from the real data take only WHERE roads go, and tidy it with the agreed rules.
  keep motorway .. tertiary (no slip roads); join loose ends within 500 m, keep those that end at a place, cut the rest back;
  cut-off groups join within 2 km or go; everything close together is one junction; two carriageways are one road."""
import os, gzip, json, math, struct, zlib, heapq, collections
import numpy as np
import rails
from shapely.geometry import LineString, box
from scipy.spatial import cKDTree

RANK = dict(motorway=4, trunk=3, primary=2, secondary=1, tertiary=0)
MERGE = float(os.environ.get('MERGE', '1'))     # 1 = the real-scale distances; smaller on a squeezed map
ONE_PLACE, HIGHWAY_PLACE, SHORT = 300.0 * MERGE, 650.0 * MERGE, 420.0 * MERGE
JOIN, ISLAND_JOIN, AT_PLACE = 500.0, 2000.0, 1000.0
PINNED = set()


class Frame:
    def __init__(self, W, E, S, N):
        self.lon0, self.lat0 = (W + E) / 2, (S + N) / 2
        q = float(os.environ.get('SQUEEZE', '1'))
        self.mx, self.my = 111320.0 * math.cos(math.radians(self.lat0)) / q, 110574.0 / q
        self.hx, self.hy = (E - W) / 2 * self.mx, (N - S) / 2 * self.my
        self.win = (W, E, S, N)

    def xy(self, lon, lat):
        return np.array([(lon - self.lon0) * self.mx, (lat - self.lat0) * self.my])


def length(p):
    return float(np.hypot(*np.diff(p, axis=0).T).sum()) if len(p) > 1 else 0.0


def thin(p, tol):
    if len(p) < 3: return p
    a, b = p[0], p[-1]
    v = b - a
    n = math.hypot(*v)
    d = np.abs(v[0] * (p[:, 1] - a[1]) - v[1] * (p[:, 0] - a[0])) / n if n > 1e-6 else np.hypot(*(p - a).T)
    i = int(np.argmax(d))
    if d[i] <= tol: return np.array([a, b])
    return np.concatenate([thin(p[:i + 1], tol)[:-1], thin(p[i:], tol)])


def dense(p, step=20.0):
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    q = np.linspace(0, s[-1], max(2, int(s[-1] / step) + 1))
    return np.stack([np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])], 1)


def read_places(mapdata, F):
    out = []
    W, E, S, N = F.win
    for la in range(math.floor(S), math.floor(N) + 1):
        for lo in range(math.floor(W), math.floor(E) + 1):
            f = os.path.join(mapdata, 'names', '%s%02dE%03d.json' % ('N' if la >= 0 else 'S', abs(la), lo))
            if not os.path.exists(f): continue
            for lon, lat, kind, name in json.load(open(f, encoding='utf-8'))['places']:
                if kind <= 2 and W - 0.02 <= lon <= E + 0.02 and S - 0.02 <= lat <= N + 0.02: out.append((F.xy(lon, lat), kind, name))
    return out


def read_rail(mapdata, F):
    """the railway as a few long clean lines: yards and second tracks beside a kept line disappear"""
    W, E, S, N = F.win
    lines = []
    for la in range(math.floor(S) - 1, math.floor(N) + 2):
        for lo in range(math.floor(W) - 1, math.floor(E) + 2):
            f = os.path.join(mapdata, 'maplines', '%s%02dE%03d.bin' % ('N' if la >= 0 else 'S', abs(la), lo))
            if not os.path.exists(f): continue
            raw = open(f, 'rb').read()
            clon, clat = struct.unpack_from('<dd', raw, 4)
            o = 24
            for _ in range(struct.unpack_from('<I', raw, 20)[0]):
                detail, kind, whole, stored = struct.unpack_from('<BBII', raw, o)
                o += 10
                if detail == 0 and kind == 4:
                    data = zlib.decompress(raw[o:o + stored])
                    i = 0
                    while i + 2 <= len(data):
                        n = struct.unpack_from('<H', data, i)[0]
                        a = np.frombuffer(data, '<i2', n * 2, i + 2).reshape(n, 2).astype(float)
                        i += 2 + n * 4
                        if n >= 2:
                            p = np.stack([(clon + a[:, 0] / 30000.0 - F.lon0) * F.mx, (clat - a[:, 1] / 30000.0 - F.lat0) * F.my], 1)
                            lines.append(p)
                o += stored
    read_rail.raw = lines
    # chain pieces that meet end to end
    key = lambda q: (int(round(q[0] / 6)), int(round(q[1] / 6)))
    at = collections.defaultdict(list)
    for i, p in enumerate(lines):
        at[key(p[0])].append(i); at[key(p[-1])].append(i)
    used, chains = set(), []
    for i in sorted(range(len(lines)), key=lambda i: -length(lines[i])):
        if i in used: continue
        used.add(i)
        c = lines[i]
        for end in (1, 0):
            while True:
                tip = c[-1] if end else c[0]
                back = c[-2] if end else c[1]
                head = tip - back; head = head / (np.linalg.norm(head) or 1)
                best = None
                for j in at[key(tip)]:
                    if j in used: continue
                    q = lines[j] if np.linalg.norm(lines[j][0] - tip) <= np.linalg.norm(lines[j][-1] - tip) else lines[j][::-1]
                    d = q[min(len(q) - 1, 1)] - tip; d = d / (np.linalg.norm(d) or 1)
                    if float(head @ d) > 0.8 and (best is None or float(head @ d) > best[0]): best = (float(head @ d), j, q)
                if best is None: break
                used.add(best[1])
                c = np.concatenate([c, best[2][1:]]) if end else np.concatenate([best[2][::-1][:-1], c])
        chains.append(c)
    kept, pts = [], np.zeros((0, 2))
    for c in sorted(chains, key=lambda c: -length(c)):
        if length(c) < 1500: continue
        q = dense(c, 25.0)
        far = np.ones(len(q), bool) if not len(pts) else cKDTree(pts).query(q)[0] > 130.0
        edge = np.flatnonzero(np.diff(np.concatenate([[0], far.astype(np.int8), [0]])))
        for a, b in zip(edge[0::2], edge[1::2]):
            run = q[a:b]
            if length(run) < 1500: continue
            for cut in clip(run, F.hx, F.hy):
                if length(cut) < 120: continue
                kept.append(thin(cut, 25.0))
            pts = np.concatenate([pts, run])
    return kept


def clip(p, hx, hy):
    got = LineString(p).intersection(box(-hx, -hy, hx, hy))
    return [np.array(g.coords) for g in getattr(got, 'geoms', [got]) if g.geom_type == 'LineString' and not g.is_empty]


def read_graph(big, F):
    """node -> {node: (rank, one-way, lanes, name)}"""
    xy, adj = [], []
    ids = {}

    def node(p):
        k = (round(p[0], 6), round(p[1], 6))
        if k not in ids:
            ids[k] = len(xy); xy.append(F.xy(*p)); adj.append({})
        return ids[k]

    mx, my = F.hx + 1500, F.hy + 1500
    for w in json.load(gzip.open(big, 'rt', encoding='utf-8')):
        if w['hw'] not in RANK or w.get('drop'): continue
        pts = [F.xy(*p) for p in w['p']]
        if all(abs(p[0]) > mx or abs(p[1]) > my for p in pts): continue
        q = [node(p) for p in w['p']]
        try: lanes = int(float(w.get('lanes') or 0))
        except ValueError: lanes = 0
        one = w.get('one') in ('yes', '1', 'true', '-1') and w.get('junction') != 'roundabout'
        info = (RANK[w['hw']], one, lanes, w.get('name') or '')
        for a, b in zip(q, q[1:]):
            if a == b or abs(xy[a][0]) > mx or abs(xy[a][1]) > my: continue
            if b not in adj[a] or info[:1] > adj[a][b][:1]: adj[a][b] = info; adj[b][a] = info
    return xy, adj


KEEP_ALL = os.environ.get('KEEP_ALL') == '1'          # a block whose roads would all be cut away keeps them, dead ends and all


def apply_end_rules(xy, adj, places, F, log):
    P = lambda: np.array(xy)
    ptree = cKDTree(np.array([p[0] for p in places])) if places else None
    edge = lambda n: abs(xy[n][0]) > F.hx - 60 or abs(xy[n][1]) > F.hy - 60

    def add(a, b, info):
        if a != b: adj[a][b] = info; adj[b][a] = info

    def nearest_on_road(n, limit, banned, ahead=None):
        best = None
        for a in range(len(xy)):
            if not adj[a] or a in banned: continue
            if abs(xy[a][0] - xy[n][0]) > limit + 400 or abs(xy[a][1] - xy[n][1]) > limit + 400: continue
            for b in adj[a]:
                if b < a or b in banned: continue
                v = xy[b] - xy[a]; L2 = float(v @ v)
                t = 0.0 if L2 == 0 else float(np.clip((xy[n] - xy[a]) @ v / L2, 0, 1))
                c = xy[a] + v * t
                d = float(np.linalg.norm(c - xy[n]))
                if d > limit or (best and d >= best[0]): continue
                if ahead is not None and d > 30 and float((c - xy[n]) @ ahead) / d < math.cos(math.radians(100)): continue
                best = (d, a, b, c, t)
        return best

    def split(a, b, c, t):
        if t < 0.03: return a
        if t > 0.97: return b
        info = adj[a].pop(b); adj[b].pop(a)
        xy.append(c); adj.append({}); m = len(xy) - 1
        add(a, m, info); add(m, b, info)
        return m

    def reach(n, limit):
        dist, heap = {n: 0.0}, [(0.0, n)]
        while heap:
            d, a = heapq.heappop(heap)
            if d > dist[a] or d > limit: continue
            for b in adj[a]:
                nd = d + float(np.linalg.norm(xy[a] - xy[b]))
                if nd < dist.get(b, 1e18): dist[b] = nd; heapq.heappush(heap, (nd, b))
        return dist

    # cut-off groups first
    comp = [-1] * len(xy)
    groups = []
    for s in range(len(xy)):
        if comp[s] >= 0 or not adj[s]: continue
        stack, members = [s], [s]; comp[s] = len(groups)
        while stack:
            for b in adj[stack.pop()]:
                if comp[b] < 0: comp[b] = len(groups); stack.append(b); members.append(b)
        groups.append(members)
    km = [sum(float(np.linalg.norm(xy[a] - xy[b])) for a in g for b in adj[a]) / 2000 for g in groups]
    main = int(np.argmax(km))
    main_nodes = np.array(groups[main])
    mtree = cKDTree(P()[main_nodes])
    joined = dropped = 0
    for i, g in enumerate(groups):
        if i == main: continue
        if any(edge(n) for n in g) or KEEP_ALL: continue           # it carries on outside this window, or the block keeps everything
        d, j = mtree.query(P()[g])
        k = int(np.argmin(d))
        if d[k] <= ISLAND_JOIN:
            a, b = g[k], int(main_nodes[j[k]])
            add(a, b, next(iter(adj[a].values()))); joined += 1
        else:
            for n in g:
                for b in list(adj[n]): adj[b].pop(n, None)
                adj[n].clear()
            dropped += 1
    # loose ends
    stat = collections.Counter()
    for n in [n for n in range(len(xy)) if len(adj[n]) == 1]:
        if len(adj[n]) != 1 or edge(n): continue
        prev = next(iter(adj[n]))
        ahead = xy[n] - xy[prev]; ahead = ahead / (np.linalg.norm(ahead) or 1)
        banned = {a for a, d in reach(n, 1500).items() if d <= 1500}
        hit = nearest_on_road(n, JOIN, banned, ahead)
        if hit:
            d, a, b, c, t = hit
            m = split(a, b, c, t); add(n, m, next(iter(adj[n].values()))); stat['joined'] += 1
        elif ptree is not None and ptree.query(xy[n])[0] <= AT_PLACE:
            stat['kept at a place'] += 1
        elif KEEP_ALL:
            stat['kept (the block would be empty)'] += 1
        else:
            a = n
            while len(adj[a]) == 1:
                b = next(iter(adj[a])); adj[a].pop(b); adj[b].pop(a); a = b
            stat['cut back'] += 1
    log('cut-off groups: %d joined, %d removed | loose ends: %s' % (joined, dropped, dict(stat)))
    return dict(groups_joined=joined, groups_removed=dropped, **stat)


def simplify(xy, adj, F, log):
    ends = [n for n in range(len(xy)) if adj[n] and len(adj[n]) != 2]

    def is_high(n):
        return any(v[1] and v[0] >= 2 for v in adj[n].values())

    weight = {k: (max(v[0] for v in adj[k].values()), len(adj[k])) for k in ends}
    E = np.array([xy[k] for k in ends], float).reshape(-1, 2)     # no road ends in this square: none
    tree = cKDTree(E)
    place, centre = {}, []
    PINNED.clear()
    out = sorted([k for k in ends if abs(xy[k][0]) >= F.hx - 1.5 or abs(xy[k][1]) >= F.hy - 1.5],
                 key=lambda k: (round(float(xy[k][0])), round(float(xy[k][1]))))
    for k in out:                                              # the neighbouring block sees these same points
        if k in place: continue
        near = [q for q in out if q not in place and np.linalg.norm(xy[q] - xy[k]) < 60.0]
        for q in near: place[q] = len(centre)
        PINNED.add(len(centre))
        centre.append(np.mean([xy[q] for q in near], axis=0))
    for k in sorted(ends, key=lambda k: weight[k], reverse=True):
        if k in place: continue
        reach = HIGHWAY_PLACE if is_high(k) else ONE_PLACE
        near = [ends[i] for i in tree.query_ball_point(xy[k], reach) if ends[i] not in place]
        top = max(weight[q][0] for q in near)
        for q in near: place[q] = len(centre)
        main = [xy[q] for q in near if weight[q][0] == top and weight[q][1] > 1]
        centre.append(np.mean(main, axis=0) if main else xy[k].copy())

    chains, done = [], set()
    for k in ends:
        for n in adj[k]:
            if (k, n) in done: continue
            path, infos = [k, n], [adj[k][n]]
            done.add((k, n))
            while len(adj[path[-1]]) == 2 and path[-1] != k:
                nxt = [q for q in adj[path[-1]] if q != path[-2]]
                if not nxt: break
                infos.append(adj[path[-1]][nxt[0]]); path.append(nxt[0])
            done.add((path[-1], path[-2]))
            if path[-1] not in place: continue
            p = np.array([xy[q] for q in path])
            L = length(p)
            a, b = place[k], place[path[-1]]
            if a == b and L < 4 * HIGHWAY_PLACE: continue
            seg = np.hypot(*np.diff(p, axis=0).T)
            one = float(sum(s for s, i in zip(seg, infos) if i[1])) / (L or 1)
            lanes = max((i[2] if i[1] else i[2] // 2) for i in infos)
            both = float(sum(s for s, i in zip(seg, infos) if not i[1] and i[2] >= 4)) / (L or 1)
            rank = max(i[0] for i in infos)
            names = [i[3] for i in infos if i[3]]
            chains.append(dict(a=a, b=b, p=p, L=L, rank=rank, lanes=lanes, dual=(one > 0.6 and rank >= 2) or (both > 0.6 and rank >= 2),
                               name=max(set(names), key=names.count) if names else ''))

    edges = []
    for c in sorted(chains, key=lambda c: (-c['rank'], c['L'])):
        s = dense(c['p'], 30.0)
        m = s[len(s) // 2]
        twin = None
        for e in edges:
            if {c['a'], c['b']} == {e['a'], e['b']} and (max(c['L'], e['L']) < 1800 or np.hypot(*(e['p'] - m).T).min() < max(160.0, 0.25 * c['L'])):
                twin = e; break
        if twin is None: edges.append(c)
        else: twin['dual'] = twin['dual'] or c['dual']; twin['lanes'] = max(twin['lanes'], c['lanes'])

    def degrees():
        d = collections.Counter()
        for e in edges: d[e['a']] += 1; d[e['b']] += 1
        return d

    inside = lambda n: abs(centre[n][0]) < F.hx - 200 and abs(centre[n][1]) < F.hy - 200
    while True:
        d = degrees()
        drop = {id(e) for e in edges if e['L'] < 350 * MERGE and e['a'] != e['b'] and any(d[n] == 1 and inside(n) for n in (e['a'], e['b']))}
        if not drop: break
        edges = [e for e in edges if id(e) not in drop]

    def merge_through():
        nonlocal edges
        while True:
            inc = collections.defaultdict(list)
            for e in edges:
                inc[e['a']].append(e)
                if e['b'] != e['a']: inc[e['b']].append(e)
            for n, pair in inc.items():
                if n in PINNED or len(pair) != 2 or any(x['a'] == x['b'] for x in pair) or degrees()[n] != 2: continue
                e, f = pair
                if e['dual'] != f['dual'] and min(e['L'], f['L']) > 1200: continue      # a highway that really ends here
                ep = e['p'] if np.linalg.norm(e['p'][-1] - centre[n]) < np.linalg.norm(e['p'][0] - centre[n]) else e['p'][::-1]
                fp = f['p'] if np.linalg.norm(f['p'][0] - centre[n]) < np.linalg.norm(f['p'][-1] - centre[n]) else f['p'][::-1]
                long_ = e if e['L'] >= f['L'] else f
                new = dict(a=e['b'] if e['a'] == n else e['a'], b=f['b'] if f['a'] == n else f['a'], p=np.concatenate([ep, fp]),
                           L=e['L'] + f['L'], rank=long_['rank'], lanes=long_['lanes'], dual=long_['dual'], name=long_['name'])
                edges = [x for x in edges if x is not e and x is not f] + [new]
                break
            else:
                return

    merge_through()
    while True:                                                    # two junctions joined by a very short road are one
        d = degrees()
        short = [e for e in edges if e['a'] != e['b'] and np.linalg.norm(centre[e['a']] - centre[e['b']]) < SHORT and d[e['a']] > 1 and d[e['b']] > 1
                 and e['a'] not in PINNED and e['b'] not in PINNED]
        if not short: break
        e = min(short, key=lambda e: np.linalg.norm(centre[e['a']] - centre[e['b']]))
        top = lambda n: (max(x['rank'] + 10 * x['dual'] for x in edges if n in (x['a'], x['b'])), d[n])
        keep, gone = (e['a'], e['b']) if top(e['a']) >= top(e['b']) else (e['b'], e['a'])
        for x in edges:
            if x['a'] == gone: x['a'] = keep
            if x['b'] == gone: x['b'] = keep
        edges = [x for x in edges if not (x['a'] == x['b'] and x['L'] < 4 * HIGHWAY_PLACE)]

    def linked(a, b, without):
        seen, todo = {a}, [a]
        inc = collections.defaultdict(list)
        for x in edges:
            if x is without: continue
            inc[x['a']].append(x['b']); inc[x['b']].append(x['a'])
        while todo:
            for m in inc[todo.pop()]:
                if m == b: return True
                if m not in seen: seen.add(m); todo.append(m)
        return False

    def way(e):
        A, B = centre[e['a']], centre[e['b']]
        q = e['p']
        if np.linalg.norm(q[0] - A) > np.linalg.norm(q[-1] - A): q = q[::-1]
        return np.concatenate([[A], q[1:-1], [B]])

    cache = {id(e): dense(way(e), 25.0) for e in edges}
    for e in sorted(list(edges), key=lambda e: (e['rank'], -e['L'])):      # a road that only runs beside a bigger one is that road
        if e['a'] == e['b'] or e['a'] in PINNED or e['b'] in PINNED: continue
        p = cache[id(e)]
        others = [cache[id(x)] for x in edges if x is not e and x['rank'] >= e['rank']]
        if not others: continue
        if (cKDTree(np.concatenate(others)).query(p)[0] < max(45.0, 150 * MERGE)).mean() > 0.8 and linked(e['a'], e['b'], e):
            edges = [x for x in edges if x is not e]
    merge_through()
    loops = [e for e in edges if e['a'] == e['b']]
    edges = [e for e in edges if e['a'] != e['b']]
    for e in edges: e['p'] = way(e)
    used = sorted({n for e in edges for n in (e['a'], e['b'])})
    log('simplified: %d junction spots, %d roads, %.0f km (%d little loops dropped)' % (sum(1 for k, v in degrees().items() if v >= 3), len(edges),
                                                                                      sum(length(e['p']) for e in edges) / 1000, len(loops)))
    return {n: np.asarray(centre[n], float) for n in used}, edges


def load(big, mapdata, win, log=print):
    F = Frame(*win)
    places = read_places(mapdata, F)
    xy, adj = read_graph(big, F)
    rules = apply_end_rules(xy, adj, places, F, log)
    centre, edges = simplify(xy, adj, F, log)
    rail = read_rail(mapdata, F)
    rail = rails.mend(rail, read_rail.raw, F.hx, F.hy)
    log('railway: %d lines, %.0f km' % (len(rail), sum(length(r) for r in rail) / 1000))
    return F, places, centre, edges, rail, rules
