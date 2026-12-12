"""Pull lakes, reservoirs, river areas, rivers, canals and dams out of OpenStreetMap country files.
usage: python -I -B -X utf8 extract_water.py <out folder> <country .osm.pbf> [more .osm.pbf ...]
       (on the PC the osmium reader is found in Downloads\\africa_osm_downloads\\wheel\\lib)
Writes water_<country>.json.gz per file; finished countries are skipped, so it is safe to run again.
Each file: {"areas": [[kind, name, outer ring [lon, lat, lon, lat ...], [inner rings]]],
            "lines": [[kind, name, width_m or 0, [lon, lat, ...]]],
            "dams":  [[name, [lon, lat, ...], closed 0/1]]}"""
import os, sys, gzip, json, math, time
WHEEL = os.path.join(os.path.expanduser('~'), 'Downloads', 'africa_osm_downloads', 'wheel', 'lib')
if os.path.isdir(WHEEL): sys.path.insert(0, WHEEL)
import osmium
LOG = [None]


def say(text):
    print(text, flush=True)
    if LOG[0]:
        with open(LOG[0], 'a', encoding='utf-8') as f: f.write(time.strftime('%H:%M:%S ') + text + '\n')

SKIP_WATER = {'wastewater', 'swimming_pool', 'fountain', 'reflecting_pool', 'basin', 'moat', 'fish_pass', 'pool', 'tank', 'sewage'}
MIN_AREA = 20000.0        # m2 of real ground: smaller ponds are left out
TOL = 0.00008             # degrees (about 9 m): points closer than this to a straight line are dropped


def simplify(pts, tol=TOL):
    """Douglas-Peucker on a list of (lon, lat)"""
    n = len(pts)
    if n < 3: return pts
    keep = [False] * n; keep[0] = keep[-1] = True; stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1: continue
        ax, ay = pts[a]; bx, by = pts[b]; dx, dy = bx - ax, by - ay; L = math.hypot(dx, dy)
        best, bi = -1.0, -1
        for i in range(a + 1, b):
            px, py = pts[i]
            d = abs(dx * (py - ay) - dy * (px - ax)) / L if L > 1e-12 else math.hypot(px - ax, py - ay)
            if d > best: best, bi = d, i
        if best > tol:
            keep[bi] = True; stack += [(a, bi), (bi, b)]
    return [p for p, k in zip(pts, keep) if k]


def ring_area_m2(pts):
    if len(pts) < 3: return 0.0
    lat0 = math.radians(sum(p[1] for p in pts) / len(pts))
    kx, ky = 111320.0 * math.cos(lat0), 110574.0
    s = 0.0
    for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1]):
        s += (x1 * kx) * (y2 * ky) - (x2 * kx) * (y1 * ky)
    return abs(s) / 2


def flat(pts):
    out = []
    for x, y in pts: out += [round(x, 5), round(y, 5)]
    return out


def width_of(tags):
    w = tags.get('width') or tags.get('est_width') or ''
    try: return max(0.0, min(400.0, float(w.replace('m', '').replace(',', '.').split(';')[0].strip())))
    except ValueError: return 0.0


def area_kind(tags):
    if tags.get('waterway') == 'dam' or tags.get('man_made') == 'dam': return 'dam'
    if tags.get('waterway') == 'riverbank': return 'river'
    if tags.get('landuse') == 'reservoir': return 'reservoir'
    if tags.get('natural') == 'water':
        w = tags.get('water', 'lake')
        if w in SKIP_WATER: return None
        return {'oxbow': 'lake', 'lagoon': 'lagoon', 'river': 'river', 'canal': 'river', 'stream': 'river', 'reservoir': 'reservoir',
                'pond': 'pond', 'lake': 'lake'}.get(w, 'lake')
    return None


def one(src, out):
    t = time.time()
    areas, lines, dams = [], [], []
    flt = osmium.filter.TagFilter(('natural', 'water'), ('landuse', 'reservoir'), ('waterway', 'riverbank'), ('waterway', 'river'),
                                  ('waterway', 'canal'), ('waterway', 'dam'), ('man_made', 'dam'))
    afl = osmium.filter.TagFilter(('natural', 'water'), ('landuse', 'reservoir'), ('waterway', 'riverbank'), ('waterway', 'dam'), ('man_made', 'dam'))
    fp = osmium.FileProcessor(src).with_locations().with_areas(afl).with_filter(flt)
    for o in fp:
        if o.is_area():
            tags = o.tags; kind = area_kind(tags)
            if kind is None: continue
            name = tags.get('name:en') or tags.get('name') or ''
            for outer in o.outer_rings():
                ring = [(n.lon, n.lat) for n in outer]
                if kind != 'dam' and ring_area_m2(ring) < MIN_AREA: continue
                ring = simplify(ring)
                if len(ring) < 4: continue
                inners = []
                for inner in o.inner_rings(outer):
                    ir = [(n.lon, n.lat) for n in inner]
                    if ring_area_m2(ir) >= MIN_AREA / 4:
                        ir = simplify(ir)
                        if len(ir) >= 4: inners.append(flat(ir))
                if kind == 'dam': dams.append([name, flat(ring), 1])
                else: areas.append([kind, name, flat(ring), inners])
        elif o.is_way():
            tags = o.tags; ww = tags.get('waterway')
            if ww in ('river', 'canal'):
                if tags.get('tunnel') in ('culvert', 'yes') or tags.get('intermittent') == 'yes' and ww != 'river': continue
                try: pts = [(n.lon, n.lat) for n in o.nodes]
                except osmium.InvalidLocationError: continue
                pts = simplify(pts)
                if len(pts) >= 2:
                    lines.append([ww + ('_dry' if tags.get('intermittent') == 'yes' or tags.get('seasonal') == 'yes' else ''),
                                  tags.get('name:en') or tags.get('name') or '', width_of(tags), flat(pts)])
            elif (ww == 'dam' or tags.get('man_made') == 'dam') and not o.is_closed():
                try: pts = [(n.lon, n.lat) for n in o.nodes]
                except osmium.InvalidLocationError: continue
                if len(pts) >= 2: dams.append([tags.get('name:en') or tags.get('name') or '', flat(simplify(pts, TOL / 4)), 0])
    with gzip.open(out + '.tmp', 'wt', encoding='utf-8') as f:
        json.dump(dict(areas=areas, lines=lines, dams=dams), f, separators=(',', ':'), ensure_ascii=False)
    os.replace(out + '.tmp', out)
    say('%s: %d water areas, %d rivers and canals, %d dams, %.1f MB (%.0f s)' % (os.path.basename(src), len(areas), len(lines), len(dams),
                                                                                os.path.getsize(out) / 1e6, time.time() - t))


if __name__ == '__main__':
    OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); LOG[0] = os.path.join(OUT, 'extract.log')
    if os.name == 'nt':
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)      # below normal
    for src in sys.argv[2:]:
        country = os.path.basename(src).split('-latest')[0]
        out = os.path.join(OUT, 'water_%s.json.gz' % country)
        if os.path.exists(out): say(country + ': already done'); continue
        if not os.path.exists(src): say(country + ': file not found, skipped'); continue
        say(country + ': reading...')
        try:
            one(src, out)
        except Exception as e:
            say('%s: FAILED %s' % (country, e))
    say('ALL DONE')
