"""Map data of one country, cut into half-degree squares and packed in 5 degree groups, for the block build.
usage: python extract.py <filtered .osm.pbf> <country> <out folder> <old|new>
       'old' = one of the 20 countries already in the game (its roads are treated exactly as before)
Out: <out>/g_<tx>_<ty>.json.gz  {roads: {square: [way]}, rail: {"lo,la": [flat]}, places: {"lo,la": [...]}, water: {square: {...}}}
     <out>/squares.json        {square: km of main road}
Map data (c) OpenStreetMap contributors (ODbL).
"""
import collections
import gzip
import json
import math
import os
import sys

STEP = 0.5
MARGIN = 0.02                     # degrees of water kept beyond a square (400 m in the game's 1:5 metres)
RANK = ("motorway", "trunk", "primary", "secondary", "tertiary")
PLACES = dict(city=0, town=1, village=2, suburb=2)


def block_of(lon, lat):
    return "b_%d_%d" % (math.floor(lon / STEP), math.floor(lat / STEP))


def group_of_block(block):
    ix, iy = [int(v) for v in block.split("_")[1:]]
    return ix // 10, iy // 10


def cut(points, step):
    """one line -> [(cell (i, j), points)], split exactly on the edges of cells `step` degrees wide"""
    out, run, cur = [], [], None
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        marks = [0.0, 1.0]
        for a, b in ((x0, x1), (y0, y1)):
            lo, hi = sorted((a, b))
            k = math.floor(lo / step) + 1
            while k * step < hi:
                marks.append((k * step - a) / (b - a))
                k += 1
        marks.sort()
        for u, v in zip(marks, marks[1:]):
            if v - u < 1e-12:
                continue
            p = [round(x0 + (x1 - x0) * u, 7), round(y0 + (y1 - y0) * u, 7)]
            q = [round(x0 + (x1 - x0) * v, 7), round(y0 + (y1 - y0) * v, 7)]
            cell = (math.floor((p[0] + q[0]) / 2 / step), math.floor((p[1] + q[1]) / 2 / step))
            if cell != cur:
                if len(run) > 1:
                    out.append((cur, run))
                run, cur = [p], cell
            run.append(q)
    if len(run) > 1:
        out.append((cur, run))
    return out


def flat(points):
    return [v for p in points for v in p]


def km_of(points):
    return sum(math.hypot((b[0] - a[0]) * 111.32 * math.cos(math.radians(a[1])), (b[1] - a[1]) * 110.57) for a, b in zip(points, points[1:]))


def split_water(water):
    """one country's water (extract_water.py's form) -> {square: {areas, lines, dams}}, each cut to the square and a margin"""
    from shapely.geometry import LineString, Polygon, box
    out = collections.defaultdict(lambda: dict(areas=[], lines=[], dams=[]))

    def squares(xs, ys):
        for ix in range(math.floor((min(xs) - MARGIN) / STEP), math.floor((max(xs) + MARGIN) / STEP) + 1):
            for iy in range(math.floor((min(ys) - MARGIN) / STEP), math.floor((max(ys) + MARGIN) / STEP) + 1):
                yield "b_%d_%d" % (ix, iy), box(ix * STEP - MARGIN, iy * STEP - MARGIN, (ix + 1) * STEP + MARGIN, (iy + 1) * STEP + MARGIN)

    def ring(coords):
        return [round(v, 5) for p in coords[:-1] for v in p]

    def pairs(a):
        return list(zip(a[0::2], a[1::2]))

    for kind, name, outer, inners in water["areas"]:
        xs, ys = outer[0::2], outer[1::2]
        inside = None
        shape = None
        if math.floor((min(xs) - MARGIN) / STEP) != math.floor((max(xs) + MARGIN) / STEP) or \
           math.floor((min(ys) - MARGIN) / STEP) != math.floor((max(ys) + MARGIN) / STEP):
            shape = Polygon(pairs(outer), [pairs(i) for i in inners])
            if not shape.is_valid:
                shape = shape.buffer(0)
        for block, window in squares(xs, ys):
            if shape is None:
                out[block]["areas"].append([kind, name, outer, inners])
                continue
            piece = shape.intersection(window)
            for part in getattr(piece, "geoms", [piece]):
                if part.geom_type != "Polygon" or part.is_empty:
                    continue
                out[block]["areas"].append([kind, name, ring(list(part.exterior.coords)), [ring(list(r.coords)) for r in part.interiors]])
    for kind, name, width, pts in water["lines"]:
        xs, ys = pts[0::2], pts[1::2]
        line = None
        for block, window in squares(xs, ys):
            if line is None:
                line = LineString(pairs(pts))
            piece = line.intersection(window)
            for part in getattr(piece, "geoms", [piece]):
                if part.geom_type == "LineString" and not part.is_empty and len(part.coords) > 1:
                    out[block]["lines"].append([kind, name, width, [round(v, 5) for p in part.coords for v in p]])
    for name, pts, closed in water["dams"]:
        for block, _ in squares(pts[0::2], pts[1::2]):
            out[block]["dams"].append([name, pts, closed])
    return dict(out)


def label(tags):
    return tags.get("name:en") or tags.get("int_name") or tags.get("name:latin") or tags.get("name") or ""


def read(src, old):
    import osmium
    roads = collections.defaultdict(list)       # square -> ways
    rail = collections.defaultdict(list)        # (lo, la) -> lines
    places = collections.defaultdict(list)
    km = collections.Counter()
    for o in osmium.FileProcessor(src).with_locations():
        t = o.tags
        if o.is_node():
            kind = PLACES.get(t.get("place"))
            if kind is not None and label(t):
                lon, lat = o.lon, o.lat
                places[(math.floor(lon), math.floor(lat))].append([round(lon, 6), round(lat, 6), kind, label(t)])
            continue
        if not o.is_way():
            continue
        hw = t.get("highway")
        is_rail = t.get("railway") == "rail" and not t.get("service")
        if hw not in RANK and not is_rail:
            continue
        p = [[round(n.lon, 6), round(n.lat, 6)] for n in o.nodes if n.location.valid()]
        if len(p) < 2:
            continue
        if is_rail:
            for cell, part in cut(p, 1.0):
                rail[cell].append(flat(part))
        if hw in RANK:
            name = label(t)
            # an elevated expressway runs on top of another road: left out, as on the Africa map (there every one was)
            drop = "expressway" in name.lower() and (old or t.get("bridge") not in (None, "no"))
            if drop:
                continue
            info = dict(hw=hw, name=name, one=t.get("oneway", ""), lanes=t.get("lanes", ""), junction=t.get("junction", ""))
            for cell, part in cut(p, STEP):
                block = "b_%d_%d" % cell
                roads[block].append(dict(info, p=flat(part)))
                km[block] += km_of(part)
    return roads, rail, places, km


def write_groups(out, roads, rail, places, water):
    os.makedirs(out, exist_ok=True)
    groups = collections.defaultdict(lambda: dict(roads={}, rail={}, places={}, water={}))
    for block, ways in roads.items():
        groups[group_of_block(block)]["roads"][block] = ways
    for block, found in water.items():
        groups[group_of_block(block)]["water"][block] = found
    for name, source in (("rail", rail), ("places", places)):
        for (lo, la), found in source.items():
            groups[(lo // 5, la // 5)][name]["%d,%d" % (lo, la)] = found
    for (tx, ty), data in groups.items():
        with gzip.open(os.path.join(out, "g_%d_%d.json.gz" % (tx, ty)), "wt", encoding="utf-8", compresslevel=6) as f:
            json.dump(data, f, separators=(",", ":"), ensure_ascii=False)
    return len(groups)


def main():
    src, country, out, age = sys.argv[1:5]
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "rules"))
    import extract_water
    os.makedirs(out, exist_ok=True)
    tmp = os.path.join(out, "water.tmp.gz")
    extract_water.one(src, tmp)
    with gzip.open(tmp, "rt", encoding="utf-8") as f:
        water = split_water(json.load(f))
    os.remove(tmp)
    roads, rail, places, km = read(src, age == "old")
    n = write_groups(out, roads, rail, places, water)
    with open(os.path.join(out, "squares.json"), "w") as f:
        json.dump(dict(country=country, old=age == "old", km={b: round(v, 2) for b, v in km.items()}), f, separators=(",", ":"))
    print(country, "squares with roads:", len(roads), "| groups:", n, "| road km: %.0f" % sum(km.values()))


if __name__ == "__main__":
    main()
