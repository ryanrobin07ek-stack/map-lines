"""Cuts one OpenStreetMap country file (already filtered by osmium) down to what a 2D map needs, in tiles.

usage: python cut.py <filtered.osm.pbf> <out folder>

Record (little-endian): u8 class, u8 kind (0 line, 1 area, 2 place), u16 name bytes, name (UTF-8),
u32 points, then int32 lon,lat pairs in 1e-5 degrees: the first as it is, the rest as differences.
Map data (c) OpenStreetMap contributors, ODbL.
"""
import array
import json
import math
import os
import struct
import sys
import time

import osmium
from shapely.geometry import LineString

ROADS = {"motorway": 1, "trunk": 2, "primary": 3, "secondary": 4, "tertiary": 5,
         "motorway_link": 6, "trunk_link": 7, "primary_link": 8, "secondary_link": 9, "tertiary_link": 10}
RAIL = {"rail": 11, "narrow_gauge": 11, "light_rail": 12, "subway": 12}
WATER = {"river": 20, "canal": 21}
AREAS = {"residential": 30, "industrial": 31, "commercial": 32, "retail": 33}
PLACES = {"city": 40, "town": 41, "village": 42}

# name, tile size in degrees (0 = one tile), simplify in degrees, classes kept (None = all), smallest area km2
LEVELS = (("fine", 1, 0.0002, None, 0.03),
          ("mid", 5, 0.003, {1, 2, 3, 11, 20, 30, 31, 40, 41}, 1.0),
          ("world", 0, 0.02, {1, 2, 11, 40}, None))


def point(lon, lat):
    return (int(round(lon * 1e5)), int(round(lat * 1e5)))


def area_km2(pts):
    k = math.cos(math.radians(pts[0][1] / 1e5))
    twice = 0
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        twice += x0 * y1 - x1 * y0
    return abs(twice) / 2 * 1.11195e-3 * 1.11195e-3 * k


def name_of(tags):
    return tags.get("name:en") or tags.get("int_name") or tags.get("name") or ""


class Reader(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.lines = {}     # (class, name) -> list of point lists
        self.areas = []     # (class, km2, points)
        self.places = []    # (class, name, point)

    def node(self, n):
        cls = PLACES.get(n.tags.get("place"))
        if cls and n.location.valid():
            name = name_of(n.tags)
            if name:
                self.places.append((cls, name, point(n.location.lon, n.location.lat)))

    def way(self, w):
        tags = w.tags
        name = ""
        area = False
        cls = ROADS.get(tags.get("highway"))
        if cls:
            if cls <= 3:
                name = tags.get("ref") or ""
        else:
            cls = RAIL.get(tags.get("railway"))
            if cls:
                if tags.get("service"):
                    return                       # sidings and yards
            else:
                cls = WATER.get(tags.get("waterway"))
                if cls:
                    name = name_of(tags)
                else:
                    cls = AREAS.get(tags.get("landuse"))
                    area = True
        if not cls:
            return
        pts = []
        for nd in w.nodes:
            loc = nd.location
            if loc.valid():
                p = point(loc.lon, loc.lat)
                if not pts or p != pts[-1]:
                    pts.append(p)
        if area:
            if len(pts) >= 4 and pts[0] == pts[-1]:
                km2 = area_km2(pts)
                if km2 >= 0.03:
                    self.areas.append((cls, km2, pts))
        elif len(pts) >= 2:
            self.lines.setdefault((cls, name), []).append(pts)


def joined(ways):
    """ways that meet end to end, two at a point, become one line"""
    ends = {}
    for i, p in enumerate(ways):
        ends.setdefault(p[0], []).append(i)
        ends.setdefault(p[-1], []).append(i)
    used = [False] * len(ways)
    for i in range(len(ways)):
        if used[i]:
            continue
        used[i] = True
        chain = list(ways[i])
        for _ in range(2):                       # grow at the tail, turn round, grow again
            while True:
                tail = chain[-1]
                near = ends.get(tail, ())
                if len(near) != 2:
                    break
                nxt = near[0] if not used[near[0]] else near[1]
                if used[nxt]:
                    break
                used[nxt] = True
                p = ways[nxt]
                chain.extend(p[1:] if p[0] == tail else p[-2::-1])
            chain.reverse()
        yield chain


def simpler(pts, tol):
    if len(pts) <= 2:
        return pts
    out = [(int(round(x)), int(round(y))) for x, y in LineString(pts).simplify(tol, preserve_topology=False).coords]
    return out if len(out) >= 2 else [pts[0], pts[-1]]


def pieces(pts, size):
    """a line cut where it leaves a tile; the crossing step is in both tiles"""
    if not size:
        yield (0, 0), pts
        return
    key = (pts[0][0] // size, pts[0][1] // size)
    cur = [pts[0]]
    for i in range(1, len(pts)):
        p = pts[i]
        k = (p[0] // size, p[1] // size)
        cur.append(p)
        if k != key:
            yield key, cur
            cur = [pts[i - 1], p]
            key = k
    if len(cur) > 1:
        yield key, cur


def record(cls, kind, name, pts):
    raw = name[:80].encode("utf-8")
    a = array.array("i")
    px = py = 0
    for x, y in pts:
        a.append(x - px)
        a.append(y - py)
        px, py = x, y
    return struct.pack("<BBH", cls, kind, len(raw)) + raw + struct.pack("<I", len(pts)) + a.tobytes()


def main(src, out):
    t0 = time.time()
    reader = Reader()
    reader.apply_file(src, locations=True)
    print("read in %.0f s: %d line groups, %d areas, %d places" %
          (time.time() - t0, len(reader.lines), len(reader.areas), len(reader.places)), flush=True)
    tiles = {level[0]: {} for level in LEVELS}

    def put(level, key, data):
        tiles[level].setdefault(key, bytearray()).extend(data)

    km = {}
    for (cls, name), ways in reader.lines.items():
        for chain in joined(ways):
            for level, deg, tol, keep, _ in LEVELS:
                if keep is not None and cls not in keep:
                    continue
                line = simpler(chain, tol * 1e5)
                for key, part in pieces(line, deg * 100000):
                    put(level, key, record(cls, 0, name, part))
                if level == "fine":
                    k = math.cos(math.radians(line[0][1] / 1e5))
                    km[cls] = km.get(cls, 0.0) + sum(math.hypot((x1 - x0) * k, y1 - y0)
                                                     for (x0, y0), (x1, y1) in zip(line, line[1:])) * 1.11195e-3
    for cls, size, pts in reader.areas:
        for level, deg, tol, keep, least in LEVELS:
            if least is None or size < least or (keep is not None and cls not in keep):
                continue
            ring = simpler(pts, max(tol, 0.0003) * 1e5)
            if len(ring) >= 4:
                key = (ring[0][0] // (deg * 100000), ring[0][1] // (deg * 100000))
                put(level, key, record(cls, 1, "", ring))
    towns = []
    for cls, name, p in reader.places:
        for level, deg, tol, keep, _ in LEVELS:
            if keep is not None and cls not in keep:
                continue
            key = (p[0] // (deg * 100000), p[1] // (deg * 100000)) if deg else (0, 0)
            put(level, key, record(cls, 2, name, [p]))
        if cls <= 41:
            towns.append([name, p[0] / 1e5, p[1] / 1e5, cls])

    total = 0
    for level, _, _, _, _ in LEVELS:
        os.makedirs(os.path.join(out, level), exist_ok=True)
        for (x, y), data in tiles[level].items():
            with open(os.path.join(out, level, "%d_%d.bin" % (x, y)), "wb") as f:
                f.write(data)
            total += len(data)
    with open(os.path.join(out, "towns.json"), "w", encoding="utf-8") as f:
        json.dump(towns, f, ensure_ascii=False, separators=(",", ":"))
    stats = {"seconds": round(time.time() - t0), "MB": round(total / 1048576, 1),
             "road_km": round(sum(v for c, v in km.items() if c <= 10)), "rail_km": round(sum(v for c, v in km.items() if c in (11, 12))),
             "river_km": round(sum(v for c, v in km.items() if c >= 20)), "areas": len(reader.areas), "places": len(reader.places)}
    with open(os.path.join(out, "stats.json"), "w") as f:
        json.dump(stats, f)
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
