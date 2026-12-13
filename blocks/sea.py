"""Puts the sea into the finished squares: every cell of a square's water grid that lies in the sea gets water at level 0.
The squares themselves are not rebuilt; only their water grid changes, and only squares that reach the sea are written.

usage: python sea.py <water polygons .shp> <out folder>
env: ONLY=b_1_2,b_3_4   just those squares (to try it first)
     UPLOAD=<release>    send the changed squares there, in tar pieces
Sea areas: OpenStreetMap water polygons from osmdata.openstreetmap.de (c) OpenStreetMap contributors, ODbL.
"""
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tarfile
import time
import urllib.request
import zlib

import numpy as np
import shapefile
import shapely
from shapely.geometry import shape

REPO = os.environ.get("GITHUB_REPOSITORY", "ryanrobin07ek-stack/map-lines")
BLOCKS = "blocks1to5"
PER_TAR = 400


def gh(*args):
    return subprocess.run(["gh"] + list(args), capture_output=True, text=True)


def fetch(url, path):
    for attempt in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "map-sea"}), timeout=300) as r, open(path, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            return
        except Exception as e:
            err = e
            time.sleep(10 * (attempt + 1))
    raise RuntimeError("could not fetch %s: %s" % (url, err))


def assets():
    said = gh("api", "repos/%s/releases/tags/%s" % (REPO, BLOCKS), "--jq", ".id")
    said.check_returncode()
    listed = gh("api", "--paginate", "repos/%s/releases/%s/assets?per_page=100" % (REPO, said.stdout.strip()),
                "--jq", ".[] | .name + \" \" + .browser_download_url")
    listed.check_returncode()
    out = [line.split() for line in listed.stdout.split("\n") if line]
    return sorted((n, u) for n, u in out if n.startswith("blocks-") and n.endswith(".tar"))


def squares_box(names):
    """the 1-degree cells these squares touch, to keep only the sea near them"""
    cells = set()
    for n in names:
        ix, iy = [int(v) for v in n.split("_")[1:]]
        for dx in (-0.6, 0.0, 0.5, 1.1):
            for dy in (-0.6, 0.0, 0.5, 1.1):
                cells.add((math.floor(ix * 0.5 + dx), math.floor(iy * 0.5 + dy)))
    return cells


def load_sea(shp, cells):
    reader = shapefile.Reader(shp)
    polys = []
    for i in range(len(reader)):
        s = reader.shape(i)
        x0, y0, x1, y1 = s.bbox
        if any((cx, cy) in cells for cx in range(math.floor(x0), math.floor(x1) + 1) for cy in range(math.floor(y0), math.floor(y1) + 1)):
            polys.append(shape(s.__geo_interface__))
    return polys


def add_sea(data, polys, tree):
    """a square's file -> (new file, cells added), or (None, 0) if no sea reaches it"""
    raw = bytearray(zlib.decompress(data[8:]))
    jn = struct.unpack_from("<I", raw, 0)[0]
    head = json.loads(bytes(raw[4:4 + jn]).decode("utf-8"))
    lon0, lat0, mx, my = head["frame"][:4]
    wg = head["wgrid"]
    nx, ny = int(wg["nx"]), int(wg["ny"])
    xs = lon0 + (wg["x0"] + np.arange(nx) * wg["cell"]) / mx
    ys = lat0 + (wg["y0"] + np.arange(ny) * wg["cell"]) / my
    box = (xs[0], ys[0], xs[-1], ys[-1])
    near = tree.query(shapely.box(*box))
    if len(near) == 0:
        return None, 0
    lon, lat = np.meshgrid(xs, ys)
    wet = np.zeros(lon.shape, bool)
    for k in near:
        part = shapely.clip_by_rect(polys[k], box[0] - 0.001, box[1] - 0.001, box[2] + 0.001, box[3] + 0.001)
        if not part.is_empty:
            shapely.prepare(part)
            wet |= shapely.contains_xy(part, lon, lat)
    off, length = head["blobs"]["water"]
    at = 4 + jn + off
    grid = np.frombuffer(bytes(raw[at:at + length]), np.int32).reshape(ny, nx).copy()
    new = wet & (grid < 0)
    if not new.any():
        return None, 0
    grid[new] = 0                                            # sea level (the game's heights are metres above sea, shrunk)
    raw[at:at + length] = grid.tobytes()
    return b"AFB1" + struct.pack("<I", len(raw)) + zlib.compress(bytes(raw), 9), int(new.sum())


def main(shp, out):
    only = set(os.environ.get("ONLY", "").split(",")) - {""}
    upload = os.environ.get("UPLOAD", "")
    with open(os.path.join(os.path.dirname(os.path.abspath(out)) or ".", "plan.json")) as f:
        names = list(json.load(f)["new"])
    if only:
        names = [n for n in names if n in only]
    t0 = time.time()
    polys = load_sea(shp, squares_box(names))
    tree = shapely.STRtree(polys)
    print("sea pieces near the squares: %d (%d s)" % (len(polys), time.time() - t0), flush=True)
    os.makedirs(out, exist_ok=True)
    if upload and gh("release", "view", upload, "-R", REPO).returncode:
        gh("release", "create", upload, "-R", REPO, "-t", "Squares with the sea", "-n",
           "Squares that reach the sea, with it in their water grid. Map data (c) OpenStreetMap contributors, ODbL.").check_returncode()
    changed, pieces, cells, seen = [], 0, 0, 0

    def send():
        nonlocal changed, pieces
        if not changed:
            return
        name = os.path.join(out, "sea-%03d.tar" % pieces)
        with tarfile.open(name, "w") as tar:
            for block in changed:
                tar.add(os.path.join(out, block + ".bin"), arcname="blocks/%s.bin" % block)
                os.remove(os.path.join(out, block + ".bin"))
        if upload:
            gh("release", "upload", upload, name, "-R", REPO, "--clobber").check_returncode()
            os.remove(name)
        pieces += 1
        changed = []

    piece = os.path.join(out, "piece.tar")
    total = 0
    for name, url in assets():
        fetch(url, piece)
        with tarfile.open(piece) as tar:
            for m in tar.getmembers():
                block = m.name.split("/")[-1][:-4]
                if not (m.isfile() and m.name.startswith("blocks/") and m.name.endswith(".bin")) or (only and block not in only):
                    continue
                seen += 1
                data, n = add_sea(tar.extractfile(m).read(), polys, tree)
                if data is None:
                    continue
                with open(os.path.join(out, block + ".bin"), "wb") as f:
                    f.write(data)
                changed.append(block)
                cells += n
                total += 1
                if len(changed) >= PER_TAR:
                    send()
        os.remove(piece)
        print("%s done: %d squares looked at, %d reach the sea" % (name, seen, total), flush=True)
    send()
    print("SEA: %d squares looked at | %d got the sea | %d water cells added | %d pieces | %d s"
          % (seen, total, cells, pieces, time.time() - t0), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
