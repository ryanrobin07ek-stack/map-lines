"""Ground for half-degree squares, in the block format the game reads: Copernicus 90 m heights, 1:5 across and up.

usage: python terrain.py <blocks.txt> <shard> <shards> <out folder>
A line of blocks.txt is a square name; with " p" after it only its picture is made (the game has that ground already).
Out: <out>/blocks/<name>.bin and <out>/pictures/<name>.png (64 x 64 shaded relief, north up, sea see-through).

A square b_<ix>_<iy> covers longitude ix/2 .. ix/2 + 0.5 and latitude iy/2 .. iy/2 + 0.5.
File: "AFB1", u32 size, zlib(u32 json size, json, blobs).  Only the ground is filled in: no roads, rivers or water yet.
The ground is a grid in the square's own metres (1:5), heights above sea level divided by 5, in 0.25 m steps.
Heights: Copernicus DEM GLO-90 (c) DLR e.V. 2010-2014 and (c) Airbus Defence and Space GmbH 2014-2018, provided under
COPERNICUS by the European Union and ESA.  Contains modified Copernicus DEM data.
"""
import io
import json
import math
import os
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates

Image.MAX_IMAGE_PIXELS = None
PPD, SMOOTH_PX, SQUEEZE, GTOP = 1200, 1.5, 5.0, 1200.0
KX, KY, LON_REF = 111320.0 / 5.0, 110574.0 / 5.0, 33.75
HOST = "https://copernicus-dem-90m.s3.amazonaws.com"
CACHE = OrderedDict()


def tile(la, lo):
    """heights of the 1 degree tile (rows north to south, always 1200 x 1200), or None where there is none (sea)"""
    k = (la, lo)
    if k in CACHE:
        CACHE.move_to_end(k)
        return CACHE[k]
    name = "Copernicus_DSM_COG_30_%s%02d_00_%s%03d_00_DEM" % ("N" if la >= 0 else "S", abs(la), "E" if lo >= 0 else "W", abs(lo))
    url = "%s/%s/%s.tif" % (HOST, name, name)
    arr = False
    for attempt in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "map-terrain/1.0"}), timeout=120) as r:
                arr = np.asarray(Image.open(io.BytesIO(r.read())), dtype=np.float32)
            break
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                arr = None
                break
            time.sleep(5 * (attempt + 1))
        except Exception:
            time.sleep(5 * (attempt + 1))
    if arr is False:
        raise RuntimeError("could not get " + url)
    if arr is not None and arr.shape[1] != PPD:          # north of 50 degrees the tiles have fewer columns
        w = arr.shape[1]
        j = np.arange(PPD) * (w / PPD)
        a = np.minimum(j.astype(int), w - 1)
        b = np.minimum(a + 1, w - 1)
        t = (j - a).astype(np.float32)
        arr = arr[:, a] * (1 - t) + arr[:, b] * t
    CACHE[k] = arr
    while len(CACHE) > 8:
        CACHE.popitem(last=False)
    return arr


def mosaic(lon_a, lon_b, lat_a, lat_b, pad=30):
    """heights on the 1/1200 degree grid: row i is latitude (k1 - i) / 1200, column j longitude (m0 + j) / 1200"""
    m0 = int(math.floor(lon_a * PPD)) - pad
    m1 = int(math.ceil(lon_b * PPD)) + pad
    k0 = int(math.floor(lat_a * PPD)) - pad
    k1 = int(math.ceil(lat_b * PPD)) + pad
    A = np.zeros((k1 - k0 + 1, m1 - m0 + 1), np.float32)
    for la in range((k0 - 1) // PPD, (k1 - 1) // PPD + 1):
        for lo in range(m0 // PPD, m1 // PPD + 1):
            T = tile(la, lo)
            if T is None:
                continue
            ma, mb = max(m0, lo * PPD), min(m1, lo * PPD + PPD - 1)
            ka, kb = max(k0, la * PPD + 1), min(k1, (la + 1) * PPD)
            if ma <= mb and ka <= kb:
                A[k1 - kb:k1 - ka + 1, ma - m0:mb - m0 + 1] = T[(la + 1) * PPD - kb:(la + 1) * PPD - ka + 1, ma - lo * PPD:mb - lo * PPD + 1]
    A[~np.isfinite(A) | (A < -500)] = 0.0
    return A, m0, k1


def frame_of(block):
    ix, iy = [int(v) for v in block.split("_")[1:]]
    lon0, lat0 = ix * 0.5 + 0.25, iy * 0.5 + 0.25
    mx, my = KX * math.cos(math.radians(lat0)), KY
    return ix, iy, lon0, lat0, mx, my, mx * 0.25, my * 0.25


def picture(path, H, m0, k1, lon0, lat0):
    """a small shaded picture of the square, coloured by real height"""
    n = 64
    lons = lon0 - 0.25 + (np.arange(n) + 0.5) / n * 0.5
    lats = lat0 + 0.25 - (np.arange(n) + 0.5) / n * 0.5                  # north first
    LON, LAT = np.meshgrid(lons, lats)
    h = map_coordinates(H, [(k1 - LAT * PPD).ravel(), (LON * PPD - m0).ravel()], order=1, mode="nearest").reshape(n, n) * SQUEEZE
    south, east = np.gradient(h, 0.5 / n * 110574.0, 0.5 / n * 111320.0 * math.cos(math.radians(lat0)))
    lift = 3.0                                                            # exaggerated, so gentle hills still show
    nx_, ny_ = -east * lift, south * lift
    shade = np.clip((-0.5 * nx_ + 0.5 * ny_ + 0.707) / np.sqrt(nx_ ** 2 + ny_ ** 2 + 1.0), 0.0, 1.0)
    bright = 0.5 + 0.7 * shade
    stops = [0, 200, 600, 1200, 2200, 3500, 5200]
    colours = np.array([(188, 212, 164), (212, 222, 168), (230, 214, 160), (207, 174, 128), (172, 138, 112), (158, 148, 144), (250, 250, 250)])
    rgba = np.empty((n, n, 4), np.uint8)
    for c in range(3):
        rgba[..., c] = np.clip(np.interp(h, stops, colours[:, c]) * bright, 0, 255)
    rgba[..., 3] = np.where(np.abs(h) <= 0.5, 0, 255)
    Image.fromarray(rgba, "RGBA").save(path, optimize=True)


def make(block, out, picture_only=False):
    ix, iy, lon0, lat0, mx, my, hx, hy = frame_of(block)
    half = max(hx, hy) + 100
    cell = max(8.0, half / 650.0)
    x0, x1 = -(half + 160), half + 160
    n = int((x1 - x0) / cell) + 1
    xs = x0 + np.arange(n) * cell
    lon = lon0 + xs / mx
    lat = lat0 + xs / my
    A, m0, k1 = mosaic(float(lon[0]), float(lon[-1]), float(lat[0]), float(lat[-1]))
    H = gaussian_filter(A, SMOOTH_PX) / SQUEEZE
    picture(os.path.join(out, "pictures", block + ".png"), H, m0, k1, lon0, lat0)
    if picture_only:
        return float(H.max()) * SQUEEZE
    LON, LAT = np.meshgrid(lon, lat)
    fine = map_coordinates(H, [(k1 - LAT * PPD).ravel(), (LON * PPD - m0).ravel()], order=3, mode="nearest").reshape(n, n)
    f3 = 3
    g = n // f3
    ground = fine[:g * f3, :g * f3].reshape(g, f3, g, f3).mean(axis=(1, 3))
    q = np.round((ground + 0.0) / 0.25).astype(np.int32)
    qp = np.pad(q, ((1, 0), (1, 0)), mode="edge")
    pred = (q - (qp[1:, :-1] + qp[:-1, 1:] - qp[:-1, :-1])).astype(np.int32)
    pred[0, :] = np.diff(np.concatenate([[0], q[0]]))
    pred[1:, 0] = np.diff(q[:, 0])
    off = x0 + cell * (f3 - 1) / 2.0
    blobs = {"pts": b"", "z": b"", "hw": b"", "flags": b"", "ground": pred.astype(np.int32).tobytes(), "water": b"", "rivers": b""}
    table, at = {}, 0
    for k, v in blobs.items():
        table[k] = [at, len(v)]
        at += len(v)
    head = dict(version=5, block=block, ix=ix, iy=iy, frame=[lon0, lat0, mx, my, hx, hy],
                anchor=[(lon0 - LON_REF) * KX * math.cos(math.radians(lat0)), lat0 * KY], datum=GTOP, lon_ref=LON_REF, kx=KX, ky=KY,
                heights=1, grid=dict(x0=off, y0=off, cell=cell * f3, nx=g, ny=g, step=0.25, coding="plane"),
                wgrid=dict(x0=0.0, y0=0.0, cell=cell * 2, nx=0, ny=0), roads=[], rivers=[], dams=[], signals=[], labels=[], blobs=table)
    hj = json.dumps(head, separators=(",", ":")).encode("utf-8")
    payload = struct.pack("<I", len(hj)) + hj + b"".join(blobs.values())
    with open(os.path.join(out, "blocks", block + ".bin"), "wb") as f:
        f.write(b"AFB1" + struct.pack("<I", len(payload)) + zlib.compress(payload, 9))
    return float(ground.max()) * SQUEEZE


def one(args):
    line, out = args
    block, _, flag = line.partition(" ")
    try:
        return block, make(block, out, flag == "p"), None
    except Exception as e:
        return block, None, repr(e)


def main():
    listing, shard, shards, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    os.makedirs(os.path.join(out, "blocks"), exist_ok=True)
    os.makedirs(os.path.join(out, "pictures"), exist_ok=True)
    order = [line.strip() for line in open(listing) if line.strip()]          # already sorted: neighbours share tiles
    mine = order[shard * len(order) // shards:(shard + 1) * len(order) // shards]
    t0, bad = time.time(), []
    with ProcessPoolExecutor(os.cpu_count() or 1) as ex:
        for i, (block, top, err) in enumerate(ex.map(one, [(b, out) for b in mine], chunksize=8)):
            if err:
                bad.append(block)
                print("FAILED", block, err, flush=True)
            elif i % 100 == 0:
                print("%d/%d %s, highest %.0f m, %.0f s" % (i + 1, len(mine), block, top, time.time() - t0), flush=True)
    print("done %d, failed %d, %.0f s" % (len(mine) - len(bad), len(bad), time.time() - t0), flush=True)
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
