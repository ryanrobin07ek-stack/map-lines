"""One half-degree square from map data to the game's block file, by the Long Roads rules.

make_tile  layout by our rules (rules/layout.py) + the road kit (rules/build_fix.py, kit/) + packing (rules/pack.py)
finish     junctions with lights (rules/interchanges.py), water, real heights, export (rules/export_block.py)

The squeeze is 1:5 and the frame is the game's (scripts/geo.gd), so new squares line up with the old ones.
"""
import gzip
import json
import math
import os
import pickle
import shutil
import struct
import subprocess
import sys
import threading
import time
import zlib

import numpy as np

import dem

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "kit")
RULES = os.path.join(HERE, "rules")
PY = [sys.executable, "-I", "-B", "-X", "utf8"]
STEP = 0.5
DEM_LOCK = threading.Lock()          # the height tiles are shared by all workers


def window(block):
    ix, iy = [int(v) for v in block.split("_")[1:]]
    return ix * STEP, (ix + 1) * STEP, iy * STEP, (iy + 1) * STEP


def run(script, args, env, limit):
    p = subprocess.run(PY + [os.path.join(RULES, script)] + args, capture_output=True, text=True, env=env, timeout=limit)
    return p.returncode, p.stdout, p.stderr


def base_env():
    return dict(os.environ, SQUEEZE="5", MERGE="0.5", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", ROAD_KIT=KIT)


def write_mapdata(folder, block, rail, places):
    """places and railway lines in the form layout.py reads (names/<tile>.json, maplines/<tile>.bin)
    rail: {(lo, la): [flat lon, lat, lon, lat ...]}   places: {(lo, la): [[lon, lat, kind, name]]}"""
    os.makedirs(os.path.join(folder, "names"), exist_ok=True)
    os.makedirs(os.path.join(folder, "maplines"), exist_ok=True)
    for (lo, la), found in places.items():
        name = "%s%02dE%03d" % ("N" if la >= 0 else "S", abs(la), lo)
        with open(os.path.join(folder, "names", name + ".json"), "w", encoding="utf-8") as f:
            json.dump(dict(places=found), f, ensure_ascii=False)
    for (lo, la), lines in rail.items():
        name = "%s%02dE%03d" % ("N" if la >= 0 else "S", abs(la), lo)
        clon, clat = lo + 0.5, la + 0.5
        records = []
        for flat in lines:
            a = np.asarray(flat, float).reshape(-1, 2)
            xy = np.stack([(a[:, 0] - clon) * 30000.0, (clat - a[:, 1]) * 30000.0], 1)
            xy = np.clip(np.round(xy), -32767, 32767).astype("<i2")
            for start in range(0, len(xy) - 1, 60000):
                part = xy[start:start + 60001]
                records.append(struct.pack("<H", len(part)) + part.tobytes())
        body = zlib.compress(b"".join(records), 1)
        with open(os.path.join(folder, "maplines", name + ".bin"), "wb") as f:
            f.write(b"MLN1" + struct.pack("<dd", clon, clat) + struct.pack("<I", 1))
            f.write(struct.pack("<BBII", 0, 4, len(records), len(body)) + body)


def make_tile(block, ways, mapdata, out, work):
    """ways: [{hw, name, one, lanes, junction, drop, p: flat lon lat}]; -> (made?, note)"""
    W, E, S, N = window(block)
    os.makedirs(work, exist_ok=True)
    os.makedirs(out, exist_ok=True)
    big = os.path.join(work, "roads.json.gz")
    with gzip.open(big, "wt", encoding="utf-8", compresslevel=1) as fh:
        json.dump([dict(w, p=[[w["p"][i], w["p"][i + 1]] for i in range(0, len(w["p"]), 2)]) for w in ways], fh)
    env = base_env()
    win = ["%r" % v for v in (W, E, S, N)]
    pkl = os.path.join(work, block + ".pkl")
    tile = os.path.join(out, block + ".tile")
    args = [KIT, big, mapdata, work, block] + win + ["country"]
    try:
        code, said, err = run("build_fix.py", args, env, 2400)
        if code and "data must be of shape" in err:          # the rules left nothing: keep the roads as they are
            env["KEEP_ALL"] = "1"
            code, said, err = run("build_fix.py", args, env, 2400)
        if code or not os.path.exists(pkl):
            return False, (err or said)[-500:].strip().replace("\n", " | ")
        code, packed, err = run("pack.py", [KIT, pkl, big, mapdata, tile] + win, env, 600)
        if code:
            return False, err[-2500:].strip().replace("\n", " | ")
        problems = [l for l in said.splitlines() if l.startswith("problems found")]
        return True, packed.strip() + " " + (problems[-1] if problems else "")
    except subprocess.TimeoutExpired:
        return False, "took more than its time limit"


def add_junctions(block, tile, work):
    """the roundabouts become junctions with lights and turn lanes (or interchanges), as on the Africa map"""
    folder = os.path.join(work, "one")
    os.makedirs(folder, exist_ok=True)
    copy = os.path.join(folder, block + ".tile")
    shutil.copyfile(tile, copy)
    code, said, err = run("interchanges.py", [folder, os.path.join(work, "bak"), os.path.join(work, "junctions.json"), "run", block],
                          base_env(), 1800)
    if code:
        return "junctions failed: " + err[-300:].strip().replace("\n", " | ")
    shutil.copyfile(copy, tile)
    return ""


def add_water(tile, water):
    """water: {areas: [[kind, name, flat ring, [flat inner rings]]], lines: [[kind, name, width, flat]], dams: [[name, flat, closed]]}"""
    with gzip.open(tile, "rb") as f:
        D = pickle.load(f)
    lon0, lat0, mx, my = D["frame"][:4]

    def m(flat):
        a = np.asarray(flat, float).reshape(-1, 2)
        return np.stack([(a[:, 0] - lon0) * mx, (a[:, 1] - lat0) * my], 1).astype(np.float32)

    if any(water.get(k) for k in ("areas", "lines", "dams")):
        D["water"] = dict(areas=[(k, n, m(o), [m(i) for i in inner]) for k, n, o, inner in water.get("areas", [])],
                          lines=[(k, n, w, m(p)) for k, n, w, p in water.get("lines", [])],
                          dams=[(n, m(p), c) for n, p, c in water.get("dams", [])])
        with gzip.open(tile, "wb", compresslevel=6) as f:
            pickle.dump(D, f, protocol=4)
    return D


def heights_file(frame, folder, block):
    """the square's own height file, as terrain_layer.py reads it, covering the whole grid the export uses"""
    lon0, lat0, mx, my, hx, hy = frame
    reach = max(hx, hy) + 100 + 160
    with DEM_LOCK:
        A, m0, k1 = dem.mosaic(lon0 - reach / mx, lon0 + reach / mx, lat0 - reach / my, lat0 + reach / my)
    q = np.clip(np.round(A * 4.0), -32768, 32767).astype(np.int32)
    os.makedirs(folder, exist_ok=True)
    np.savez(os.path.join(folder, block + ".npz"), d=np.diff(q, axis=1, prepend=0).astype(np.int16), m0=np.int32(m0), k1=np.int32(k1))


def export(block, tile, out, work, frame):
    heights = os.path.join(work, "heights")
    heights_file(frame, heights, block)
    os.makedirs(out, exist_ok=True)
    code, said, err = run("export_block.py", [KIT, RULES, tile, out, heights], base_env(), 1800)
    os.remove(os.path.join(heights, block + ".npz"))
    if code:
        return False, err[-2500:].strip().replace("\n", " | ")
    return True, said.strip().splitlines()[-1] if said.strip() else ""


def finish(block, tile, water, out, work, junctions=False):
    """tile -> the game's block file; -> (made?, note)
    junctions=False keeps the roundabouts where roads meet, as on the first Long Roads map: no lights, no interchanges
    (the user's choice, 12-13)"""
    os.makedirs(work, exist_ok=True)
    note = ""
    try:
        if junctions:
            note = add_junctions(block, tile, work)
        D = add_water(tile, water)
        ok, text = export(block, tile, out, work, D["frame"])
        return ok, (text + " " + note).strip()
    except subprocess.TimeoutExpired:
        return False, "took more than its time limit"
    except Exception as e:
        return False, repr(e)
