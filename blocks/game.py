"""Remakes squares of the game itself with roundabouts where roads meet, instead of lights and slip roads.

usage: python game.py <tiles folder> <shard> <shards> <out folder>
A tile is the square's layout from before the junction step, with its water.  The ground comes out as in the game's own
squares: the height file is cut exactly as the Africa map cut it (cloud_flat/heights_shard.py: the square and 24 pixels).
With UPLOAD=<release> the finished files are sent there in tar pieces.
Heights: Copernicus DEM GLO-90.  Contains modified Copernicus DEM data.  Map data (c) OpenStreetMap contributors, ODbL.
"""
import gzip
import math
import os
import pickle
import shutil
import sys

import numpy as np

import dem
import run
import square

PPD, STEP, MARGIN = 1200, 0.5, 24


def game_heights(block, folder):
    ix, iy = [int(v) for v in block.split("_")[1:]]
    m0 = int(math.floor(ix * STEP * PPD)) - MARGIN
    m1 = int(math.ceil((ix + 1) * STEP * PPD)) + MARGIN
    k0 = int(math.floor(iy * STEP * PPD)) - MARGIN
    k1 = int(math.ceil((iy + 1) * STEP * PPD)) + MARGIN
    A = np.zeros((k1 - k0 + 1, m1 - m0 + 1), np.float32)
    with square.DEM_LOCK:
        for la in range((k0 - 1) // PPD, (k1 - 1) // PPD + 1):
            for lo in range(m0 // PPD, m1 // PPD + 1):
                T = dem.tile(la, lo)
                if T is None:
                    continue
                ma, mb = max(m0, lo * PPD), min(m1, lo * PPD + PPD - 1)
                ka, kb = max(k0, la * PPD + 1), min(k1, (la + 1) * PPD)
                if ma <= mb and ka <= kb:
                    A[k1 - kb:k1 - ka + 1, ma - m0:mb - m0 + 1] = T[(la + 1) * PPD - kb:(la + 1) * PPD - ka + 1, ma - lo * PPD:mb - lo * PPD + 1]
    A[A < -500] = 0.0
    q = np.clip(np.round(A * 4.0), -32768, 32767).astype(np.int32)
    os.makedirs(folder, exist_ok=True)
    np.savez(os.path.join(folder, block + ".npz"), d=np.diff(q, axis=1, prepend=0).astype(np.int16), m0=np.int32(m0), k1=np.int32(k1))


def make(block, tiles, out, work):
    try:
        heights = os.path.join(work, "heights")
        game_heights(block, heights)
        os.makedirs(out, exist_ok=True)
        code, said, err = square.run("export_block.py", [square.KIT, square.RULES, os.path.join(tiles, block + ".tile"), out, heights],
                                     square.base_env(), 1800)
        if code:
            return False, err[-500:].strip().replace("\n", " | ")
        return True, said.strip().splitlines()[-1] if said.strip() else ""
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main(tiles, shard, shards, out):
    every = sorted(n[:-5] for n in os.listdir(tiles) if n.endswith(".tile"))
    mine = every[shard::shards]                                     # spread out, so no machine gets all the big cities
    done = os.path.join(out, "blocks")
    parts, tally = run.Parts("game", shard, out), run.Tally()
    have = parts.done_before()
    mine = [b for b in mine if b not in have]
    print("squares for this machine: %d (%d done before)" % (len(mine), len(have)), flush=True)

    def finished(block, ok, note, secs):
        tally.say(block, ok, note, secs)
        if ok:
            parts.add(os.path.join(done, block + ".bin"), "blocks/%s.bin" % block)

    left = run.pool_run(mine, lambda pool, b: pool.submit(make, b, tiles, done, os.path.join(out, "work", b)), finished, 300,
                        os.cpu_count() or 1)
    parts.send()
    print("finished: %d made, %d failed, %d not reached" % (tally.good, len(tally.bad), left))
    if tally.bad:
        print("failed:", " ".join(tally.bad[:200]))
    if left or tally.bad:
        sys.exit(3)


if __name__ == "__main__":
    main(os.path.abspath(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), os.path.abspath(sys.argv[4]))
