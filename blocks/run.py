"""The 1:5 square build, run on GitHub in shards.

python run.py plan   <folder of squares-*.json> <game.txt> <plan.json>
python run.py tiles  <data folder> <plan.json> <shard> <shards> <out> <minutes>
python run.py export <data folder> <plan.json> <tiles folder> <shard> <shards> <out> <minutes>
python run.py one    <data folder> <square> <out>          (one square, to test)

The data folder holds <country>/g_<tx>_<ty>.json.gz as extract.py writes them.
With UPLOAD=<release tag> finished squares are sent to that release every half hour and skipped on the next run.
"""
import collections
import gzip
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import square


# ------------------------------------------------------------------------------------------------ the map data
class Data:
    def __init__(self, root):
        self.root = root
        self.countries = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
        self.cache = collections.OrderedDict()

    def group(self, country, tx, ty):
        key = (country, tx, ty)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        path = os.path.join(self.root, country, "g_%d_%d.json.gz" % (tx, ty))
        if not os.path.exists(path):
            return None
        with gzip.open(path, "rt", encoding="utf-8") as f:
            data = json.load(f)
        self.cache[key] = data
        while len(self.cache) > 14:
            self.cache.popitem(last=False)
        return data

    def found(self, part, tx, ty, key):
        for country in self.countries:
            g = self.group(country, tx, ty)
            if g and key in g[part]:
                yield g[part][key]

    def roads(self, block):
        ix, iy = [int(v) for v in block.split("_")[1:]]
        ways, seen = [], set()
        for some in self.found("roads", ix // 10, iy // 10, block):
            for w in some:
                p = w["p"]
                key = (p[0], p[1], p[-2], p[-1], len(p))                # border roads are in two countries' files
                if key not in seen:
                    seen.add(key)
                    ways.append(w)
        return ways

    def lines(self, part, lo, la):
        out, seen = [], set()
        for some in self.found(part, lo // 5, la // 5, "%d,%d" % (lo, la)):
            for item in some:
                key = json.dumps([len(item), item[:6], item[-4:]], ensure_ascii=False)     # length and both ends
                if key not in seen:
                    seen.add(key)
                    out.append(item)
        return out

    def water(self, block):
        ix, iy = [int(v) for v in block.split("_")[1:]]
        out, seen = dict(areas=[], lines=[], dams=[]), set()
        for some in self.found("water", ix // 10, iy // 10, block):
            for name, items in some.items():
                for item in items:
                    shape = item[2] if name == "areas" else item[3] if name == "lines" else item[1]
                    key = (name, len(shape), tuple(shape[:4]))
                    if key not in seen:
                        seen.add(key)
                        out[name].append(item)
        return out

    def inputs(self, block):
        W, E, S, N = square.window(block)
        rail, places = {}, {}
        for la in range(math.floor(S) - 1, math.floor(N) + 2):
            for lo in range(math.floor(W) - 1, math.floor(E) + 2):
                found = self.lines("rail", lo, la)
                if found:
                    rail[(lo, la)] = found
        for la in range(math.floor(S), math.floor(N) + 1):
            for lo in range(math.floor(W), math.floor(E) + 1):
                found = self.lines("places", lo, la)
                if found:
                    places[(lo, la)] = found
        return self.roads(block), rail, places


# ------------------------------------------------------------------------------------------------ who builds what
def plan(folder, game_list, out):
    km, new_km = collections.Counter(), collections.Counter()
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".json"):
            continue
        with open(os.path.join(folder, name)) as f:
            found = json.load(f)
        for block, v in found["km"].items():
            km[block] += v
            if not found["old"]:
                new_km[block] += v
    with open(game_list) as f:
        game = {line.strip() for line in f if line.strip()}
    new = {b: round(v, 1) for b, v in km.items() if b not in game and v > 0.05}
    border = {b: round(km[b], 1) for b, v in new_km.items() if b in game and v > 0.5}
    with open(out, "w") as f:
        json.dump(dict(new=new, border=border), f, separators=(",", ":"))
    print("new squares: %d | squares on the edge of the game's map that gain roads: %d" % (len(new), len(border)))


def share(todo, shard, shards):
    """todo {square: road km} -> this machine's squares, neighbours together (they share data), the work spread evenly"""
    groups = collections.defaultdict(list)
    for block in todo:
        ix, iy = [int(v) for v in block.split("_")[1:]]
        groups[(ix // 10, iy // 10)].append(block)
    chunks = []
    for key in sorted(groups):
        squares = sorted(groups[key])
        for i in range(0, len(squares), 25):
            part = squares[i:i + 25]
            chunks.append((sum(1.0 + todo[b] / 40.0 for b in part), part))
    loads, mine = [0.0] * shards, []
    for cost, part in sorted(chunks, key=lambda c: (-c[0], c[1])):
        k = loads.index(min(loads))
        loads[k] += cost
        if k == shard:
            mine.append(part)
    return [b for part in sorted(mine) for b in part]


def chosen(todo):
    """with ONLY=b_1_2,b_3_4 just those squares (to try the hardest ones first)"""
    only = os.environ.get("ONLY")
    return {b: todo[b] for b in only.split(",") if b in todo} if only else todo


# ------------------------------------------------------------------------------------------------ release parts
def gh(*args):
    return subprocess.run(["gh"] + list(args), capture_output=True, text=True)


def tile_tars_of(folder):
    """the layout tars one at a time: those in the folder or, with TILES_FROM set (the release's download address) and
    TILES_LIST (the names), fetched and removed after use, so a machine never holds them all.  Public downloads do not
    count against GitHub's request limit."""
    base = os.environ.get("TILES_FROM")
    if not base:
        for name in sorted(os.listdir(folder)):
            if name.endswith(".tar"):
                yield os.path.join(folder, name)
        return
    os.makedirs(folder, exist_ok=True)
    with open(os.environ["TILES_LIST"]) as f:
        names = sorted(n for n in f.read().split() if n.startswith("tiles-") and n.endswith(".tar"))
    if not names:
        raise RuntimeError("no layout files listed")
    for name in names:
        path = os.path.join(folder, name)
        for attempt in range(6):
            try:
                with urllib.request.urlopen(base + "/" + name, timeout=600) as r, open(path, "wb") as f:
                    shutil.copyfileobj(r, f, 1 << 20)
                break
            except Exception as e:
                err = e
                time.sleep(30)
        else:
            raise RuntimeError("could not fetch %s: %r" % (name, err))
        yield path
        os.remove(path)


class Parts:
    """finished files of one machine, sent to a release in tar pieces"""

    def __init__(self, kind, shard, work, piece="", count=500, seconds=1800):
        self.tag = os.environ.get("UPLOAD")
        self.prefix = "%s-%03d-" % (kind, shard)
        self.stamp = "%s-%s%s" % (os.environ.get("GITHUB_RUN_ID", "0"), os.environ.get("GITHUB_RUN_ATTEMPT", "1"), piece)
        self.count, self.seconds = count, seconds
        self.waiting, self.part, self.last, self.work = [], 0, time.time(), work

    def done_before(self):
        """names already in the release from this machine's earlier runs"""
        if not self.tag:
            return set()
        folder = os.path.join(self.work, "earlier")
        os.makedirs(folder, exist_ok=True)
        gh("release", "download", self.tag, "-p", self.prefix + "*.tar", "-D", folder, "--clobber")
        names = set()
        for name in os.listdir(folder):
            with tarfile.open(os.path.join(folder, name)) as tar:
                names.update(os.path.basename(m.name).split(".")[0] for m in tar.getmembers())
        shutil.rmtree(folder)
        return names

    def add(self, path, inside):
        self.waiting.append((path, inside))
        if len(self.waiting) >= self.count or time.time() - self.last > self.seconds:
            self.send()

    def send(self):
        if not self.tag or not self.waiting:
            return
        name = os.path.join(self.work, "%s%s-%03d.tar" % (self.prefix, self.stamp, self.part))
        with tarfile.open(name, "w") as tar:
            for path, inside in self.waiting:
                tar.add(path, arcname=inside)
        for attempt in range(30):                              # up to about 90 minutes: the request limit resets hourly
            if gh("release", "upload", self.tag, name, "--clobber").returncode == 0:
                break
            time.sleep(min(30 * (attempt + 1), 200))
        else:
            raise RuntimeError("could not send " + name)
        os.remove(name)
        self.waiting, self.part, self.last = [], self.part + 1, time.time()


def pool_run(todo, submit, finished, minutes, workers):
    """submit(pool, square) for every square while there is time; finished(square, ok, note)"""
    t0, todo = time.time(), list(todo)
    with ThreadPoolExecutor(workers) as pool:
        running = {}
        while todo or running:
            while todo and len(running) < workers and time.time() - t0 < minutes * 60:
                block = todo.pop(0)
                try:
                    running[submit(pool, block)] = (block, time.time())
                except Exception as e:
                    finished(block, False, repr(e), 0.0)
            if not running:
                break
            done, _ = wait(list(running), timeout=60, return_when=FIRST_COMPLETED)
            for f in done:
                block, began = running.pop(f)
                try:
                    ok, note = f.result()
                except Exception as e:
                    ok, note = False, repr(e)
                finished(block, ok, note, time.time() - began)
    return len(todo)


class Tally:
    def __init__(self):
        self.good, self.bad = 0, []

    def say(self, block, ok, note, secs):
        if ok:
            self.good += 1
        else:
            self.bad.append(block)
        print("%s %s %.0fs %s" % ("OK  " if ok else "FAIL", block, secs, note[:400] if ok else note[-2500:]), flush=True)


def tiles(root, plan_file, shard, shards, out, minutes):
    with open(plan_file) as f:
        todo = json.load(f)
    todo = chosen(dict(todo["new"], **todo["border"]))
    data = Data(root)
    os.makedirs(os.path.join(out, "tiles"), exist_ok=True)
    parts, tally = Parts("tiles", shard, out), Tally()
    have = parts.done_before()
    mine = [b for b in share(todo, shard, shards) if b not in have]
    print("squares for this machine: %d (%d done before)" % (len(mine), len(have)), flush=True)

    def build(block, ways, rail, places):
        work = os.path.join(out, "work", block)
        try:
            mapdata = os.path.join(work, "map")
            square.write_mapdata(mapdata, block, rail, places)
            return square.make_tile(block, ways, mapdata, os.path.join(out, "tiles"), work)
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def finished(block, ok, note, secs):
        tally.say(block, ok, note, secs)
        if ok:
            parts.add(os.path.join(out, "tiles", block + ".tile"), block + ".tile")

    left = pool_run(mine, lambda pool, b: pool.submit(build, b, *data.inputs(b)), finished, minutes, os.cpu_count() or 1)
    parts.send()
    print("finished: %d built, %d failed, %d not reached" % (tally.good, len(tally.bad), left))
    if tally.bad or left:
        print("failed:", " ".join(tally.bad[:200]))
    if left:
        sys.exit(3)                                           # out of time: a second run carries on from here


def neighbours(blocks):
    out = set()
    for block in blocks:
        ix, iy = [int(v) for v in block.split("_")[1:]]
        out.update("b_%d_%d" % (ix + dx, iy + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1))
    return out


def ramps(folder, work):
    """gentle the bridge and dip ramps cut short at square edges, as on the Africa map"""
    env = square.base_env()
    for script in ("fix_seam_ramps.py", "fix_free_ends.py"):
        scan = os.path.join(work, "scan.json")
        code, said, err = square.run("scan_ramps.py", [folder, scan], env, 3600)
        if not code:
            code, said, err = square.run(script, [folder, scan, os.path.join(work, "ramp_backup")], env, 3600)
        print(said.strip()[-600:] if not code else "%s failed: %s" % (script, err[-400:]), flush=True)
    shutil.rmtree(os.path.join(work, "ramp_backup"), ignore_errors=True)


def not_in_the_game(root, todo):
    """only squares with roads of the other countries: the 20 game countries are not built (the user, 12-13)"""
    other = {}
    for name in sorted(os.listdir(root)):
        with open(os.path.join(root, name, "squares.json"), encoding="utf-8") as f:
            said = json.load(f)
        if not said["old"]:
            for block, km in said["km"].items():
                other[block] = other.get(block, 0.0) + km
    return {b: v for b, v in todo.items() if other.get(b, 0.0) > 0.5}


def export(root, plan_file, tile_tars, shard, shards, out, minutes):
    with open(plan_file) as f:
        both = json.load(f)
    todo = chosen(not_in_the_game(root, both["new"]))
    print("squares to make: %d" % len(todo), flush=True)
    data = Data(root)
    folder = os.path.join(out, "tiles")
    os.makedirs(folder, exist_ok=True)
    i, k = [int(v) for v in (os.environ.get("PIECE") or "0/1").split("/")]      # one machine's share, cut in k
    parts, tally = Parts("blocks", shard, out, "-p%d" % i if k > 1 else "", 40, 240), Tally()
    have = parts.done_before()
    whole = share(todo, shard, shards)
    mine = [b for b in whole[len(whole) * i // k:len(whole) * (i + 1) // k] if b not in have]   # cut first: `have` grows
    want = neighbours(mine)
    for path in tile_tars_of(tile_tars):
        with tarfile.open(path) as tar:
            for m in tar.getmembers():
                block = m.name.split(".")[0]
                if m.isfile() and block in want and m.name == block + ".tile":
                    with open(os.path.join(folder, m.name), "wb") as f:
                        f.write(tar.extractfile(m).read())
    missing = [b for b in mine if not os.path.exists(os.path.join(folder, b + ".tile"))]
    print("squares for this machine: %d (%d done before), without a tile: %d" % (len(mine), len(have), len(missing)), flush=True)
    mine = [b for b in mine if b not in set(missing)]
    ramps(folder, out)

    def finished(block, ok, note, secs):
        tally.say(block, ok, note, secs)
        if ok:
            sub = "border" if block in both["border"] else "blocks"
            parts.add(os.path.join(out, sub, block + ".bin"), "%s/%s.bin" % (sub, block))

    def submit(pool, block):
        sub = "border" if block in both["border"] else "blocks"
        work = os.path.join(out, "work", block)
        tile = os.path.join(work, block + ".tile")
        os.makedirs(work, exist_ok=True)
        shutil.copyfile(os.path.join(folder, block + ".tile"), tile)
        water = data.water(block)
        print("go   %s" % block, flush=True)

        def build():
            try:
                return square.finish(block, tile, water, os.path.join(out, sub), work)
            finally:
                shutil.rmtree(work, ignore_errors=True)
        return pool.submit(build)

    left = pool_run(mine, submit, finished, minutes, int(os.environ.get("WORKERS") or os.cpu_count() or 1))
    parts.send()
    print("finished: %d made, %d failed, %d without a tile, %d not reached" % (tally.good, len(tally.bad), len(missing), left))
    if tally.bad:
        print("failed:", " ".join(tally.bad[:200]))
    if left:
        sys.exit(3)


def check(root, plan_file, names_file, base):
    """every square asked for against every square in the release, read straight from the tar pieces"""
    with open(plan_file) as f:
        both = json.load(f)
    todo = not_in_the_game(root, both["new"])
    with open(names_file) as f:
        tars = sorted(n for n in f.read().split() if n.startswith("blocks-") and n.endswith(".tar"))
    have, empty, size = set(), [], 0
    for name in tars:
        for attempt in range(6):
            try:
                with urllib.request.urlopen(base + "/" + name, timeout=600) as r, tarfile.open(fileobj=r, mode="r|") as tar:
                    for m in tar:
                        block = os.path.basename(m.name).split(".")[0]
                        have.add(block)
                        size += m.size
                        if m.size < 100:
                            empty.append(block)
                break
            except Exception as e:
                err = e
                time.sleep(30)
        else:
            raise RuntimeError("could not read %s: %r" % (name, err))
    missing = sorted(set(todo) - have)
    print("asked %d | in the release %d | missing %d | empty files %d | %.0f MB in %d pieces"
          % (len(todo), len(set(todo) & have), len(missing), len(empty), size / 1048576, len(tars)))
    print("missing:", " ".join(missing[:600]))


def one(root, block, out):
    data = Data(root)
    work = os.path.join(out, "work")
    ways, rail, places = data.inputs(block)
    print(block, "roads:", len(ways), "| rail pieces:", sum(map(len, rail.values())), "| places:", sum(map(len, places.values())))
    square.write_mapdata(os.path.join(work, "map"), block, rail, places)
    t = time.time()
    ok, note = square.make_tile(block, ways, os.path.join(work, "map"), os.path.join(out, "tiles"), work)
    print("layout + road kit: %s %.0f s  %s" % (ok, time.time() - t, note[:600]), flush=True)
    if not ok:
        return
    ramps(os.path.join(out, "tiles"), out)
    t = time.time()
    ok, note = square.finish(block, os.path.join(out, "tiles", block + ".tile"), data.water(block), os.path.join(out, "blocks"), work)
    print("junctions + water + heights + export: %s %.0f s  %s" % (ok, time.time() - t, note[:600]))


if __name__ == "__main__":
    what, args = sys.argv[1], sys.argv[2:]
    if what == "plan":
        plan(*args)
    elif what == "tiles":
        tiles(args[0], args[1], int(args[2]), int(args[3]), os.path.abspath(args[4]), float(args[5]))
    elif what == "export":
        export(args[0], args[1], args[2], int(args[3]), int(args[4]), os.path.abspath(args[5]), float(args[6]))
    elif what == "check":
        check(*args)
    elif what == "one":
        one(args[0], args[1], os.path.abspath(args[2]))
