"""
Resumable, restart-safe downloader for all Paper 1 data (AHN4 tiles, 3DEP cells, OSM layers).

Survives:
  * SSH disconnects     - run it detached (PBS job, or scripts/start_download.sh on the login node)
  * dropped connections - HTTP byte-range resume from the last byte written (.part files)
  * kills / walltime    - SIGTERM/SIGINT stop cleanly after saving state; SIGHUP is ignored
  * re-runs             - a manifest records every item; finished items are skipped
  * double starts       - a lock file allows only one downloader at a time

Commands
  python -m hydrotwin.data.fetch run [--until-done] [--max-hours H]
  python -m hydrotwin.data.fetch status
  python -m hydrotwin.data.fetch reset-failed        # give failed items fresh attempts
  python -m hydrotwin.data.fetch plan                # show what would be downloaded, no network

Exit codes: 0 all done, 2 items remain (out of attempts), 3 stopped by signal, 4 locked,
            5 stopped by --max-hours (safe to resubmit).
"""
import argparse
import datetime as dt
import fcntl
import json
import logging
import math
import os
import shutil
import signal
import subprocess
import sys
import time

import requests
import yaml
from pyproj import Transformer

from hydrotwin import config

LOG = logging.getLogger("fetch")
STOP = {"flag": False, "reason": ""}


# ------------------------------------------------------------------ signals and small helpers
def _on_stop(signum, _frame):
    STOP["flag"], STOP["reason"] = True, signal.Signals(signum).name
    LOG.warning("received %s - finishing the current block, saving state, then stopping", STOP["reason"])


def install_signal_handlers():
    signal.signal(signal.SIGTERM, _on_stop)          # PBS walltime / qdel / kill
    signal.signal(signal.SIGINT, _on_stop)           # Ctrl+C
    signal.signal(signal.SIGHUP, signal.SIG_IGN)     # terminal closed: keep going


def sleep_interruptible(seconds):
    end = time.time() + seconds
    while time.time() < end and not STOP["flag"]:
        time.sleep(min(5, end - time.time()))


def now():
    return dt.datetime.now().isoformat(timespec="seconds")


class Locked(Exception):
    pass


def acquire_lock(path):
    fh = open(path, "a+")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.seek(0)
        raise Locked(f"another downloader holds {path} (info: {fh.read().strip()})")
    fh.seek(0)
    fh.truncate()
    fh.write(f"pid={os.getpid()} host={os.uname().nodename} started={now()}\n")
    fh.flush()
    return fh


# ------------------------------------------------------------------ manifest (atomic JSON)
class Manifest:
    def __init__(self, path):
        self.path = path
        self.items = {}
        if os.path.exists(path):
            with open(path) as f:
                self.items = json.load(f).get("items", {})

    def save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"updated": now(), "items": self.items}, f, indent=1)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)

    def upsert(self, item):
        cur = self.items.get(item["id"])
        if cur is None:
            item.update(status="pending", attempts=0, bytes=0, last_error=None, updated=now())
            self.items[item["id"]] = item
        else:  # keep progress, refresh definition (e.g. changed URL)
            for k, v in item.items():
                cur.setdefault(k, v)
                if k in ("url", "dest", "pipeline", "bbox", "crs", "depends_on"):
                    cur[k] = v

    def set(self, iid, **kw):
        self.items[iid].update(kw, updated=now())
        self.save()


# ------------------------------------------------------------------ building the item list
def build_items(cfg, dl):
    paths = cfg["paths"]
    items = []
    a = dl.get("ahn4") or {}
    tpl = cfg["study_areas"]["ahn4"]["url_template"]
    for t in a.get("tiles") or []:
        dest = os.path.join(paths["raw_ahn4"], f"{t}.LAZ")
        items.append({"id": f"ahn4:{t}", "kind": "http", "url": tpl.format(tile=t), "dest": dest})
        if a.get("osm", True):
            items.append({"id": f"osm:ahn4:{t}", "kind": "osm", "depends_on": f"ahn4:{t}",
                          "from_laz": dest, "crs": a.get("horizontal_crs", "EPSG:28992"),
                          "dest": os.path.join(paths["raw_ahn4"], f"osm_{t}.geojson")})
    d = dl.get("3dep") or {}
    ept_tpl = cfg["study_areas"]["3dep"]["ept_template"]
    for box in d.get("boxes") or []:
        for cell in plan_cells(box):
            dest = os.path.join(paths["raw_3dep"], box["name"], f"{box['name']}_{cell['tag']}.laz")
            items.append({"id": f"3dep:{box['name']}:{cell['tag']}", "kind": "pdal", "dest": dest,
                          "pipeline": pdal_pipeline(ept_tpl.format(project=box["project"]), cell, box["utm"])})
        if box.get("osm", True):
            W, S, E, N = box["lonlat"]
            items.append({"id": f"osm:3dep:{box['name']}", "kind": "osm", "bbox": [S, W, N, E], "crs": box["utm"],
                          "dest": os.path.join(paths["raw_3dep"], box["name"], f"osm_{box['name']}.geojson")})
    # LiDAR first, OSM last: a slow Overpass server must not hold up the big downloads
    items.sort(key=lambda it: it["kind"] == "osm")
    return items


def plan_cells(box):
    """Split a lon/lat box into UTM cells; each cell carries exact UTM bounds and padded EPT (3857) bounds."""
    W, S, E, N = box["lonlat"]
    to_utm = Transformer.from_crs("EPSG:4326", box["utm"], always_xy=True)
    xs, ys = to_utm.transform([W, E, W, E], [S, S, N, N])
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    step = float(box.get("cell_m", 1000))
    nx, ny = math.ceil((x1 - x0) / step), math.ceil((y1 - y0) / step)
    to_ept = Transformer.from_crs(box["utm"], "EPSG:3857", always_xy=True)
    cells = []
    for i in range(nx):
        for j in range(ny):
            cx0, cy0 = x0 + i * step, y0 + j * step
            cx1, cy1 = min(cx0 + step, x1), min(cy0 + step, y1)
            ex, ey = to_ept.transform([cx0, cx1, cx0, cx1], [cy0, cy0, cy1, cy1])
            pad = 20.0                                   # metres in 3857; exact crop happens in UTM
            cells.append({"tag": f"c{i:02d}_{j:02d}",
                          "utm": [cx0, cx1, cy0, cy1],
                          "ept": [min(ex) - pad, max(ex) + pad, min(ey) - pad, max(ey) + pad]})
    return cells


def pdal_pipeline(ept_url, cell, utm):
    ex0, ex1, ey0, ey1 = cell["ept"]
    ux0, ux1, uy0, uy1 = cell["utm"]
    return [
        {"type": "readers.ept", "filename": ept_url, "bounds": f"([{ex0}, {ex1}], [{ey0}, {ey1}])"},
        {"type": "filters.reprojection", "out_srs": utm},
        {"type": "filters.crop", "bounds": f"([{ux0}, {ux1}], [{uy0}, {uy1}])"},   # no duplicates between cells
        {"type": "writers.las", "filename": "__OUT__", "compression": "laszip", "a_srs": utm,
         "extra_dims": "all", "minor_version": 4, "dataformat_id": 6},
    ]


# ------------------------------------------------------------------ workers
def http_resume(item, st, man):
    """Download with byte-range resume. Returns 'done' or 'stopped'."""
    url, dest = item["url"], item["dest"]
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    part = dest + ".part"
    sess = requests.Session()
    total, ranges_ok = None, True                    # optimistic; corrected by the server's answer
    try:
        head = sess.head(url, allow_redirects=True, timeout=(st["connect_timeout_s"], st["read_timeout_s"]))
        if head.status_code in (403, 405, 501):         # some servers refuse HEAD: learn size from GET
            pass
        else:
            head.raise_for_status()
            total = int(head.headers.get("Content-Length", 0)) or None
            ranges_ok = head.headers.get("Accept-Ranges", "").lower() == "bytes"
    except requests.HTTPError:
        raise
    if os.path.exists(dest) and (total is None or os.path.getsize(dest) == total):
        return "done"
    have = os.path.getsize(part) if os.path.exists(part) else 0
    if total and have > total:
        os.remove(part)
        have = 0
    headers = {"Range": f"bytes={have}-"} if (have and ranges_ok) else {}
    if have and not ranges_ok:
        LOG.warning("%s: server does not support resume; starting this file again", item["id"])
        have = 0
    with sess.get(url, headers=headers, stream=True, allow_redirects=True,
                  timeout=(st["connect_timeout_s"], st["read_timeout_s"])) as r:
        if r.status_code == 416 and total and have == total:
            pass                                                    # already complete
        else:
            r.raise_for_status()
            if have and r.status_code == 200:                       # server ignored the Range header
                have = 0
            if r.status_code == 206 and "/" in r.headers.get("Content-Range", ""):
                total = int(r.headers["Content-Range"].rsplit("/", 1)[1]) if not r.headers["Content-Range"].endswith("*") else total
            elif r.status_code == 200 and r.headers.get("Content-Length"):
                total = int(r.headers["Content-Length"])
            mode = "ab" if (have and r.status_code == 206) else "wb"
            if r.status_code == 206:
                start = int(r.headers.get("Content-Range", "bytes 0-").split()[1].split("-")[0])
                if start != have:
                    raise IOError(f"server resumed at {start}, expected {have}")
            t0, last_log, got = time.time(), time.time(), 0
            with open(part, mode) as f:
                for block in r.iter_content(st["chunk_mb"] << 20):
                    f.write(block)
                    got += len(block)
                    if time.time() - last_log > 30:
                        done_b = have + got
                        pct = f"{100 * done_b / total:5.1f}%" if total else "?"
                        LOG.info("%s: %s of %.1f MB (%.1f MB/s)", item["id"], pct, (total or 0) / 1e6,
                                 got / 1e6 / max(time.time() - t0, 1e-6))
                        man.set(item["id"], bytes=done_b)
                        last_log = time.time()
                    if STOP["flag"]:
                        f.flush()
                        os.fsync(f.fileno())
                        man.set(item["id"], status="partial", bytes=have + got)
                        return "stopped"
                f.flush()
                os.fsync(f.fileno())
    size = os.path.getsize(part)
    if total and size != total:
        raise IOError(f"incomplete: {size} of {total} bytes (will resume next attempt)")
    verify_laz(part, st["verify"])
    os.replace(part, dest)
    man.set(item["id"], bytes=size)
    return "done"


def verify_laz(path, level):
    import laspy
    with laspy.open(path) as f:
        n = f.header.point_count
        if n <= 0:
            raise IOError("LAZ header reports 0 points")
        if level == "full":
            seen = sum(len(c) for c in f.chunk_iterator(5_000_000))
            if seen != n:
                raise IOError(f"decompressed {seen} of {n} points")


def run_pdal(item, st, man):
    dest = item["dest"]
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest) or os.path.exists(dest + ".empty"):
        return "done"
    tmp = dest + ".tmp.laz"
    pipe = json.loads(json.dumps(item["pipeline"]).replace("__OUT__", tmp))
    pfile = dest + ".pipeline.json"
    with open(pfile, "w") as f:
        json.dump(pipe, f, indent=1)
    if os.path.exists(tmp):
        os.remove(tmp)                                   # PDAL cannot append: redo this cell only
    proc = subprocess.Popen(["pdal", "pipeline", pfile], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    t0 = time.time()
    while proc.poll() is None:
        if STOP["flag"]:
            proc.terminate()
            proc.wait(timeout=60)
            return "stopped"
        if time.time() - t0 > st["pdal_timeout_s"]:
            proc.kill()
            raise TimeoutError(f"PDAL took longer than {st['pdal_timeout_s']} s")
        time.sleep(2)
    out = proc.stdout.read()
    if proc.returncode != 0:
        raise RuntimeError(f"PDAL failed ({proc.returncode}): {out[-600:]}")
    if not os.path.exists(tmp):                          # no points in this cell
        open(dest + ".empty", "w").close()              # marker only; no empty .laz is created
        man.set(item["id"], note="cell has no points")
        return "done"
    verify_laz(tmp, st["verify"])
    os.replace(tmp, dest)
    man.set(item["id"], bytes=os.path.getsize(dest))
    return "done"


def run_osm(item, st, man):
    from hydrotwin.data import osm_crossings
    dest = item["dest"]
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest):
        return "done"
    bbox, crs = item.get("bbox"), item["crs"]
    if bbox is None:                                     # derive from the finished LAZ tile
        import laspy
        with laspy.open(item["from_laz"]) as f:
            h = f.header
            hcrs = h.parse_crs()
            src = hcrs.sub_crs_list[0].to_string() if hcrs and hcrs.is_compound else (hcrs.to_string() if hcrs else crs)
            to_ll = Transformer.from_crs(src, "EPSG:4326", always_xy=True)
            lons, lats = to_ll.transform([h.mins[0], h.maxs[0], h.mins[0], h.maxs[0]],
                                         [h.mins[1], h.mins[1], h.maxs[1], h.maxs[1]])
            crs = src
        pad = 0.002
        bbox = [min(lats) - pad, min(lons) - pad, max(lats) + pad, max(lons) + pad]
    counts = osm_crossings.fetch(bbox, crs, dest)
    man.set(item["id"], note=f"counts {counts}")
    LOG.info("%s: %s", item["id"], counts)
    return "done"


WORKERS = {"http": http_resume, "pdal": run_pdal, "osm": run_osm}


# ------------------------------------------------------------------ main loop
def free_gb(path):
    p = path
    while not os.path.exists(p):
        p = os.path.dirname(p)
    return shutil.disk_usage(p).free / 1e9


def run(cfg, dl, man, until_done, max_hours):
    st = dl["settings"]
    deadline = time.time() + max_hours * 3600 if max_hours else None
    rounds = 0
    while True:
        rounds += 1
        todo = [i for i in man.items.values() if i["status"] != "done" and i["attempts"] < st["max_attempts_per_item"]]
        if not todo:
            break
        LOG.info("round %d: %d item(s) to do", rounds, len(todo))
        for it in todo:
            if STOP["flag"] or (deadline and time.time() > deadline):
                STOP["flag"] = True
                STOP["reason"] = STOP["reason"] or "time limit (--max-hours)"
                break
            dep = it.get("depends_on")
            if dep and man.items.get(dep, {}).get("status") != "done":
                continue
            if free_gb(it["dest"]) < st["min_free_gb"]:
                LOG.error("free space below %s GB - pausing downloads", st["min_free_gb"])
                STOP["flag"], STOP["reason"] = True, "low disk space"
                break
            man.set(it["id"], status="running")
            LOG.info("start %s (attempt %d)", it["id"], it["attempts"] + 1)
            try:
                res = WORKERS[it["kind"]](it, st, man)
                if res == "done":
                    man.set(it["id"], status="done", last_error=None)
                    LOG.info("done  %s", it["id"])
                else:
                    if man.items[it["id"]]["status"] == "running":
                        man.set(it["id"], status="partial")
                    break
            except Exception as e:  # noqa: BLE001 - every failure is recorded and retried
                n = it["attempts"] + 1
                man.set(it["id"], status="failed", attempts=n, last_error=f"{type(e).__name__}: {e}"[:500])
                wait = min(st["retry_wait_s"] * 2 ** min(n - 1, 5), 1800)
                LOG.warning("fail  %s (attempt %d): %s - retry later (wait %d s)", it["id"], n, e, wait)
                sleep_interruptible(wait)
        if STOP["flag"] or not until_done:
            break
        if any(i["status"] != "done" and i["attempts"] < st["max_attempts_per_item"] for i in man.items.values()):
            LOG.info("round finished; waiting %d s before the next round", st["round_wait_s"])
            sleep_interruptible(st["round_wait_s"])
    return summarise(man)


def summarise(man):
    counts = {}
    for i in man.items.values():
        counts[i["status"]] = counts.get(i["status"], 0) + 1
    gb = sum(i.get("bytes", 0) for i in man.items.values()) / 1e9
    LOG.info("summary: %s | %.2f GB on disk", counts, gb)
    return counts


def print_status(man, st):
    rows = sorted(man.items.values(), key=lambda i: i["id"])
    print(f"{'item':38s} {'status':9s} {'tries':>5s} {'MB':>9s}  note / last error")
    for i in rows:
        note = i.get("last_error") or i.get("note") or ""
        print(f"{i['id']:38s} {i['status']:9s} {i['attempts']:5d} {i.get('bytes', 0) / 1e6:9.1f}  {note[:70]}")
    done = sum(1 for i in rows if i["status"] == "done")
    stuck = sum(1 for i in rows if i["attempts"] >= st["max_attempts_per_item"] and i["status"] != "done")
    print(f"\n{done}/{len(rows)} done, {stuck} out of attempts (use reset-failed), "
          f"{sum(i.get('bytes', 0) for i in rows) / 1e9:.2f} GB")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["run", "status", "reset-failed", "plan"])
    ap.add_argument("--until-done", action="store_true", help="keep doing rounds until everything is done")
    ap.add_argument("--max-hours", type=float, default=None, help="stop cleanly after this many hours")
    ap.add_argument("--config", default=None)
    ap.add_argument("--list", default=os.path.join(config.ROOT, "config", "download_list.yaml"))
    a = ap.parse_args(argv)

    cfg = config.load(a.config)
    with open(a.list) as f:
        dl = yaml.safe_load(f)
    state_dir = os.path.join(cfg["paths"]["data"], "raw")
    os.makedirs(state_dir, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(os.path.join(state_dir, "download.log"))])
    man = Manifest(os.path.join(state_dir, "download_manifest.json"))
    for it in build_items(cfg, dl):
        man.upsert(it)
    for i in man.items.values():                         # a crash may leave 'running' behind
        if i["status"] == "running":
            i["status"] = "partial"
    man.save()

    if a.command == "plan":
        for i in sorted(man.items.values(), key=lambda x: x["id"]):
            print(f"{i['id']:38s} {i['kind']:5s} -> {i['dest']}")
        print(f"{len(man.items)} items")
        return 0
    if a.command == "status":
        print_status(man, dl["settings"])
        return 0
    if a.command == "reset-failed":
        n = 0
        for i in man.items.values():
            if i["status"] != "done":
                i["attempts"], n = 0, n + 1
        man.save()
        print(f"reset {n} item(s)")
        return 0
    if not man.items:
        LOG.error("download_list.yaml has no tiles or boxes yet - add some, then run again")
        return 2
    try:
        lock = acquire_lock(os.path.join(state_dir, "download.lock"))
    except Locked as e:
        LOG.error(str(e))
        return 4
    install_signal_handlers()
    counts = run(cfg, dl, man, a.until_done, a.max_hours)
    lock.close()
    if STOP["flag"]:
        LOG.warning("stopped (%s). Run the same command again to continue.", STOP["reason"])
        return 5 if STOP["reason"].startswith("time limit") else 3
    return 0 if counts.get("done", 0) == len(man.items) else 2


if __name__ == "__main__":
    sys.exit(main())
