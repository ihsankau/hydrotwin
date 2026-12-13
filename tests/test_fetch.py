"""
Resume tests for hydrotwin.data.fetch with a local, deliberately unreliable HTTP server.
  PYTHONPATH=src python -m pytest -q tests/test_fetch.py
"""
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))


class FlakyServer:
    """Serves one file with Range support. Options: cut the first GET halfway; throttle speed."""

    def __init__(self, path, cut_first=False, bytes_per_s=None):
        self.data = open(path, "rb").read()
        self.cut_first, self.bps = cut_first, bytes_per_s
        self.requests = []                      # list of Range headers received
        srv = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_HEAD(self):
                self.send_response(200)
                self.send_header("Content-Length", str(len(srv.data)))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()

            def do_GET(self):
                rng = self.headers.get("Range")
                srv.requests.append(rng)
                start = int(rng.split("=")[1].split("-")[0]) if rng else 0
                body = srv.data[start:]
                self.send_response(206 if rng else 200)
                if rng:
                    self.send_header("Content-Range", f"bytes {start}-{len(srv.data) - 1}/{len(srv.data)}")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()
                if srv.cut_first and len(srv.requests) == 1:
                    self.wfile.write(body[: len(body) // 2])
                    self.wfile.flush()
                    self.connection.shutdown(2)          # drop the connection mid-file
                    return
                step = 64 * 1024
                for i in range(0, len(body), step):
                    try:
                        self.wfile.write(body[i:i + step])
                    except (BrokenPipeError, ConnectionResetError):
                        return
                    if srv.bps:
                        time.sleep(step / srv.bps)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def make_env(tmp, url):
    """Write a project.yaml + download_list.yaml pointing at tmp and the local server."""
    cfg = yaml.safe_load(open(os.path.join(ROOT, "config", "project.yaml")))
    cfg["paths"]["data"] = str(tmp / "data")
    cfg["study_areas"]["ahn4"]["url_template"] = url + "/{tile}.LAZ"
    pc = tmp / "project.yaml"
    yaml.safe_dump(cfg, open(pc, "w"))
    dl = {"ahn4": {"tiles": ["T1"], "osm": False}, "3dep": {"boxes": []},
          "settings": {"min_free_gb": 0, "chunk_mb": 1, "connect_timeout_s": 5, "read_timeout_s": 5,
                       "retry_wait_s": 1, "round_wait_s": 1, "max_attempts_per_item": 5,
                       "pdal_timeout_s": 60, "verify": "full"}}
    pl = tmp / "download_list.yaml"
    yaml.safe_dump(dl, open(pl, "w"))
    return str(pc), str(pl)


def fake_laz(tmp):
    from hydrotwin import synthetic
    laz, _ = synthetic.write_fake_inputs(str(tmp / "src"), density=40.0)   # ~1.6 M points, a few MB
    return laz


def run_fetch(pc, pl, *extra):
    return subprocess.Popen([sys.executable, "-m", "hydrotwin.data.fetch", "run", "--until-done",
                             "--config", pc, "--list", pl, *extra],
                            env={**os.environ, "PYTHONPATH": os.path.join(ROOT, "src")},
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def manifest(tmp):
    return json.load(open(tmp / "data" / "raw" / "download_manifest.json"))["items"]


def test_dropped_connection_resumes(tmp_path):
    src = fake_laz(tmp_path)
    srv = FlakyServer(src, cut_first=True)
    pc, pl = make_env(tmp_path, srv.url)
    p = run_fetch(pc, pl)
    out, _ = p.communicate(timeout=120)
    srv.close()
    dest = tmp_path / "data" / "raw" / "ahn4" / "T1.LAZ"
    assert p.returncode == 0, out
    assert md5(dest) == md5(src), "resumed file differs from the original"
    assert srv.requests[0] is None and srv.requests[1].startswith("bytes=") and srv.requests[1] != "bytes=0-", \
        f"second request did not resume: {srv.requests}"
    print("requests:", srv.requests)


def test_kill_and_restart_keeps_progress(tmp_path):
    src = fake_laz(tmp_path)
    srv = FlakyServer(src, bytes_per_s=1_000_000)          # slow: about 1 MB/s
    pc, pl = make_env(tmp_path, srv.url)
    p = run_fetch(pc, pl)
    time.sleep(3)
    p.send_signal(signal.SIGTERM)                          # like PBS walltime or a kill
    out, _ = p.communicate(timeout=60)
    assert p.returncode == 3, out
    it = manifest(tmp_path)["ahn4:T1"]
    part = tmp_path / "data" / "raw" / "ahn4" / "T1.LAZ.part"
    assert it["status"] == "partial" and part.exists() and part.stat().st_size > 0
    kept = part.stat().st_size
    srv.bps = None                                         # restart at full speed
    p2 = run_fetch(pc, pl)
    out2, _ = p2.communicate(timeout=120)
    srv.close()
    assert p2.returncode == 0, out2
    assert md5(tmp_path / "data" / "raw" / "ahn4" / "T1.LAZ") == md5(src)
    assert srv.requests[-1] == f"bytes={kept}-", f"restart did not continue from {kept}: {srv.requests}"


def test_second_copy_is_refused(tmp_path):
    src = fake_laz(tmp_path)
    srv = FlakyServer(src, bytes_per_s=500_000)
    pc, pl = make_env(tmp_path, srv.url)
    p1 = run_fetch(pc, pl)
    time.sleep(2)
    p2 = run_fetch(pc, pl)
    out2, _ = p2.communicate(timeout=60)
    p1.send_signal(signal.SIGTERM)
    p1.communicate(timeout=60)
    srv.close()
    assert p2.returncode == 4, out2


def test_3dep_cell_plan():
    from hydrotwin.data.fetch import pdal_pipeline, plan_cells
    box = {"name": "b", "lonlat": [-93.700, 41.950, -93.670, 41.975], "utm": "EPSG:26915", "cell_m": 1000}
    cells = plan_cells(box)
    assert len(cells) == 9                               # about 2.5 x 2.8 km -> 3 x 3 cells
    xs = sorted({c["utm"][0] for c in cells})
    assert all(abs(b - a - 1000) < 1e-6 for a, b in zip(xs, xs[1:]))     # cells touch, no gaps/overlap
    pipe = pdal_pipeline("https://x/ept.json", cells[0], box["utm"])
    assert pipe[0]["type"] == "readers.ept" and pipe[2]["type"] == "filters.crop"
