# SPDX-License-Identifier: Apache-2.0
"""The camera guard's static clearance fits the memory and the time of a real run's size (the 0663a3e OOM, a gate that does not skip).

A wrist camera's path is 1896 steps of 10 points (18,960 points) and the kitchen's background is about 280,000 triangles. Queried whole, the
nearest-point query cost about 5 MB a point (~90 GB for the path) and the run was killed. The guard now queries blocks of STATIC_CHUNK_STEPS
steps, each against the surface cropped to the block's box plus its pad. This gate runs that path in a subprocess, on a synthetic scan of the
same size (a wavy grid of 285,600 triangles and five boxes), and reads the subprocess's peak memory and its time.

The subprocess counts every nearest-point query and stops, with exit code 3, at a query of more points than a block holds or over more
triangles than a cropped block keeps. So a whole-path query or an uncropped surface cannot exhaust the machine: it is reported as tripped.
The planted runs (chunking off, cropping off) must trip; the normal run must not, and must stay under the bounds below.

The subprocess reads the same camera_clearance module as the draft and T1. The bounds are hand-set; their basis is the lead's measurement on the
real kitchen mesh (oom_probe_0663a3e/README_ko.md: 50-step blocks, 1.7 GB and 17 s).

STAND-IN, stated plainly: the surface is synthetic, not the kitchen. It is a wavy grid of 1.7 m x 1.0 m (420 x 340 cells, 285,600 triangles, a
few millimetres of roughness) plus five boxes (60 triangles). The draft reads its surfaces with scene_surfaces.read_surfaces over every visible
gprim of the stage (the kitchen background, the scene's objects, the cart and pedestals), and the robots and the knife are left out; none of
that is in this gate. The kitchen background alone, with the run's own wrist paths, is checked by scripts/elrobot/twoarm/
camera_guard_real_path.py, a one-off run (not a test) that reports its time and peak memory on the real mesh.
"""

import json
import math
import subprocess
import sys
from pathlib import Path

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
#: One real run's size: a wrist camera's steps (158 ticks of 12) and the kitchen background's triangles.
STEPS = 1896
SCAN_TRIANGLES_MIN = 280_000
#: The bounds for the normal run (hand-set). 3 GB: the 50-step blocks measured 1.7 GB on the kitchen mesh; the rest is the scan and the python.
MAX_RSS_MB = 3072
#: 60 s: the 50-step blocks measured 17 s on the kitchen mesh; the bound leaves room for a slower machine.
MAX_SECONDS = 60
#: The guard's limits: a block is 50 steps of 10 points (500) and keeps about 5,000 triangles on the kitchen mesh (a whole-path query is 18,960).
MAX_QUERY_POINTS = 1000
MAX_QUERY_FACES = 100_000
#: The exit code of a tripped guard (the subprocess stops at the query).
TRIPPED = 3

PROBE = r'''
import json, math, resource, sys, time
import numpy as np
import trimesh

sys.path.insert(0, sys.argv[1])
import camera_clearance as cc

mode, steps, max_points, max_faces = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
stats = {"queries": 0, "max_points": 0, "max_faces": 0, "tripped": None}
real_closest_point = trimesh.proximity.closest_point


def guarded(mesh, points):
    n, f = len(points), len(mesh.faces)
    stats["queries"] += 1
    stats["max_points"] = max(stats["max_points"], n)
    stats["max_faces"] = max(stats["max_faces"], f)
    if n > max_points:
        stats["tripped"] = "points"
    elif f > max_faces:
        stats["tripped"] = "faces"
    if stats["tripped"]:
        print(json.dumps(stats), flush=True)
        raise SystemExit(3)
    return real_closest_point(mesh, points)


trimesh.proximity.closest_point = guarded


def box(centre, half):
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float) * np.asarray(half, float) \
        + np.asarray(centre, float)
    tris = []
    for a, b, c, d in [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]:
        tris += [[corners[a], corners[b], corners[c]], [corners[a], corners[c], corners[d]]]
    return np.array(tris)


rng = np.random.default_rng(20261116)
I, J = 420, 340  # cells over 1.7 m x 1.0 m: 2 * I * J = 285,600 triangles
xs, ys = np.linspace(0.0, 1.7, I + 1), np.linspace(0.0, 1.0, J + 1)
X, Y = np.meshgrid(xs, ys, indexing="ij")
Z = 0.002 * rng.standard_normal(X.shape) + 0.001 * np.sin(9 * X) * np.cos(7 * Y)  # a rough, wavy surface
V = np.stack([X, Y, Z], axis=-1)
a, b, c, d = V[:-1, :-1], V[1:, :-1], V[1:, 1:], V[:-1, 1:]
grid = np.concatenate([np.stack([a, b, c], axis=2).reshape(-1, 3, 3), np.stack([a, c, d], axis=2).reshape(-1, 3, 3)])
tris = np.concatenate([grid] + [box(c0, h0) for c0, h0 in [((0.3, 0.3, 0.05), (0.06, 0.06, 0.05)), ((1.2, 0.7, 0.1), (0.1, 0.1, 0.1)),
                                                              ((0.8, 0.2, 0.08), (0.2, 0.03, 0.08)), ((1.5, 0.2, 0.12), (0.05, 0.1, 0.12)),
                                                              ((0.5, 0.8, 0.04), (0.1, 0.1, 0.04))]])

# one wrist camera's path: a loop over the work area, 2-4 mm between steps (the eye's step limit is 5 mm)
s = np.arange(steps) / steps
eyes = np.c_[0.85 + 0.35 * np.cos(2 * np.pi * 2 * s), 0.5 + 0.3 * np.sin(2 * np.pi * 3 * s), 0.05 + 0.01 * np.sin(2 * np.pi * 5 * s)]
points = np.array([cc.camera_points(e, np.eye(3), 256.06095666135235, 224, 224) for e in eyes])  # (steps, 10, 3)

kwargs = {}
if mode == "whole":
    kwargs["static_chunk_steps"] = 10 ** 9
elif mode == "nocrop":
    kwargs["static_pad_m"] = math.inf
static = cc.StaticSurfaces({"kitchen_scan": tris})
t0 = time.perf_counter()
out = cc.check_steps({"wrist_left": points}, ["P2b"] * (steps // 12), static=static, **kwargs)
seconds = time.perf_counter() - t0
print(json.dumps({"tripped": None, "seconds": seconds, "rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
                  "faces": int(len(tris)), "ok": out["ok"], "reason": out["reason"], "min_clearance_mm": out["min_clearance_mm"],
                  "min_exact": out["min_exact"], "queries": stats["queries"], "max_points": stats["max_points"],
                  "max_faces": stats["max_faces"]}), flush=True)
'''


def _run(mode):
    """(exit code, the probe's last JSON line) for one mode: normal, whole (chunking off) or nocrop (cropping off)."""
    proc = subprocess.run([sys.executable, "-c", PROBE, str(TWOARM), mode, str(STEPS), str(MAX_QUERY_POINTS), str(MAX_QUERY_FACES)],
                          capture_output=True, text=True, timeout=900)
    lines = [line for line in proc.stdout.splitlines() if line.startswith("{")]
    assert lines, f"the probe printed no result (exit {proc.returncode}): {proc.stderr[-2000:]}"
    return proc.returncode, json.loads(lines[-1])


def test_one_real_run_of_static_clearance_fits_the_memory_and_the_time_bounds():
    rc, r = _run("normal")
    assert rc == 0 and r["tripped"] is None, r
    assert r["faces"] >= SCAN_TRIANGLES_MIN, r
    assert r["queries"] == math.ceil(STEPS / 50), r  # one query per 50-step block
    assert r["max_points"] <= 50 * 10 and r["max_faces"] < r["faces"], r
    assert r["rss_mb"] <= MAX_RSS_MB, f"peak memory {r['rss_mb']:.0f} MB is over the bound of {MAX_RSS_MB} MB: {r}"
    assert r["seconds"] <= MAX_SECONDS, f"time {r['seconds']:.1f} s is over the bound of {MAX_SECONDS} s: {r}"


def test_a_planted_whole_path_query_trips_the_guard_before_it_exhausts_the_memory():
    rc, r = _run("whole")
    assert rc == TRIPPED and r["tripped"] == "points", r


def test_a_planted_uncropped_surface_trips_the_guard_before_it_exhausts_the_memory():
    rc, r = _run("nocrop")
    assert rc == TRIPPED and r["tripped"] == "faces", r
