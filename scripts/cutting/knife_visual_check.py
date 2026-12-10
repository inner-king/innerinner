# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""The conditions a new knife USD must meet before a run takes it as a knife with the old knife's physics (KNIFE_REPLACEMENT_PLAN r1,
section 2). Pure numpy and scipy: the .usda is read as text, as t2_knife_geometry reads it.

``check(candidate, reference)`` measures each condition and returns {"conditions": {name: {"ok", ...values}}, "ok": all}. The reference is the
v4 knife's USD (the physics the candidate must keep). Run on the v4 file against itself it passes every condition; that is the test of the
test (tests/test_elrobot_knife.py), which also breaks one condition at a time on copies.

  1 outline        every vertex of the candidate's visual meshes lies inside the union of the reference's collision hulls (the convex hulls of
                   the ``collisions`` meshes of the REFERENCE: the physics does not change), within the tolerance of its mesh (OUTLINE_TOL_MM)
  2 edge_d1        the edge of the candidate's ``visuals/blade``, read as t2_knife_geometry.extract_curve reads it, is within the D1 tolerance
                   (EDGE_TOL_MM = 0.1 mm) of the solver's edge (T2_KNIFE), at the vertices and at the midpoints
  3 prims          ``knife_wrist_link/visuals`` has top-level meshes ``blade``, ``bolster`` and ``handle`` and every transform from the link down
                   to each visual mesh is the identity
  4 physics_bytes  the text of the ``collisions`` Xform, and the text of the ``knife_wrist_link`` header (its RigidBody and Mass API, the mass,
                   its transform), are byte for byte the reference's
  5 textures       every image file the candidate's USD names is one of the entry's pinned textures, and each pin's file hashes to its sha256
"""
import hashlib
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TWOARM = HERE.parents[1] / "scripts" / "elrobot" / "twoarm"
for _p in (HERE, TWOARM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import t2_knife_geometry as G  # noqa: E402

#: How far outside the old collision hulls a visual vertex may be [mm], by mesh: the blade 0.05, the bolster and the handle 0. [hand] DECIDED
#: AFTER the measurement (the coordinator, 2026-12-03, after the v5 blade was seen 0.023 mm outside): the tolerance was not set before the
#: file was read. The reasons: (1) these are visual meshes: the collision and the solver's knife are not touched by them; (2) 0.023 mm is
#: under 1/40 of a pixel of the cameras; (3) the old hulls come from the old visual edge, a 5 mm polyline, and the new edge follows T2_KNIFE's
#: curve to meet condition 2 (D1 <= 0.1 mm), which is where the difference comes from. The bolster and the handle keep 0 (within
#: FLOAT_MARGIN_MM, the float noise of the hull's plane distance: the v5 handle measures 1e-7 mm). KNIFE_REPLACEMENT_PLAN r2.
OUTLINE_TOL_MM = {"blade": 0.05, "bolster": 0.0, "handle": 0.0}
FLOAT_MARGIN_MM = 1e-6  # [hand] the arithmetic's noise in a distance of a point to a hull's planes
REQUIRED_VISUALS = ("blade", "bolster", "handle")
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".exr", ".tga", ".tif", ".tiff", ".bmp", ".webp")
_ASSET = re.compile(r"@([^@\n]+)@")


def _link_header(text):
    """The text of ``knife_wrist_link`` from its def to its first child Xform (its API schemas, mass and transform)."""
    start = text.index('def Xform "knife_wrist_link"')
    return text[start: text.index('def Xform "visuals"', start)]


def _meshes(text, scope):
    """[(name, depth, points)] of every Mesh under Xform ``scope``, in file order; ``depth`` is its indentation (4 spaces a level)."""
    block = G._scope_text(text, scope)
    out = []
    marks = [(m.start(), m.group(1), len(m.group(0)) - len(m.group(0).lstrip())) for m in re.finditer(r'^( *)def Mesh "([^"]+)"', block, re.M)]
    for k, m in enumerate(re.finditer(r'^( *)def Mesh "([^"]+)"', block, re.M)):
        end = marks[k + 1][0] if k + 1 < len(marks) else len(block)
        mesh = block[m.start(): end]
        pm = G._POINTS.search(mesh)
        pts = np.asarray([[float(v) for v in t.split(",")] for t in G._TUPLE.findall(pm.group(1))], dtype=float) if pm else np.zeros((0, 3))
        out.append((m.group(2), len(m.group(1)), pts, mesh))
    return out


def _outside_mm(points, hull_points):
    """For each point, how far outside the convex hull of ``hull_points`` it is, in mm (<= 0 inside): the largest facet-plane distance."""
    from scipy.spatial import ConvexHull

    eq = ConvexHull(hull_points).equations  # n . x + d <= 0 inside, n a unit normal: the signed distance to the facet's plane
    return 1e3 * (points @ eq[:, :3].T + eq[:, 3]).max(axis=1)


def outline(candidate_text, reference_text, tol_mm=OUTLINE_TOL_MM):
    """Every visual vertex is inside the union of the reference's collision hulls within the tolerance of its mesh (``tol_mm``: a dict by
    mesh name, a number for all, or None to only record; a mesh with no entry is held to 0)."""
    meshes = _meshes(candidate_text, "visuals")
    hulls = [pts for _, _, pts, _ in _meshes(reference_text, "collisions")]
    pts = np.vstack([p for _, _, p, _ in meshes])
    out = np.min([_outside_mm(pts, h) for h in hulls], axis=0)  # inside the union: the part it is nearest to
    worst = float(out.max())
    by_mesh = {}
    start = 0
    for name, _, p, _ in meshes:
        by_mesh[name] = max(by_mesh.get(name, -np.inf), float(out[start: start + len(p)].max()))
        start += len(p)
    if tol_mm is None:  # recorded, not judged
        ok, limits = None, None
    else:
        limits = {name: (tol_mm.get(name, 0.0) if isinstance(tol_mm, dict) else float(tol_mm)) for name in by_mesh}
        ok = bool(all(by_mesh[name] <= limits[name] + FLOAT_MARGIN_MM for name in by_mesh))
    return {"ok": ok, "worst_outside_mm": worst, "by_mesh_mm": by_mesh, "vertices": int(len(pts)), "tolerance_mm": limits}


def edge_d1(candidate_path, pin_sha256):
    """D1 as t2_knife_geometry.extract_curve reads it: the pinned file, ``visuals/blade`` read as text, the edge per distinct x, and its
    deviation from T2_KNIFE (those are extract_curve's own first steps: its later analysis of the v4 blade's spine and wedge divides by the
    wedge's thickness change, which a blade of another section does not have, so it is not run here)."""
    path = Path(candidate_path)
    digest = G.file_sha256(path)
    if digest != pin_sha256:
        raise ValueError(f"{path} is not the pinned knife USD: sha256 {digest}, pinned {pin_sha256}")
    rows = G.blade_profile(G.mesh_points(path.read_text(), "visuals"))
    dev = G.edge_deviation(G.T2_KNIFE, rows)
    worst = max(dev["max_vertex_mm"], dev["max_midpoint_mm"])
    return {"ok": bool(G.within_tolerance(worst)), "max_vertex_mm": dev["max_vertex_mm"], "max_midpoint_mm": dev["max_midpoint_mm"],
            "tolerance_mm": G.EDGE_TOL_MM, "rows": len(rows)}


def prims(text):
    problems = []
    meshes = _meshes(text, "visuals")
    top = [name for name, depth, _, _ in meshes if depth == min(d for _, d, _, _ in meshes)]
    for need in REQUIRED_VISUALS:
        if need not in top:
            problems.append(f"no top-level visuals/{need}")
    try:  # the reading's own refusal of a transform: the link, and every mesh of visuals
        G._check_identity(text[text.index('def Xform "knife_wrist_link"'): text.index('def Xform "visuals"')], "knife_wrist_link")
        visuals = G._scope_text(text, "visuals")
        G._check_identity(visuals[: visuals.index("def Mesh")], "visuals")
        for name, _, _, mesh in meshes:
            G._check_identity(mesh, f"visual mesh {name}")
    except ValueError as err:
        problems.append(str(err))
    return {"ok": not problems, "problems": problems, "visual_meshes": [m[0] for m in meshes]}


def physics_bytes(candidate_text, reference_text):
    same_collisions = G._scope_text(candidate_text, "collisions") == G._scope_text(reference_text, "collisions")
    same_header = _link_header(candidate_text) == _link_header(reference_text)
    return {"ok": bool(same_collisions and same_header), "collisions_identical": bool(same_collisions), "link_header_identical": bool(same_header)}


def textures(text, usd_path, pins):
    """Every image file the USD names (a path relative to the USD's folder) is a pinned texture of the entry, every pin is named by the USD,
    and each pin is its file's."""
    folder = Path(usd_path).resolve().parent
    named = sorted({str((folder / p).resolve()) for p in _ASSET.findall(text) if Path(p).suffix.lower() in IMAGE_SUFFIXES})
    pinned = {str(Path(p["path"]).resolve()): n for n, p in pins.items()}
    problems = [f"{Path(n).name} is named by the USD and not pinned" for n in named if n not in pinned]
    problems += [f"texture {pinned[p]} is pinned and the USD does not name it" for p in pinned if p not in named]
    for name, pin in pins.items():
        try:
            got = hashlib.sha256(Path(pin["path"]).read_bytes()).hexdigest()
        except OSError as err:
            problems.append(f"texture {name}: {err}")
            continue
        if pin["sha256"] is None or got != pin["sha256"]:
            problems.append(f"texture {name}: sha256 {got} is not the pinned {pin['sha256']}")
    return {"ok": not problems, "problems": problems, "named": [Path(n).name for n in named], "pinned": sorted(pins)}


EDGE_HEIGHT_MM = 1.2  # [hand] the height above the edge where the edge's thickness is read (v5's grind meets its face there)


def _section_widths(points, x):
    """The widths in y of the blade's section at one x, by height: [(z, width)] over the distinct heights of the vertices at that x."""
    col = points[np.abs(points[:, 0] - x) <= 1e-9]
    zs = np.unique(np.round(col[:, 2], 9))
    return [(float(z), float(np.ptp(col[np.abs(col[:, 2] - z) <= 1e-9][:, 1]))) for z in zs]


def thickness_profile(text, edge_height_mm=EDGE_HEIGHT_MM):
    """The blade's thickness along its length, per distinct x of ``visuals/blade``: the largest width of the section (``max_mm``) and its width
    ``edge_height_mm`` above the edge (``edge_mm``, linear between the section's vertex heights). A section is the vertices at one x."""
    pts = G.mesh_points(text, "visuals")
    xs = np.unique(np.round(pts[:, 0], 9))
    rows = []
    for x in xs:
        section = _section_widths(pts, x)
        z = np.array([s[0] for s in section])
        w = np.array([s[1] for s in section])
        edge_z = z.min()
        rows.append({"x": float(x), "max_mm": float(1e3 * w.max()), "edge_mm": float(1e3 * np.interp(edge_z + 1e-3 * edge_height_mm, z, w)),
                     "height_mm": float(1e3 * (z.max() - z.min()))})
    return rows


def thickness_record(candidate_text, reference_text):
    """What the candidate's blade is thick, against the reference's, as a record (not a condition: no verdict reads it). Per x of the
    candidate: its largest width and its width ``EDGE_HEIGHT_MM`` above the edge, the reference's at the same x (linear between the
    reference's rows) and the difference (candidate less reference), in mm; and the largest and mean differences."""
    cand, ref = thickness_profile(candidate_text), thickness_profile(reference_text)
    rx = np.array([r["x"] for r in ref])
    out = []
    for r in cand:
        ref_max = float(np.interp(r["x"], rx, [q["max_mm"] for q in ref]))
        ref_edge = float(np.interp(r["x"], rx, [q["edge_mm"] for q in ref]))
        out.append({"x": r["x"], "max_mm": r["max_mm"], "edge_mm": r["edge_mm"], "ref_max_mm": ref_max, "ref_edge_mm": ref_edge,
                    "diff_max_mm": r["max_mm"] - ref_max, "diff_edge_mm": r["edge_mm"] - ref_edge})
    d_max = np.array([o["diff_max_mm"] for o in out])
    d_edge = np.array([o["diff_edge_mm"] for o in out])
    return {"edge_height_mm": EDGE_HEIGHT_MM, "rows": out, "largest_abs_diff_max_mm": float(np.abs(d_max).max()),
            "mean_diff_max_mm": float(d_max.mean()), "largest_abs_diff_edge_mm": float(np.abs(d_edge).max()),
            "mean_diff_edge_mm": float(d_edge.mean()),
            "note": "recorded, never judged: the solver's knife (T2_KNIFE) has an edge of 0.40 mm and a spine of 1.87 mm"}


def check(candidate_path, reference_path, pin_sha256, texture_pins=None, outline_tol_mm=OUTLINE_TOL_MM):
    """Every condition on a candidate USD against the reference's physics. ``pin_sha256``: the candidate's own pin (the edge reading refuses
    a file that is not it); ``texture_pins``: the entry's textures (name -> {path, sha256}), {} for none."""
    candidate_text, reference_text = Path(candidate_path).read_text(), Path(reference_path).read_text()
    conditions = {
        "outline": outline(candidate_text, reference_text, outline_tol_mm),
        "edge_d1": edge_d1(candidate_path, pin_sha256),
        "prims": prims(candidate_text),
        "physics_bytes": physics_bytes(candidate_text, reference_text),
        "textures": textures(candidate_text, candidate_path, texture_pins or {}),
    }
    return {"conditions": conditions, "ok": all(c["ok"] for c in conditions.values() if c["ok"] is not None),
            "recorded_not_judged": [n for n, c in conditions.items() if c["ok"] is None],
            "records": {"thickness": thickness_record(candidate_text, reference_text)}, "candidate": str(candidate_path),
            "candidate_sha256": hashlib.sha256(Path(candidate_path).read_bytes()).hexdigest(), "reference": str(reference_path)}
