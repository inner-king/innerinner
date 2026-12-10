# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The solver's knife for T2 and the v4 knife it stands for (W7, coder 1, 2026-11-15; REQUEST_T2_mpm_ko.md row 3).

``T2_KNIFE`` is the solver's ``KnifeGeometry`` for the v4 knife: half_length 0.08 m, belly_length 0.064 m, tip_rise 0.016 m. Its other
fields keep their defaults, and how they differ from the USD is recorded as numbers (``knife_differences``), not judged. The solver's
knife frame has its origin at the edge's midpoint, x along the edge to the tip, y the blade's normal, z towards the spine.

``KNIFE_IN_LINK`` is the knife frame in the knife's link frame: a translation of (0.08, 0, 0) with no turn. The link is the USD's
``knife_wrist_link`` (no transform of its own), and its blade runs x = 0 .. 0.16 m, so the origin sits at x = 0.08 on the straight edge.

How the USD edge is read (``extract_curve``). The file is ASCII (.usda), so its points are read as text; no pxr is needed.
1. The blade mesh under ``visuals`` is the edge's source. Its vertices take their distinct x values (33 values). At each x the lowest
   vertices are the edge: the edge height is their z, and the edge centre is the midpoint of their y range.
2. ``edge_deviation`` compares the edge height with ``T2_KNIFE.edge_height(u)``, u = x - 0.08 (the knife frame), at the vertices and at
   the midpoints of neighbouring vertices (the mesh is straight between them). The two largest differences are recorded in mm with the u
   where each occurs.
3. The file's SHA-256 must be the pinned one (USD_SHA256, the guard's ``knife_usd`` pin), and the mesh and its link must have the
   identity transform, or the reading is refused.
The reading is written once to tests/data/t2_knife_edge_curve.json (``python -m t2_knife_geometry --write``); the tests read that file,
and re-read the USD when it is there.

EDGE_TOL_MM = 0.1 is the agreement required between the solver's edge and the USD's (D1).
"""

import argparse, os
import dataclasses
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

from simfoundry.cutting.knife import KnifeGeometry

#: The solver's knife for T2 (the v4 knife, row 3 of the request). The defaults of the other fields are kept.
#: The request's knife (row 3 of REQUEST_T2_mpm_ko.md, "앞"): the three numbers, the other fields at their defaults.
T2_KNIFE_REQUEST = KnifeGeometry(half_length=0.08, belly_length=0.064, tip_rise=0.016)
#: The solver's knife after the fit to the v4 USD ("뒤", W7b). The edge and spine thicknesses are the USD's measured means (straight
#: edge 0.40 mm; heel-half spine 1.87 mm), within 0.005 mm.
#: spine_taper = 0.101807 m is the best one-parameter fit of the spine (the rule: the taper that minimises the largest |model spine - USD
#: spine| over the USD vertices and the midpoints between them, 0.1 mm grid then fine search). The fit's largest residual is 1.331 mm
#: (u = 0.0525 m), above the hand-set tolerance SPINE_TOL_MM = 1.0 mm, so the spine is NOT within tolerance. The coordinator adopted
#: the best fit after seeing it (after the fact, 11-15): 0.33 dx, and 6.4 times better than the default taper (8.5 mm). The residual has
#: two equal and opposite extremes: -1.331 mm at u = 0 (model low) and +1.331 mm at u = 0.0525 m (model high). A second shape
#: variable would change the Warp kernel (mpm.py 173-175) and knife.py, so the shape stays a one-parameter fit: a known limit. The
#: spine is reopened only if a V-gate result shows particles touching the spine region.
#: bevel_height = 0.045 m (the blade's height). Rule, stated before the check: the USD blade is a straight wedge from the edge row to the
#: spine row, so the linear thickness section covers the whole blade height ("linear wedge -> blade height").
#: Bevel tolerance 0.05 mm: not met (max 0.367 mm over z 0-30 mm). Cause: the USD spine thickness varies along the blade (2.2 mm at
#: u = -80 mm, 1.54 mm at u = 0, 0.92 mm near the tip), and the solver has one spine_thickness (1.87 mm). The heel wedge half-angle where
#: the tofu sits matches (0.936 deg). Adopted by the coordinator after seeing the table (post hoc), by the pre-stated rule "linear wedge
#: -> blade height". 43.44 mm (0.361 mm) is not chosen, because the rule, not the residual, decides.
#: A known limit, as the taper is: the thickness varies with u. The V gate reopens the wedge only if it points at the wedge.
T2_KNIFE = KnifeGeometry(half_length=0.08, belly_length=0.064, tip_rise=0.016, spine_taper=0.101807,
                         edge_thickness=0.40e-3, spine_thickness=1.87e-3, bevel_height=0.045)
#: The tolerance the spine's fit is judged by (hand-set, 11-15 before the fit): |model spine - USD spine| <= this, in mm.
SPINE_TOL_MM = 1.0
#: The thickness check's height range above the edge, in mm: [0, BEVEL_Z_MAX_MM], and only where the USD blade has material (coordinator, 11-15).
BEVEL_Z_MAX_MM = 30.0
#: The tolerance the thickness curve is judged by, in mm (set before the thickness check, lead's proposal, 11-15): |model - USD| <= this at
#: every compared (u, z).
THICK_TOL_MM = 0.05


def within_spine_tolerance(error_mm):
    """Whether a spine difference in mm is within SPINE_TOL_MM (a difference equal to the tolerance is within)."""
    return abs(float(error_mm)) <= SPINE_TOL_MM


def within_thickness_tolerance(error_mm):
    """Whether a thickness difference in mm is within THICK_TOL_MM (a difference equal to the tolerance is within)."""
    return abs(float(error_mm)) <= THICK_TOL_MM
#: The planned tofu's u range along the knife's frame, the union over the 97 corners of the plan (review_codelead_1114/r2_results/
#: r2_tofu_u_range.json: tofu_u_lo_mm min, tofu_u_hi_mm max), and the tofu's top above the edge's straight line (R3b end, 30.0 mm).
TOFU_U_RANGE_MM = (-76.913, 28.948)
TOFU_TOP_ABOVE_EDGE_MM = 30.0
#: The knife frame in the knife's link frame: origin at (0.08, 0, 0), no turn.
KNIFE_IN_LINK = np.array([[1.0, 0.0, 0.0, 0.08],
                          [0.0, 1.0, 0.0, 0.0],
                          [0.0, 0.0, 1.0, 0.0],
                          [0.0, 0.0, 0.0, 1.0]])
#: The v4 knife's USD and the SHA-256 pinned for it (t2_asset_guard's knife_usd).
USD_PATH = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/elrobot_usd/final/elrobot_b1_007_v4_knife/objects/robot/elrobot/usd/knife_wrist.usda'
))
USD_SHA256 = "a9800a3b276a5cb531f032becb570bd8052212e3090475fd2de1f6d55ffd1071"
#: The agreement the edge must keep, in mm (D1). The one place the number is written.
EDGE_TOL_MM = 0.1
#: The file the reading is written to, next to the tests.
CURVE_FILE = Path(__file__).resolve().parents[3] / "tests" / "data" / "t2_knife_edge_curve.json"

_TUPLE = re.compile(r"\(([^()]*)\)")
_POINTS = re.compile(r"point3f\[\] points = \[(.*?)\]", re.S)
_IDENTITY_OPS = {"translate": (0.0, 0.0, 0.0), "orient": (1.0, 0.0, 0.0, 0.0), "scale": (1.0, 1.0, 1.0)}


def within_tolerance(error_mm):
    """Whether a difference in mm agrees within EDGE_TOL_MM (a difference equal to the tolerance agrees)."""
    return abs(float(error_mm)) <= EDGE_TOL_MM


def file_sha256(path):
    """The SHA-256 of a file, as a hex string."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _scope_text(text, scope):
    """The text of Xform <scope>: from its header to the next top-level Xform (visuals, collisions) or the end."""
    start = text.index(f'def Xform "{scope}"')
    end = text.find('def Xform "', start + 10)
    return text[start:end if end >= 0 else len(text)]


def _check_identity(block, where):
    """Refuses a block whose transform ops are not the identity (the reading takes the mesh's points as the link frame's)."""
    for op, value in _IDENTITY_OPS.items():
        for m in re.finditer(rf"xformOp:{op} = \(([^()]*)\)", block):
            got = tuple(float(v) for v in m.group(1).split(","))
            if not np.allclose(got, value, atol=1e-12):
                raise ValueError(f"{where} has a transform ({op} = {got}); the reading needs the identity")


def mesh_points(text, scope="visuals", name="blade"):
    """The points of mesh ``name`` under Xform ``scope`` of a knife USD text, in the knife link's frame (refused if transformed)."""
    if scope not in ("visuals", "collisions"):
        raise ValueError(f"scope must be visuals or collisions: {scope!r}")
    link_start = text.index('def Xform "knife_wrist_link"')
    _check_identity(text[link_start: text.index('def Xform "visuals"')], "knife_wrist_link")
    block = _scope_text(text, scope)
    m = re.search(rf'def Mesh "{name}"', block)
    if m is None:
        raise ValueError(f"no mesh {name!r} under {scope}")
    nxt = block.find("def Mesh", m.end())
    mesh = block[m.start(): nxt if nxt >= 0 else len(block)]
    _check_identity(mesh, f"mesh {name} ({scope})")
    pm = _POINTS.search(mesh)
    if pm is None:
        raise ValueError(f"mesh {name} has no points")
    pts = [[float(v) for v in t.split(",")] for t in _TUPLE.findall(pm.group(1))]
    return np.asarray(pts, dtype=float)


def blade_profile(points):
    """Per distinct x of the blade's vertices: the edge height (lowest z), the edge centre's y and the edge's thickness in y, the
    spine height (highest z) and the spine's width in y. A list of dicts, in x order (the values in metres)."""
    P = np.asarray(points, dtype=float)
    rows = []
    for x in np.unique(np.round(P[:, 0], 9)):
        sel = P[np.abs(P[:, 0] - x) <= 1e-9]
        zmin, zmax = sel[:, 2].min(), sel[:, 2].max()
        edge = sel[sel[:, 2] <= zmin + 1e-9]
        top = sel[sel[:, 2] >= zmax - 1e-9]
        rows.append({
            "x": float(x), "z_edge": float(zmin),
            "y_edge": float(0.5 * (edge[:, 1].min() + edge[:, 1].max())),
            "edge_thickness": float(edge[:, 1].max() - edge[:, 1].min()),
            "z_spine": float(zmax),
            "spine_thickness": float(top[:, 1].max() - top[:, 1].min()),
        })
    return rows


def model_edge_z(geom, x_link, knife_in_link=KNIFE_IN_LINK):
    """The solver's edge height at link-frame x (m): edge_height(u) with u the knife-frame x (the link's x minus the origin's)."""
    u = np.asarray(x_link, dtype=float) - knife_in_link[0, 3]
    return geom.edge_height(u)


def model_spine_z(geom, x_link, knife_in_link=KNIFE_IN_LINK):
    u = np.asarray(x_link, dtype=float) - knife_in_link[0, 3]
    return geom.spine_height(u)


def edge_deviation(geom, rows, knife_in_link=KNIFE_IN_LINK):
    """The solver's edge against the USD's edge, in mm: the largest difference at the vertices and at the midpoints of neighbouring
    vertices (where the mesh is straight), each with the knife-frame u where it occurs."""
    x = np.array([r["x"] for r in rows])
    z = np.array([r["z_edge"] for r in rows])
    dv = z - model_edge_z(geom, x, knife_in_link)
    xm = 0.5 * (x[:-1] + x[1:])
    zm = 0.5 * (z[:-1] + z[1:])
    dm = zm - model_edge_z(geom, xm, knife_in_link)
    iv, im = int(np.argmax(np.abs(dv))), int(np.argmax(np.abs(dm)))
    return {
        "max_vertex_mm": float(1e3 * abs(dv[iv])), "u_vertex_m": float(x[iv] - knife_in_link[0, 3]),
        "max_midpoint_mm": float(1e3 * abs(dm[im])), "u_midpoint_m": float(xm[im] - knife_in_link[0, 3]),
    }


def bevel_height_usd_m(row, target_drop_m=0.05e-3):
    """The height (m, above the edge) where the USD blade's thickness first reaches its spine thickness minus target_drop_m.

    The USD blade's cross-section has only two levels (the edge row and the spine row) and its sides are straight between them, so the
    thickness is linear in height: the height is the blade height times (target - edge thickness) / (spine - edge thickness)."""
    edge, spine = row["edge_thickness"], row["spine_thickness"]
    target = spine - target_drop_m
    return float((row["z_spine"] - row["z_edge"]) * (target - edge) / (spine - edge))


def wedge_half_angle_deg(rise_m, height_m):
    """The half angle, in degrees, of a wedge's side from its spine line: the thickness rises rise_m over height_m."""
    return math.degrees(math.atan(rise_m / height_m))


def thickness_fit(rows, geom=T2_KNIFE, knife_in_link=KNIFE_IN_LINK, z_max_mm=BEVEL_Z_MAX_MM):
    """The solver's blade thickness against the USD's, in mm: the largest and the smallest of (model - USD) with their u and z.

    The heights compared are z in [0, min(z_max, the USD blade's height)] above the edge, per USD row, where the USD blade has material.
    The model's full thickness is edge + (spine - edge) * min(z / bevel_height, 1); the USD's is linear in z up to its own spine height,
    so each difference is linear between 0, the bevel height and the top, and those points give the exact extremes."""
    z_max = 1e-3 * z_max_mm
    edge_m, spine_m, bevel_m = geom.edge_thickness, geom.spine_thickness, geom.bevel_height
    hi, lo = (-math.inf, None, None), (math.inf, None, None)
    for r in rows:
        height = r["z_spine"] - r["z_edge"]
        if height <= 0.0:
            continue
        top = min(z_max, height)
        zs = np.unique(np.clip([0.0, min(bevel_m, top), top], 0.0, top))
        usd = r["edge_thickness"] + (r["spine_thickness"] - r["edge_thickness"]) * np.clip(zs / height, 0.0, 1.0)
        model = edge_m + (spine_m - edge_m) * np.clip(zs / bevel_m, 0.0, 1.0)
        d = 1e3 * (model - usd)
        u_mm = 1e3 * (r["x"] - knife_in_link[0, 3])
        i_hi, i_lo = int(np.argmax(d)), int(np.argmin(d))
        if d[i_hi] > hi[0]:
            hi = (float(d[i_hi]), u_mm, float(1e3 * zs[i_hi]))
        if d[i_lo] < lo[0]:
            lo = (float(d[i_lo]), u_mm, float(1e3 * zs[i_lo]))
    if hi[1] is None:
        raise ValueError("no USD row has blade material in the compared heights")
    max_abs = max(abs(hi[0]), abs(lo[0]))
    return {
        "bevel_height_mm": float(1e3 * bevel_m), "z_max_mm": float(z_max_mm),
        "max_model_minus_usd_mm": hi[0], "max_u_mm": hi[1], "max_z_mm": hi[2],
        "min_model_minus_usd_mm": lo[0], "min_u_mm": lo[1], "min_z_mm": lo[2],
        "max_abs_mm": max_abs, "tol_mm": THICK_TOL_MM, "within_tol": bool(within_thickness_tolerance(max_abs)),
        "half_angle_deg": wedge_half_angle_deg(0.5 * (spine_m - edge_m), bevel_m),
    }


def bevel_candidates(rows):
    """thickness_fit for three bevel heights: the default (20 mm), the measured one (the USD heel rows: the height where the thickness first
    reaches its spine value minus 0.05 mm, 43.44 mm) and the decided one (T2_KNIFE's, 45 mm)."""
    measured = float(np.mean([bevel_height_usd_m(r) for r in rows if r["x"] <= KNIFE_IN_LINK[0, 3] + 1e-9]))
    cands = {"default_20mm": 0.02, "measured_usd_heel": measured, "decided_T2_KNIFE": T2_KNIFE.bevel_height}
    return {name: thickness_fit(rows, dataclasses.replace(T2_KNIFE, bevel_height=b)) for name, b in cands.items()}


def spine_fit(rows, geom=T2_KNIFE, knife_in_link=KNIFE_IN_LINK):
    """The solver's spine against the USD's spine, in mm: the largest difference over the vertices and the midpoints, with its u."""
    x = np.array([r["x"] for r in rows])
    z = np.array([r["z_spine"] for r in rows])
    xs = np.concatenate([x, 0.5 * (x[:-1] + x[1:])])
    zs = np.concatenate([z, 0.5 * (z[:-1] + z[1:])])
    d = model_spine_z(geom, xs, knife_in_link) - zs
    i = int(np.argmax(np.abs(d)))
    return {"max_abs_mm": float(1e3 * abs(d[i])), "u_m": float(xs[i] - knife_in_link[0, 3]), "tol_mm": SPINE_TOL_MM,
            "within_tol": bool(within_spine_tolerance(1e3 * d[i]))}


def tofu_clearance(rows, geom=T2_KNIFE, knife_in_link=KNIFE_IN_LINK, u_range_mm=TOFU_U_RANGE_MM,
                   top_mm=TOFU_TOP_ABOVE_EDGE_MM):
    """The spine's clearance over the tofu's top, over the tofu's u range (knife frame, mm).

    The clearance is the spine height minus the tofu top's height above the edge's straight line (30 mm). The USD and the solver's
    knife are sampled at the USD vertices, the midpoints between them and both ends of the range (the USD spine is linear between
    vertices). Reports the minimum clearance of each with its u, and the largest of (solver - USD) spine height: positive where the
    solver's knife keeps more room than the USD knife, the size of a contact the solver could miss."""
    lo, hi = (v * 1e-3 for v in u_range_mm)
    x = np.array([r["x"] for r in rows])
    z = np.array([r["z_spine"] for r in rows])
    xs = np.concatenate([x, 0.5 * (x[:-1] + x[1:]), [knife_in_link[0, 3] + lo, knife_in_link[0, 3] + hi]])
    xs = np.sort(xs[(xs >= knife_in_link[0, 3] + lo - 1e-12) & (xs <= knife_in_link[0, 3] + hi + 1e-12)])
    zusd = np.interp(xs, x, z)
    zmod = model_spine_z(geom, xs, knife_in_link)
    usd_clear = zusd - top_mm * 1e-3
    mod_clear = zmod - top_mm * 1e-3
    iu, im = int(np.argmin(usd_clear)), int(np.argmin(mod_clear))
    diff = zmod - zusd
    idiff = int(np.argmax(diff))
    u = xs - knife_in_link[0, 3]
    return {
        "u_range_mm": list(u_range_mm), "top_above_edge_mm": top_mm,
        "usd_min_clearance_mm": float(1e3 * usd_clear[iu]), "usd_min_clearance_u_mm": float(1e3 * u[iu]),
        "model_min_clearance_mm": float(1e3 * mod_clear[im]), "model_min_clearance_u_mm": float(1e3 * u[im]),
        "max_model_minus_usd_mm": float(1e3 * diff[idiff]), "max_model_minus_usd_u_mm": float(1e3 * u[idiff]),
    }


def knife_differences(rows, geom=T2_KNIFE, knife_in_link=KNIFE_IN_LINK):
    """The USD's height, edge and spine thicknesses, and its spine line, next to the solver's defaults, as numbers (not judged)."""
    x = np.array([r["x"] for r in rows])
    straight = x <= (knife_in_link[0, 3] + geom.half_length - geom.belly_length) + 1e-9  # the part where the edge is straight
    heel = x <= knife_in_link[0, 3] + 1e-9  # the heel half (u <= 0): the spine is at its full height there
    dz = np.array([r["z_spine"] for r in rows]) - model_spine_z(geom, x, knife_in_link)
    iz = int(np.argmax(np.abs(dz)))
    drop = np.array([r["z_spine"] for r in rows]) < rows[0]["z_spine"] - 0.5e-3  # the first step where the spine is 0.5 mm down
    drop_u = float(x[np.argmax(drop)] - knife_in_link[0, 3]) if drop.any() else None
    rise = 0.5 * (float(np.mean([r["spine_thickness"] for r, h in zip(rows, heel) if h]))
                  - float(np.mean([r["edge_thickness"] for r, s in zip(rows, straight) if s])))  # the USD wedge's half rise
    height = float(np.mean([r["z_spine"] - r["z_edge"] for r, h in zip(rows, heel) if h]))  # its height (heel half)
    return {
        "wedge_half_angle_usd_deg": wedge_half_angle_deg(rise, height),
        "height_usd_mm": float(1e3 * np.mean([r["z_spine"] for r, h in zip(rows, heel) if h])),
        "height_default_mm": float(1e3 * geom.height),
        "edge_thickness_usd_mm": float(1e3 * np.mean([r["edge_thickness"] for r, s in zip(rows, straight) if s])),
        "edge_thickness_default_mm": float(1e3 * geom.edge_thickness),
        "spine_thickness_usd_mm": float(1e3 * np.mean([r["spine_thickness"] for r, h in zip(rows, heel) if h])),
        "spine_thickness_default_mm": float(1e3 * geom.spine_thickness),
        "spine_taper_request_mm": float(1e3 * T2_KNIFE_REQUEST.taper),  # the request's taper (the default, 60.8 mm)
        "spine_taper_solver_mm": float(1e3 * geom.taper),  # the taper the solver uses (the fit, 101.807 mm)
        "spine_line_max_dev_mm": float(1e3 * abs(dz[iz])),
        "spine_line_dev_u_m": float(x[iz] - knife_in_link[0, 3]),
        "bevel_height_usd_mm": float(1e3 * np.mean([bevel_height_usd_m(r) for r, h in zip(rows, heel) if h])),
        "bevel_height_default_mm": 20.0,  # KnifeGeometry.bevel_height, the default (not fitted; recorded only)
        "spine_drop_start_usd_u_m": drop_u,
    }


def extract_curve(usd_path=USD_PATH, pin_sha256=None):
    """The edge reading of the pinned knife USD, as a JSON-ready dict (see the module docstring). Refuses a file that is not the pinned
    one (ValueError). ``pin_sha256``: the sha256 another knife's USD is pinned to (elrobot_knife.KNIFES[key]["usd"]); the v4 knife's
    USD_SHA256 without it, so the two-arm path reads what it always did."""
    path = Path(usd_path)
    digest = file_sha256(path)
    pin = USD_SHA256 if pin_sha256 is None else pin_sha256
    if digest != pin:
        raise ValueError(f"{path} is not the pinned knife USD: sha256 {digest}, pinned {pin}")
    text = path.read_text()
    points = mesh_points(text, "visuals")
    visuals = blade_profile(points)
    origin = np.array([KNIFE_IN_LINK[0, 3], 0.0, 0.0])
    at_origin = next(r for r in visuals if abs(r["x"] - origin[0]) < 1e-9)
    tip = max(visuals, key=lambda r: r["z_edge"])
    return {
        "usd": str(path), "usd_sha256": digest,
        "method": "blade mesh under visuals; per distinct vertex x, the lowest vertices are the edge (height = their z, centre = midpoint "
                  "of their y); spine = highest z; reading as text (ASCII .usda), identity transforms checked",
        "date": "2026-11-15",
        "vertices_per_x": [int(np.sum(np.abs(points[:, 0] - r["x"]) <= 1e-9)) for r in visuals],
        "rows": visuals,
        "edge_through_origin": {"x_link": float(origin[0]), "z_edge_mm": float(1e3 * at_origin["z_edge"]),
                                "y_edge_mm": float(1e3 * at_origin["y_edge"])},
        "tip": {"x_link": tip["x"], "z_edge_mm": float(1e3 * tip["z_edge"]), "toward_plus_x": bool(tip["x"] > origin[0])},
        "deviation": edge_deviation(T2_KNIFE, visuals),
        "knife_differences": knife_differences(visuals),
        "spine_fit": spine_fit(visuals),
        "tofu_clearance": tofu_clearance(visuals),
        "bevel_fit": bevel_candidates(visuals),
    }


def as_record():
    """The knife for a run's record (the schema's solver.knife): every field of T2_KNIFE, knife_in_link and the USD's pinned hash."""
    g = T2_KNIFE
    return {
        "half_length": g.half_length, "belly_length": g.belly_length, "tip_rise": g.tip_rise, "height": g.height,
        "edge_thickness": g.edge_thickness, "spine_thickness": g.spine_thickness, "bevel_height": g.bevel_height,
        "handle_length": g.handle_length, "spine_taper": g.taper,
        "knife_in_link": KNIFE_IN_LINK.tolist(), "usd_sha256": USD_SHA256,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Read the v4 knife's edge from its USD (once) and write the curve file.")
    parser.add_argument("--write", action="store_true", help=f"write {CURVE_FILE}")
    args = parser.parse_args(argv)
    data = extract_curve()
    text = json.dumps(data, indent=1)
    if args.write:
        CURVE_FILE.parent.mkdir(parents=True, exist_ok=True)
        CURVE_FILE.write_text(text + "\n")
        print(f"wrote {CURVE_FILE}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
