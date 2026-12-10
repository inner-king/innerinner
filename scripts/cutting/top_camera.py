# SPDX-License-Identifier: Apache-2.0
"""The top camera of the one-arm generator (--top-camera): read, checked and projected without the simulator.

Why this module imports no simulator: a bad camera file should stop the run before Isaac Sim starts, and the projection check has to
run on a CPU. The file is research 3's ``topdown_camera_<stamp>.json``: a pinhole camera fitted to a photo of the kitchen.

Conventions (the USD camera, as the simulator builds it):

- ``orientation`` is xyzw, camera-to-world, and includes the roll. The camera looks along its -z axis, with +y up.
- The image is square-pixelled, its principal point at the centre, with no distortion.
- A world point X is at camera coordinates ``R_cw^T (X - position)``. Its pixel is
  ``u = fx x / (-z) + cx`` and ``v = cy - fy y / (-z)`` (v grows downwards).
- The JSON's pixels are at its own image size. A render of another size keeps the horizontal field of view and
  scales by ``s = W_render / W_json``: ``u_r = (u - W_json/2) s + W_render/2``, the same for v with H.
"""

import argparse
import hashlib
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: The horizontal aperture the sensor is built with [mm]: the USD default the overview camera's record used (20.995).
APERTURE_MM = 20.995
SENSOR_NAME = "top"
CLIPPING_RANGE = [0.01, 20.0]

#: Tolerances. The screen-ratio and focal checks are the coordinator's and the vertical field check and the quaternion check are
#: hand values (marked in the brief); the projection and read-back tolerances are the brief's.
SCREEN_RATIO_REL = 0.005  # JSON image ratio against the render's, relative
VFOV_TOL_DEG = 0.05
FOCAL_TOL_PX = 0.5
QUAT_NORM_TOL = 1e-6
PROJ_TOL_PX = 0.1  # the fit's points against the sensor's projection (their uv_fit), in render pixels
PRINCIPAL_TOL_PX = 0.01  # the model has the principal point at the image centre; the file's must be there too
READBACK_PX = 0.5
_SHA256 = re.compile(r"[0-9a-fA-F]{64}")
READBACK_MM = 0.1
READBACK_DEG = 0.01

REQUIRED_KEYS = ("image_width", "image_height", "position", "orientation", "hfov_deg", "vfov_deg", "focal_length_px", "source", "fit")


class TopCameraError(ValueError):
    """A top camera file that the run must refuse, or a read-back or projection check that failed."""


@dataclass(frozen=True)
class TopCamera:
    """A checked top camera: the JSON's placement and its sizes, at the JSON's size and at the render's."""

    path: Path
    sha256: str
    md5: str
    content: dict
    width: int  # the JSON's image
    height: int
    render_width: int
    render_height: int
    position: np.ndarray  # world m, (3,)
    orientation: np.ndarray  # xyzw, camera-to-world, (4,)
    hfov_deg: float
    vfov_deg: float
    focal_px: float  # the JSON's focal length in its own pixels


def _finite_floats(value, n, what):
    try:
        out = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as err:
        raise TopCameraError(f"{what}: not {n} numbers ({err})") from err
    if out.shape != (n,) or not np.all(np.isfinite(out)):
        raise TopCameraError(f"{what}: needs {n} finite numbers, got {value!r}")
    return out


def _positive_int(value, what):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0 or int(value) != value:
        raise TopCameraError(f"{what}: needs a positive whole number, got {value!r}")
    return int(value)


def view_angle_deg(hfov_deg, width, height):
    """The vertical field of view a horizontal one gives on a width x height image with square pixels [deg]."""
    return math.degrees(2.0 * math.atan(math.tan(math.radians(hfov_deg) / 2.0) * height / width))


def focal_px_for(hfov_deg, width):
    """The focal length in pixels of a horizontal field of view on an image ``width`` wide."""
    return width / (2.0 * math.tan(math.radians(hfov_deg) / 2.0))


def load(path, render_size=None):
    """Reads and checks a top camera file. Raises TopCameraError with the reason; nothing is built here.

    Args:
        path: the JSON file (research 3's format, see the module docstring).
        render_size: (W, H) of the render, or None for the JSON's own image size.

    Returns:
        A TopCamera.
    """
    path = Path(path)
    raw = path.read_bytes()
    try:
        content = json.loads(raw)
    except ValueError as err:
        raise TopCameraError(f"{path}: not JSON ({err})") from err
    if not isinstance(content, dict):
        raise TopCameraError(f"{path}: the top camera file must be a JSON object")
    missing = [k for k in REQUIRED_KEYS if k not in content]
    if missing:
        raise TopCameraError(f"{path}: missing keys {missing}")
    source = content["source"]
    if not isinstance(source, dict) or not isinstance(source.get("scene_json_sha256"), str) \
            or not _SHA256.fullmatch(source["scene_json_sha256"]):
        raise TopCameraError(f"{path}: source.scene_json_sha256 must be the scene JSON's sha256 (64 hex digits)")
    width = _positive_int(content["image_width"], "image_width")
    height = _positive_int(content["image_height"], "image_height")
    position = _finite_floats(content["position"], 3, "position")
    orientation = _finite_floats(content["orientation"], 4, "orientation")
    if abs(float(np.linalg.norm(orientation)) - 1.0) > QUAT_NORM_TOL:
        raise TopCameraError(f"orientation is not a unit quaternion: |q| = {float(np.linalg.norm(orientation))!r}")
    hfov = float(_finite_floats([content["hfov_deg"]], 1, "hfov_deg")[0])
    if not 0.0 < hfov < 180.0:
        raise TopCameraError(f"hfov_deg must be in (0, 180), got {hfov!r}")
    vfov = float(_finite_floats([content["vfov_deg"]], 1, "vfov_deg")[0])
    focal = float(_finite_floats([content["focal_length_px"]], 1, "focal_length_px")[0])
    vfov_from_hfov = view_angle_deg(hfov, width, height)
    if abs(vfov - vfov_from_hfov) > VFOV_TOL_DEG:
        raise TopCameraError(f"vfov_deg {vfov!r} and 2 atan(tan(hfov/2) H/W) = {vfov_from_hfov!r} differ by more than {VFOV_TOL_DEG} deg")
    focal_from_hfov = focal_px_for(hfov, width)
    if abs(focal - focal_from_hfov) > FOCAL_TOL_PX:
        raise TopCameraError(f"focal_length_px {focal!r} and W/(2 tan(hfov/2)) = {focal_from_hfov!r} differ by more than "
                             f"{FOCAL_TOL_PX} px")
    if "principal_point_px" in content:  # the model's principal point is the image centre; a file that moves it cannot be built
        pp = _finite_floats(content["principal_point_px"], 2, "principal_point_px")
        if float(np.max(np.abs(pp - np.array([width / 2.0, height / 2.0])))) > PRINCIPAL_TOL_PX:
            raise TopCameraError(f"principal_point_px {pp.tolist()} is not the image centre ({width / 2.0}, {height / 2.0}); the "
                                 "sensor's model has its principal point there")
    if render_size is None:
        render_w, render_h = width, height
    else:
        render_w = _positive_int(render_size[0], "--top-size W")
        render_h = _positive_int(render_size[1], "--top-size H")
    ratio_json, ratio_render = width / height, render_w / render_h
    if abs(ratio_json / ratio_render - 1.0) > SCREEN_RATIO_REL:
        raise TopCameraError(f"the JSON image ratio {ratio_json!r} and the render's {ratio_render!r} differ by more than "
                             f"{100 * SCREEN_RATIO_REL} %")
    return TopCamera(path=path, sha256=hashlib.sha256(raw).hexdigest(), md5=hashlib.md5(raw).hexdigest(), content=content,
                     width=width, height=height,
                     render_width=render_w, render_height=render_h, position=position, orientation=orientation, hfov_deg=hfov,
                     vfov_deg=vfov, focal_px=focal)


def rotation(q_xyzw):
    """The camera-to-world rotation matrix of an xyzw quaternion."""
    x, y, z, w = (float(v) for v in q_xyzw)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def sensor_config(cam):
    """The external sensor's entry: the render size, the aperture and the focal length it gives, the JSON's placement as it is.

    The placement is the JSON's own (``T.look_at`` would drop the roll). The focal length is the aperture over the horizontal field of
    view, so the sensor's fx is W_render / (2 tan(hfov/2)).
    """
    focal = APERTURE_MM / (2.0 * math.tan(math.radians(cam.hfov_deg) / 2.0))
    return {"sensor_type": "VisionSensor", "name": SENSOR_NAME, "modalities": ["rgb"],
            "sensor_kwargs": {"image_height": cam.render_height, "image_width": cam.render_width, "clipping_range": list(CLIPPING_RANGE),
                              "focal_length": focal, "horizontal_aperture": APERTURE_MM},
            "position": [float(v) for v in cam.position], "orientation": [float(v) for v in cam.orientation]}


def intrinsics(cam):
    """(fx, fy, cx, cy) in the render's pixels: the square pixels, the principal point at the centre."""
    s = cam.render_width / cam.width
    f = cam.focal_px * s
    return f, f, cam.render_width / 2.0, cam.render_height / 2.0


def json_to_render(cam, uv):
    """A pixel of the JSON's image in the render's pixels (the scale s about each image's centre)."""
    s = cam.render_width / cam.width
    u, v = float(uv[0]), float(uv[1])
    return np.array([(u - cam.width / 2.0) * s + cam.render_width / 2.0, (v - cam.height / 2.0) * s + cam.render_height / 2.0])


def project(cam, points):
    """The render pixels of world points (N, 3) under the sensor's model. A point behind the camera gives NaN."""
    X = np.atleast_2d(np.asarray(points, dtype=float))
    R = rotation(cam.orientation)
    p = (X - cam.position) @ R  # row form of R^T (X - C)
    z = p[:, 2]
    fx, fy, cx, cy = intrinsics(cam)
    with np.errstate(divide="ignore", invalid="ignore"):
        u = fx * p[:, 0] / (-z) + cx
        v = cy - fy * p[:, 1] / (-z)
    uv = np.stack([u, v], axis=1)
    uv[z >= 0] = np.nan
    return uv


def check_scene(cam, scene_json):
    """The file was fitted in this scene: the scene JSON's sha256 is the one the file names (source.scene_json_sha256).

    Returns the scene JSON's sha256. Raises TopCameraError when the file is missing or names another scene.
    """
    try:
        actual = hashlib.sha256(Path(scene_json).read_bytes()).hexdigest()
    except OSError as err:
        raise TopCameraError(f"the scene JSON {scene_json} cannot be read ({err})") from err
    named = cam.content["source"]["scene_json_sha256"].lower()
    if actual != named:
        raise TopCameraError(f"the scene {scene_json} has sha256 {actual}, but the camera file was fitted in the scene with {named}")
    return actual


def fit_points(cam):
    """The fit's points: each world point (``world_m``) with the model's uv (``uv_fit``), named by ``name`` for the report.

    The keys are research 3's. ``uv_photo`` (the photo's uv) is not read here: the scene's meshes are not the real table, so the photo's
    residuals are large by design (research 3 marks them 'check'). A point without world_m or uv_fit is refused.
    """
    fit = cam.content["fit"]
    if not isinstance(fit, dict) or not isinstance(fit.get("points"), list) or not fit["points"]:
        raise TopCameraError("fit.points: needs a non-empty list")
    out = []
    for i, p in enumerate(fit["points"]):
        if not isinstance(p, dict) or "world_m" not in p or "uv_fit" not in p:
            raise TopCameraError(f"fit.points[{i}] needs world_m and uv_fit")
        name = str(p.get("name", i))
        xyz = _finite_floats(p["world_m"], 3, f"fit.points[{i}].world_m")
        uv_fit = _finite_floats(p["uv_fit"], 2, f"fit.points[{i}].uv_fit")
        out.append((name, xyz, uv_fit))
    return out


def fit_check(cam, tol=PROJ_TOL_PX):
    """Each fit point through the sensor's model against its uv_fit (in the render's pixels); one row per point.

    A point more than ``tol`` off, or behind the camera, raises TopCameraError naming it.
    """
    rows = []
    for i, (name, xyz, uv_fit) in enumerate(fit_points(cam)):
        model = project(cam, xyz[None])[0]
        target = json_to_render(cam, uv_fit)
        rows.append({"index": i, "name": name, "xyz": xyz.tolist(), "model_px": model.tolist(), "target_px": target.tolist(),
                     "error_px": float(np.linalg.norm(model - target))})
    if any(not np.isfinite(r["error_px"]) for r in rows):
        raise TopCameraError("a fit point is behind the top camera in the sensor's model")
    bad = [r for r in rows if r["error_px"] > tol]
    if bad:
        raise TopCameraError(f"{len(bad)} fit point(s) are off the sensor's model by more than {tol} px: "
                             + ", ".join(f"{r['name']} {r['error_px']:.4f}" for r in bad))
    return rows


def readback(view, projection, resolution):
    """The sensor's pose and intrinsics as the simulator reports them: the view and projection of the camera's render product.

    The matrices are row-vector ones (world point x -> [x 1] V, then [.. 1] P), which is the convention the overview camera's
    record shows (the object tracker writes it the same way). The camera's position is the inverse of V's translation.

    Returns:
        (fx, fy, cx, cy, position, rotation): the render's pixels and metres; rotation is camera-to-world.
    """
    V = np.asarray(view, dtype=float).reshape(4, 4)
    P = np.asarray(projection, dtype=float).reshape(4, 4)
    W, H = float(resolution[0]), float(resolution[1])
    R_wc, t = V[:3, :3].T, V[3, :3]
    R_cw = R_wc.T
    position = -R_cw @ t
    fx = P[0, 0] * W / 2.0
    fy = P[1, 1] * H / 2.0
    cx = W / 2.0 * (1.0 - P[2, 0])
    cy = H / 2.0 * (1.0 + P[2, 1])
    return fx, fy, cx, cy, position, R_cw


def _angle_deg(A, B):
    D = A.T @ B
    sin_part = np.array([D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]]) / 2.0
    return math.degrees(math.atan2(float(np.linalg.norm(sin_part)), (float(np.trace(D)) - 1.0) / 2.0))


def readback_errors(cam, view, projection, resolution):
    """The differences between the simulator's camera and the JSON's, at the render's size."""
    if (int(resolution[0]), int(resolution[1])) != (cam.render_width, cam.render_height):
        raise TopCameraError(f"the render product is {resolution}, the camera was asked for {cam.render_width}x{cam.render_height}")
    # a NaN or inf read would give a NaN error, and a NaN passes any "> tolerance" test: refused here, before the comparison
    if not (np.all(np.isfinite(np.asarray(view, dtype=float))) and np.all(np.isfinite(np.asarray(projection, dtype=float)))):
        raise TopCameraError("the render product's view or projection is not finite: the simulator's camera cannot be read")
    fx, fy, cx, cy, C, R = readback(view, projection, resolution)
    efx, efy, ecx, ecy = intrinsics(cam)
    return {"fx": float(abs(fx - efx)), "fy": float(abs(fy - efy)), "cx": float(abs(cx - ecx)), "cy": float(abs(cy - ecy)),
            "position_mm": 1e3 * float(np.linalg.norm(C - cam.position)), "rotation_deg": float(_angle_deg(rotation(cam.orientation), R))}


def _readback_limit(key):
    """The tolerance of one read-back difference."""
    return READBACK_PX if key in ("fx", "fy", "cx", "cy") else (READBACK_MM if key == "position_mm" else READBACK_DEG)


def check_readback(cam, view, projection, resolution):
    """The gate after the environment is built: the simulator's camera must be the JSON's. Raises TopCameraError otherwise.

    A difference passes only when ``v <= limit``: written as ``v > limit`` a NaN would pass, since NaN compares false to everything.
    """
    err = readback_errors(cam, view, projection, resolution)
    bad = {k: v for k, v in err.items() if not (v <= _readback_limit(k))}
    if bad:
        raise TopCameraError(f"the top camera in the simulator is not the JSON's: {bad} (tolerances {READBACK_PX} px, "
                             f"{READBACK_MM} mm, {READBACK_DEG} deg)")
    return err


def _main(argv=None):
    ap = argparse.ArgumentParser(description="Projects a top camera file's fit points through the sensor's model (exit 1 on a failure).")
    ap.add_argument("camera", type=Path)
    ap.add_argument("--top-size", type=int, nargs=2, default=None, metavar=("W", "H"))
    args = ap.parse_args(argv)
    try:
        cam = load(args.camera, args.top_size)
        rows = fit_check(cam)
    except TopCameraError as err:
        print(f"FAILED: {err}")
        return 1
    print(f"sensor: {cam.render_width}x{cam.render_height}, fx = fy = {intrinsics(cam)[0]:.3f} px, cx = {intrinsics(cam)[2]:.1f}, "
          f"cy = {intrinsics(cam)[3]:.1f}")
    print(f"{'point':>5} {'name':>22} {'model u':>10} {'model v':>10} {'uv_fit u':>10} {'uv_fit v':>10} {'error px':>10}")
    for r in rows:
        print(f"{r['index']:>5} {r['name']:>22} {r['model_px'][0]:>10.3f} {r['model_px'][1]:>10.3f} {r['target_px'][0]:>10.3f} "
              f"{r['target_px'][1]:>10.3f} {r['error_px']:>10.4f}")
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
