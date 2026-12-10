# SPDX-License-Identifier: Apache-2.0
"""The top camera's pure checks (scripts/cutting/top_camera.py): the lens round trip, the projection, the file's refusals, the read-back
gate and the fit's check. No simulator: the numbers are worked by hand (the formulas written out in the tests), and the GPU record of the
overview camera is the one real simulator value. Mutants of the module's own lines must fail these tests (the ``mutant`` tests).
"""

import json, os
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts" / "cutting"), str(ROOT / "tests")]

import top_camera as TC  # noqa: E402
from top_camera_fixture import HFOV_DEG, POSITION, W, H, camera_json, fit_points, orientation_xyzw, plain_project, write  # noqa: E402

RECORD = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/research3_tofu_policy/dice/m_4x4_dx3/objects.json'))


def _load(tmp_path, doc, render_size=None):
    return TC.load(write(tmp_path / "top.json", doc), render_size)


# ---- the lens: hand numbers for 304 x 224 at a 60 deg horizontal field ----

def test_the_focal_length_and_vertical_field_of_a_non_square_image_are_the_hand_values():
    assert TC.focal_px_for(60.0, 304) == pytest.approx(304 / (2 * math.tan(math.radians(30))), rel=1e-12)
    assert TC.focal_px_for(60.0, 304) == pytest.approx(263.27172275046934, abs=1e-9)
    assert TC.view_angle_deg(60.0, 304, 224) == pytest.approx(46.09135378234389, abs=1e-9)


def test_a_non_square_file_loads_and_its_sensor_is_the_files_own_placement_with_the_roll(tmp_path):
    cam = _load(tmp_path, camera_json())
    cfg = TC.sensor_config(cam)
    assert cfg["name"] == "top" and cfg["modalities"] == ["rgb"]
    assert cfg["position"] == POSITION and cfg["orientation"] == [float(v) for v in orientation_xyzw()]
    kw = cfg["sensor_kwargs"]
    assert (kw["image_width"], kw["image_height"]) == (304, 224)
    assert kw["horizontal_aperture"] == TC.APERTURE_MM
    assert kw["focal_length"] == pytest.approx(TC.APERTURE_MM / (2 * math.tan(math.radians(HFOV_DEG / 2))), rel=1e-12)
    assert kw["clipping_range"] == [0.01, 20.0]


def test_the_sensors_fx_is_the_render_width_over_two_tan_half_the_field(tmp_path):
    """A 1216 x 896 render (the same 304:224 screen) of the same lens: the focal scales with the width, the field stays."""
    cam = _load(tmp_path, camera_json(), render_size=(1216, 896))
    fx, fy, cx, cy = TC.intrinsics(cam)
    assert fx == pytest.approx(1216 / (2 * math.tan(math.radians(HFOV_DEG / 2))), abs=1e-6)
    assert fy == pytest.approx(fx) and cx == 608 and cy == 448


def test_a_json_pixel_maps_to_the_render_pixel_about_each_image_centre(tmp_path):
    cam = _load(tmp_path, camera_json(), render_size=(608, 448))
    assert TC.json_to_render(cam, (152.0, 112.0)) == pytest.approx([304.0, 224.0])  # the centre to the centre
    assert TC.json_to_render(cam, (0.0, 0.0)) == pytest.approx([0.0, 0.0])


# ---- the projection: hand values, and the roll ----

def _plain_cam(tmp_path, position, orientation, hfov=60.0):
    doc = camera_json(position=list(position), orientation=list(orientation), hfov_deg=hfov, vfov_deg=TC.view_angle_deg(hfov, 304, 224),
                      focal_length_px=TC.focal_px_for(hfov, 304))
    return _load(tmp_path, doc)


def test_a_point_one_decimetre_off_the_axis_at_one_metre_projects_to_the_hand_pixel(tmp_path):
    """Camera at (0, 0, 1) looking down (identity): the point (0.1, 0, 0) is 0.1 right and 1 m below, so u = cx + 0.1 f, v = cy."""
    cam = _plain_cam(tmp_path, (0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0))
    f = 263.27172275046934
    uv = TC.project(cam, [[0.1, 0.0, 0.0], [0.0, 0.1, 0.0]])
    assert uv[0] == pytest.approx([152.0 + 0.1 * f, 112.0], abs=1e-9)
    assert uv[1] == pytest.approx([152.0, 112.0 - 0.1 * f], abs=1e-9)  # +y is up in the image: v shrinks


def test_the_roll_turns_the_image_and_a_look_at_without_it_would_not(tmp_path):
    """A 90 deg roll about the camera's axis moves a point that was to the right of the axis downwards: v grows, u does not."""
    th = math.radians(90.0)
    roll = [0.0, 0.0, math.sin(th / 2), math.cos(th / 2)]  # about the camera's z, the optical axis
    cam = _plain_cam(tmp_path, (0.0, 0.0, 1.0), roll)
    f = 263.27172275046934
    u, v = TC.project(cam, [[0.1, 0.0, 0.0]])[0]
    assert u == pytest.approx(152.0, abs=1e-9)
    assert v == pytest.approx(112.0 + 0.1 * f, abs=1e-9)
    assert TC.project(_plain_cam(tmp_path, (0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0)), [[0.1, 0.0, 0.0]])[0][0] != pytest.approx(152.0)


def test_the_projection_agrees_with_an_independent_loop_for_the_fixture_camera(tmp_path):
    cam = _load(tmp_path, camera_json())
    pts = np.asarray(fit_points())
    assert np.allclose(TC.project(cam, pts), np.asarray(plain_project(POSITION, orientation_xyzw(), pts)), atol=1e-9)


def test_a_point_behind_the_camera_projects_to_nan(tmp_path):
    cam = _plain_cam(tmp_path, (0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0))
    assert np.isnan(TC.project(cam, [[0.0, 0.0, 2.0]])[0]).all()


# ---- the file's refusals: each one, and the tolerances that let a good file through ----

def _mutate(doc, **changes):
    out = dict(doc)
    out.update(changes)
    return out


@pytest.mark.parametrize("doc, message", [
    (_mutate(camera_json(), orientation=[0.0, 0.0, 0.0, 1.0000021]), "unit quaternion"),
    (_mutate(camera_json(), orientation=[0.0, 0.0, 0.0, 1.0001]), "unit quaternion"),
    (_mutate(camera_json(), hfov_deg=0.0), "hfov_deg must be in"),
    (_mutate(camera_json(), hfov_deg=180.0), "hfov_deg must be in"),
    (_mutate(camera_json(), vfov_deg=TC.view_angle_deg(58.0, 304, 224) + 0.06), "vfov_deg"),
    (_mutate(camera_json(), focal_length_px=TC.focal_px_for(58.0, 304) + 0.6), "focal_length_px"),
    (_mutate(camera_json(), position=[0.1, float("nan"), 1.0]), "position"),
    (_mutate(camera_json(), source={"photo_md5": "0" * 32}), "scene_json_sha256"),
    (_mutate(camera_json(), source={"scene_json_sha256": "abc"}), "scene_json_sha256"),
    (_mutate(camera_json(), principal_point_px=[W / 2.0 + 0.5, H / 2.0]), "principal_point_px"),
    (_mutate(camera_json(), image_width=304.5), "image_width"),
])
def test_a_file_the_checks_refuse_stops_before_the_simulator(tmp_path, doc, message):
    with pytest.raises(TC.TopCameraError, match=message):
        _load(tmp_path, doc)


def test_a_missing_key_is_refused_and_named(tmp_path):
    doc = camera_json()
    del doc["focal_length_px"]
    with pytest.raises(TC.TopCameraError, match="missing keys.*focal_length_px"):
        _load(tmp_path, doc)


def test_a_file_that_is_not_json_or_not_an_object_is_refused(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(TC.TopCameraError, match="not JSON"):
        TC.load(bad)
    listy = tmp_path / "list.json"
    listy.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(TC.TopCameraError, match="JSON object"):
        TC.load(listy)


def test_the_tolerances_let_a_file_just_inside_them_through(tmp_path):
    _load(tmp_path, camera_json(vfov_deg=TC.view_angle_deg(58.0, 304, 224) + 0.04))
    _load(tmp_path, camera_json(focal_length_px=TC.focal_px_for(58.0, 304) + 0.4))
    _load(tmp_path, camera_json(orientation=[float(v) for v in np.asarray(orientation_xyzw()) * (1 + 0.5e-6)]))


def test_the_render_size_may_differ_by_under_half_a_percent_of_the_screen_ratio(tmp_path):
    doc = camera_json()
    _load(tmp_path, doc, render_size=(305, 224))  # 0.33 % in the ratio: through
    with pytest.raises(TC.TopCameraError, match="ratio"):
        _load(tmp_path, doc, render_size=(306, 224))  # 0.66 %: refused


# ---- mutants of the module's own lines: each one must change what the tests above see ----

def _mutant_module(tmp_path, old, new):
    src = (ROOT / "scripts" / "cutting" / "top_camera.py").read_text(encoding="utf-8")
    assert src.count(old) == 1, f"the mutant's anchor is not unique: {old!r}"
    path = tmp_path / "top_camera_mutant.py"
    path.write_text(src.replace(old, new), encoding="utf-8")
    import importlib.util

    spec = importlib.util.spec_from_file_location("top_camera_mutant", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_mutant_width_and_height_swapped_in_the_vertical_field_is_caught(tmp_path):
    good = TC.view_angle_deg(60.0, 304, 224)
    mut = _mutant_module(tmp_path, "math.tan(math.radians(hfov_deg) / 2.0) * height / width", "math.tan(math.radians(hfov_deg) / 2.0) * width / height")
    assert mut.view_angle_deg(60.0, 304, 224) != pytest.approx(good, abs=1e-6)
    with pytest.raises(mut.TopCameraError):  # a valid non-square camera: the mutant refuses it, which the load tests above would catch
        mut.load(write(tmp_path / "t.json", camera_json()))


def test_mutant_horizontal_and_vertical_fields_swapped_in_the_sensor_is_caught(tmp_path):
    mut = _mutant_module(tmp_path, "focal = APERTURE_MM / (2.0 * math.tan(math.radians(cam.hfov_deg) / 2.0))",
                         "focal = APERTURE_MM / (2.0 * math.tan(math.radians(cam.vfov_deg) / 2.0))")
    cam = _load(tmp_path, camera_json())
    assert mut.sensor_config(cam)["sensor_kwargs"]["focal_length"] != pytest.approx(TC.sensor_config(cam)["sensor_kwargs"]["focal_length"])


def test_mutant_no_aperture_in_the_sensor_is_caught(tmp_path):
    mut = _mutant_module(tmp_path, '"focal_length": focal, "horizontal_aperture": APERTURE_MM}', '"focal_length": focal}')
    cam = _load(tmp_path, camera_json())
    assert "horizontal_aperture" not in mut.sensor_config(cam)["sensor_kwargs"]  # the good module keeps it (the sensor test above checks it)
    assert TC.sensor_config(cam)["sensor_kwargs"]["horizontal_aperture"] == TC.APERTURE_MM


def test_mutant_no_screen_ratio_check_is_caught(tmp_path):
    mut = _mutant_module(tmp_path, "if abs(ratio_json / ratio_render - 1.0) > SCREEN_RATIO_REL:", "if False:")
    with pytest.raises(TC.TopCameraError, match="ratio"):
        TC.load(write(tmp_path / "t.json", camera_json()), (306, 224))
    mut.load(write(tmp_path / "t2.json", camera_json()), (306, 224))  # the mutant lets it through


def test_mutant_orientation_without_the_roll_is_caught(tmp_path):
    """A look-at-style placement drops the roll: the sensor's orientation must keep the file's quaternion exactly."""
    mut = _mutant_module(tmp_path, '"orientation": [float(v) for v in cam.orientation]}', '"orientation": [0.0, 0.0, 0.0, 1.0]}')
    cam = _load(tmp_path, camera_json())
    assert mut.sensor_config(cam)["orientation"] != TC.sensor_config(cam)["orientation"]
    assert TC.sensor_config(cam)["orientation"] == [float(v) for v in orientation_xyzw()]


# ---- the read-back gate: the simulator's camera against the file ----

def _cam_from_view(view, projection, resolution, hfov_deg, tmp_path):
    """A camera file whose placement is the simulator's, with the given horizontal field (its focal consistent with it)."""
    fx, fy, cx, cy, C, R = TC.readback(view, projection, resolution)
    quat = Rotation.from_matrix(R).as_quat()
    doc = camera_json(position=[float(v) for v in C], orientation=[float(v) for v in quat],
                      hfov_deg=hfov_deg, vfov_deg=TC.view_angle_deg(hfov_deg, resolution[0], resolution[1]),
                      focal_length_px=TC.focal_px_for(hfov_deg, resolution[0]), image_width=int(resolution[0]),
                      image_height=int(resolution[1]), principal_point_px=[resolution[0] / 2.0, resolution[1] / 2.0])
    return _load(tmp_path, doc)


@pytest.mark.skipif(not RECORD.is_file(), reason="the GPU record of the overview camera is not on this machine")
def test_the_gpu_overview_record_reads_back_as_the_17_mm_lens_and_its_recipe_eye_height():
    oc = json.loads(RECORD.read_text(encoding="utf-8"))["overview_camera"]
    fx, fy, cx, cy, C, R = TC.readback(oc["view"], oc["projection"], oc["resolution"])
    expected = 17 * 1280 / 20.995  # the record's own lens: focal 17 mm, horizontal aperture 20.995 mm, 1280 px wide
    assert fx == pytest.approx(expected, abs=0.01) and fy == pytest.approx(expected, abs=0.01)
    assert (cx, cy) == pytest.approx((640.0, 360.0), abs=1e-6)
    assert C[2] == pytest.approx(1.0, abs=1e-4)  # the overview recipe's eye: target z 0.25 + 0.75


@pytest.mark.skipif(not RECORD.is_file(), reason="the GPU record of the overview camera is not on this machine")
def test_the_read_back_gate_passes_the_real_record_and_refuses_a_changed_value(tmp_path):
    oc = json.loads(RECORD.read_text(encoding="utf-8"))["overview_camera"]
    res = oc["resolution"]
    fx = 17 * 1280 / 20.995
    hfov = math.degrees(2 * math.atan(1280 / (2 * fx)))
    cam = _cam_from_view(oc["view"], oc["projection"], res, hfov, tmp_path)
    err = TC.check_readback(cam, oc["view"], oc["projection"], res)
    assert max(err["fx"], err["fy"], err["cx"], err["cy"]) < 0.5
    cam_wrong = _cam_from_view(oc["view"], oc["projection"], res, math.degrees(2 * math.atan(1280 / (2 * (fx + 2.0)))), tmp_path)
    with pytest.raises(TC.TopCameraError, match="fx"):
        TC.check_readback(cam_wrong, oc["view"], oc["projection"], res)


def test_the_read_back_gate_refuses_a_position_or_a_rotation_off_by_its_tolerance(tmp_path):
    cam = _load(tmp_path, camera_json())
    fx, fy, cx, cy = TC.intrinsics(cam)
    P = np.zeros((4, 4))
    P[0, 0], P[1, 1] = 2 * fx / W, 2 * fy / H
    P[2, 3], P[3, 2] = -1.0, 1e-2
    R = Rotation.from_quat(cam.orientation).as_matrix()
    V = np.eye(4)
    V[:3, :3] = R
    V[3, :3] = -np.asarray(cam.position) @ R
    res = [W, H]
    assert TC.check_readback(cam, V.reshape(-1), P.reshape(-1), res)["position_mm"] < 1e-6
    shifted = V.copy()
    shifted[3, :3] = V[3, :3] - np.array([2e-4, 0.0, 0.0])  # the translation of 0.2 mm along the camera's x: the centre moves 0.2 mm
    with pytest.raises(TC.TopCameraError, match="position_mm"):
        TC.check_readback(cam, shifted.reshape(-1), P.reshape(-1), res)
    turned = np.eye(4)
    turned[:3, :3] = Rotation.from_euler("z", 0.02, degrees=True).as_matrix() @ V[:3, :3]
    turned[3, :3] = V[3, :3]
    with pytest.raises(TC.TopCameraError, match="rotation_deg"):
        TC.check_readback(cam, turned.reshape(-1), P.reshape(-1), res)


def test_the_read_back_gate_refuses_a_render_product_of_another_size(tmp_path):
    cam = _load(tmp_path, camera_json())
    with pytest.raises(TC.TopCameraError, match="render product"):
        TC.readback_errors(cam, np.eye(4).reshape(-1), np.eye(4).reshape(-1), (608, 448))


# ---- the fit's check: the points through the sensor's model ----

def test_the_fit_check_passes_a_fit_that_the_model_reproduces_and_fails_a_point_one_pixel_off(tmp_path):
    rows = TC.fit_check(_load(tmp_path, camera_json()))
    assert len(rows) == len(fit_points()) and max(r["error_px"] for r in rows) < 1e-9
    with pytest.raises(TC.TopCameraError, match="off the sensor's model"):
        TC.fit_check(_load(tmp_path, camera_json(uv_fit_offset=(1.0, 0.0))))


def test_the_fit_check_command_exits_zero_on_a_good_file_and_one_on_a_bad_one(tmp_path):
    import subprocess

    good = write(tmp_path / "good.json", camera_json())
    bad = write(tmp_path / "bad.json", camera_json(uv_fit_offset=(0.0, 1.0)))
    script = str(ROOT / "scripts" / "cutting" / "top_camera.py")
    ok = subprocess.run([sys.executable, script, str(good)], capture_output=True, text=True)
    assert ok.returncode == 0 and "OK" in ok.stdout, ok.stdout + ok.stderr
    fail = subprocess.run([sys.executable, script, str(bad)], capture_output=True, text=True)
    assert fail.returncode != 0 and "FAILED" in fail.stdout, fail.stdout + fail.stderr


def test_the_fit_check_refuses_a_point_without_its_world_point_or_uv_fit(tmp_path):
    doc = camera_json()
    del doc["fit"]["points"][0]["uv_fit"]
    with pytest.raises(TC.TopCameraError, match="needs world_m and uv_fit"):
        TC.fit_check(_load(tmp_path, doc))


def test_the_photo_residuals_are_not_checked_only_the_uv_fit_is(tmp_path):
    """A photo point far off (the mesh is not the real table) passes while its uv_fit is the model's."""
    doc = camera_json()
    doc["fit"]["points"][0]["uv_photo"] = [doc["fit"]["points"][0]["uv_photo"][0] + 50.0, 10.0]
    TC.fit_check(_load(tmp_path, doc))


# ---- research 3's real camera file (20261128 204306) and the scene it was fitted in: skipped where they are not on this machine ----

REAL_CAMERA = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/one_arm_elrobot/placement/topdown_camera_20261128_204306.json'))
REAL_SCENE = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/research3_tofu_policy/scenes/lidar_kitchen_full_lidar/s14_og/reconstructed_og_scene.json'))
needs_real = pytest.mark.skipif(not (REAL_CAMERA.is_file() and REAL_SCENE.is_file()), reason="research 3's camera file or scene is not here")


@needs_real
def test_the_real_camera_file_loads_with_its_md5_and_its_scene_hash_matches_the_scene_it_names():
    cam = TC.load(REAL_CAMERA)
    assert cam.md5 == "a17778031108fa346aef24b0ff2ccbd6"
    assert (cam.render_width, cam.render_height) == (1179, 867)
    assert TC.check_scene(cam, REAL_SCENE) == cam.content["source"]["scene_json_sha256"]


@needs_real
def test_the_real_file_reproduces_its_own_uv_fit_at_the_image_size_and_at_304_224():
    """research 3's numbers: the sensor's model and its uv_fit agree to a float's error at both sizes (the record's convention)."""
    for size in (None, (304, 224)):
        rows = TC.fit_check(TC.load(REAL_CAMERA, size))
        assert len(rows) == 14 and max(r["error_px"] for r in rows) < 1e-9


@needs_real
def test_a_scene_other_than_the_one_the_file_names_is_refused(tmp_path):
    cam = TC.load(REAL_CAMERA)
    other = tmp_path / "other_scene.json"
    other.write_text(REAL_SCENE.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(TC.TopCameraError, match="has sha256"):
        TC.check_scene(cam, other)


def test_a_scene_that_cannot_be_read_is_refused_not_passed(tmp_path):
    cam = _load(tmp_path, camera_json())
    with pytest.raises(TC.TopCameraError, match="cannot be read"):
        TC.check_scene(cam, tmp_path / "missing.json")


# ---- the read-back gate with a non-finite read: refused, not passed as a NaN difference ----

def _good_read(tmp_path):
    """The fixture camera's own view and projection, as the simulator reports them (the gate passes these)."""
    cam = _load(tmp_path, camera_json())
    fx, fy, cx, cy = TC.intrinsics(cam)
    P = np.zeros((4, 4))
    P[0, 0], P[1, 1] = 2 * fx / W, 2 * fy / H
    P[2, 3], P[3, 2] = -1.0, 1e-2
    R = Rotation.from_quat(cam.orientation).as_matrix()
    V = np.eye(4)
    V[:3, :3] = R
    V[3, :3] = -np.asarray(cam.position) @ R
    return cam, V.reshape(-1), P.reshape(-1), [W, H]


@pytest.mark.parametrize("which, value", [("view", np.nan), ("projection", np.nan), ("projection", np.inf)])
def test_the_read_back_gate_refuses_a_view_or_projection_that_is_not_finite(tmp_path, which, value):
    cam, V, P, res = _good_read(tmp_path)
    assert max(TC.check_readback(cam, V, P, res).values()) < 1e-6  # the good read passes
    if which == "view":
        V = np.full(16, value)
    else:
        P = np.full(16, value)
    with pytest.raises(TC.TopCameraError, match="not finite"):
        TC.check_readback(cam, V, P, res)


def _mutant_module_pairs(tmp_path, pairs):
    src = (ROOT / "scripts" / "cutting" / "top_camera.py").read_text(encoding="utf-8")
    for old, new in pairs:
        assert src.count(old) == 1, f"the mutant's anchor is not unique: {old!r}"
        src = src.replace(old, new)
    path = tmp_path / "top_camera_mutant_pairs.py"
    path.write_text(src, encoding="utf-8")
    import importlib.util

    spec = importlib.util.spec_from_file_location("top_camera_mutant_pairs", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


FINITE_CHECK = "    if not (np.all(np.isfinite(np.asarray(view, dtype=float))) and np.all(np.isfinite(np.asarray(projection, dtype=float)))):"
COMPARISON = "    bad = {k: v for k, v in err.items() if not (v <= _readback_limit(k))}"


def test_mutant_gate_without_the_input_check_still_refuses_a_nan_by_its_comparison(tmp_path):
    """Control: with the input check removed, the comparison ``not (v <= limit)`` alone refuses a NaN (the message is not the input's)."""
    cam_path = write(tmp_path / "top.json", camera_json())
    _cam, V, P, res = _good_read(tmp_path)
    mut = _mutant_module_pairs(tmp_path, [(FINITE_CHECK, "    if False:")])
    with pytest.raises(mut.TopCameraError) as info:
        mut.check_readback(mut.load(cam_path), np.full(16, np.nan), P, res)
    assert "not finite" not in str(info.value) and "not the JSON's" in str(info.value)


def test_mutant_gate_with_neither_check_lets_a_nan_read_pass_and_the_test_above_fails(tmp_path):
    """Control: with the input check and the ``not (v <= limit)`` comparison both gone (``v > limit``), a NaN read passes: the
    refusal test above (match 'not finite') then fails on this mutant, which is what makes it a test of the fix."""
    cam_path = write(tmp_path / "top.json", camera_json())
    _cam, V, P, res = _good_read(tmp_path)
    mut = _mutant_module_pairs(tmp_path, [(FINITE_CHECK, "    if False:"),
                                          (COMPARISON, "    bad = {k: v for k, v in err.items() if v > _readback_limit(k)}")])
    returned = mut.check_readback(mut.load(cam_path), np.full(16, np.nan), P, res)  # no exception: the NaN passed the gate
    assert any(not np.isfinite(v) for v in returned.values()), returned  # the good gate refuses this read (test above)
