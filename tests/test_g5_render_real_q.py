# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for scripts/cutting/tools/g5_render_real_q.py (no OmniGibson/Kit)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
TOOLS = REPO / "scripts" / "cutting" / "tools"
CUTTING = REPO / "scripts" / "cutting"
TWOARM = REPO / "scripts" / "elrobot" / "twoarm"
for _p in (TOOLS, CUTTING, TWOARM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import arm_ik  # noqa: E402
import elrobot_onearm as EO  # noqa: E402
import g5_render_real_q as G5  # noqa: E402
import tofu_policy_episodes as TPE  # noqa: E402
from simfoundry.cutting.real2sim import load_reconstruction  # noqa: E402


def _write_samples(tmp_path: Path, rows: list[dict]) -> Path:
    p = tmp_path / "samples.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return p


def test_load_samples_reads_requested_ids_in_order(tmp_path):
    rows = [
        {"i": 66, "t": 2.0, "q": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 1.35]},
        {"i": 1, "t": 1.0, "q": [-0.3, -0.1, -0.7, 0.2, 0.1, 1.7, 0.2, 1.30]},
        {"i": 99, "t": 3.0, "q": [0.0] * 8},
    ]
    p = _write_samples(tmp_path, rows)
    got = G5.load_samples(p, (1, 66))
    assert [r["i"] for r in got] == [1, 66]
    assert got[0]["q"][-1] == pytest.approx(1.30)
    assert got[1]["q"][-1] == pytest.approx(1.35)


def test_load_samples_rejects_missing_or_malformed_q(tmp_path):
    p = _write_samples(tmp_path, [{"i": 1, "q": [0.0] * 8}])
    with pytest.raises(ValueError, match="missing requested sample ids"):
        G5.load_samples(p, (1, 66))

    p_bad = _write_samples(tmp_path, [{"i": 1, "q": [0.0] * 7}])
    with pytest.raises(ValueError, match="8 finite q values"):
        G5.load_samples(p_bad, (1,))


def test_map_real_q_to_sim_matches_arm_ik_order_and_prismatic_jaws():
    q8 = [-0.387, -0.184, -0.746, 0.296, 0.098, 1.758, 0.241, 1.304]
    m = G5.map_real_q_to_sim(q8)

    expected_arm_dict = arm_ik._joints(q8[:7])
    assert m["joint_order9"] == [*EO.ARM, EO.JAW_1, EO.JAW_2]
    for name in EO.ARM:
        assert m["arm_joints_ordered"][name] == pytest.approx(expected_arm_dict[name])
    assert m["arm_ik_joints_dict"] == expected_arm_dict

    expected_j = EO.GEAR_M_PER_RAD * 1.304
    assert m["jaw_displacement_m"] == pytest.approx(expected_j)
    assert m["jaw_targets_m"] == {EO.JAW_1: pytest.approx(-expected_j), EO.JAW_2: pytest.approx(expected_j)}
    assert m["targets9"] == pytest.approx([*q8[:7], -expected_j, expected_j])


def test_map_real_q_to_sim_rejects_invalid_q():
    with pytest.raises(ValueError, match="8 finite numbers"):
        G5.map_real_q_to_sim([0.0] * 7)
    with pytest.raises(ValueError, match="8 finite numbers"):
        G5.map_real_q_to_sim([0.0] * 7 + [float("nan")])


def test_build_sensor_configs_16_9_resize_and_no_top(tmp_path):
    top_json = G5.DEFAULT_TOP_CAMERA_JSON
    if not top_json.is_file():
        pytest.skip(f"real top camera JSON not present: {top_json}")

    sensors_16_9, targets_16_9, topcam = G5.build_sensor_configs(
        render_16_9_resize=True,
        wrist_size=(224, 224),
        top_size=(304, 224),
        top_camera_json=top_json,
    )
    assert topcam is not None
    by_name = {s["name"]: s for s in sensors_16_9}
    assert set(by_name) == {"wrist", "top"}
    assert by_name["wrist"]["modalities"] == ["rgb"]
    assert by_name["top"]["modalities"] == ["rgb"]
    assert (by_name["wrist"]["sensor_kwargs"]["image_width"], by_name["wrist"]["sensor_kwargs"]["image_height"]) == TPE.REAL_ASPECT_RENDER_WH
    assert (by_name["top"]["sensor_kwargs"]["image_width"], by_name["top"]["sensor_kwargs"]["image_height"]) == TPE.REAL_ASPECT_RENDER_WH
    assert targets_16_9 == {"wrist": (224, 224), "top": (304, 224)}

    sensors_off, targets_off, topcam_off = G5.build_sensor_configs(
        render_16_9_resize=False,
        wrist_size=(224, 224),
        top_size=(304, 224),
        top_camera_json=None,
    )
    assert topcam_off is None
    assert [s["name"] for s in sensors_off] == ["wrist"]
    assert (sensors_off[0]["sensor_kwargs"]["image_width"], sensors_off[0]["sensor_kwargs"]["image_height"]) == (224, 224)
    assert targets_off == {}


def test_prepare_scene_dict_replaces_robot0_and_adds_knife_without_mutating_input():
    scene = {
        "objects_info": {"init_info": {"robot0": {"args": {}}, "iter_0": {"args": {}}}},
        "state": {"registry": {"object_registry": {"robot0": {}, "iter_0": {}}}},
    }
    out, rec = G5.prepare_scene_dict(scene, "/abs/knife_wrist_v6_real245.usda")
    assert "robot0" in scene["objects_info"]["init_info"]
    assert "robot0" not in out["objects_info"]["init_info"]
    assert "robot0" not in out["state"]["registry"]["object_registry"]
    assert out["objects_info"]["init_info"][EO.KNIFE_NAME]["args"]["usd_path"] == "/abs/knife_wrist_v6_real245.usda"
    assert EO.KNIFE_NAME in out["state"]["registry"]["object_registry"]
    assert rec["removed_robot"] == "robot0"
    assert rec["board_levelling"]["applied"] is False


def test_real_kitchen_scene_prep_matches_runner_removals_and_level_board():
    if not G5.DEFAULT_SCENE_JSON.is_file():
        pytest.skip(f"real kitchen scene JSON not present: {G5.DEFAULT_SCENE_JSON}")
    scene_dir = G5.DEFAULT_SCENE_JSON.resolve().parents[1]
    rec = load_reconstruction(scene_dir)
    expected_removed = [rec.find("tofu").name, rec.find("knife").name] + [
        o.name for o in rec.objects.values() if any(c in o.category for c in G5.DEFAULT_CLEAR_CATEGORIES)
    ]
    scene_raw = json.loads(G5.DEFAULT_SCENE_JSON.read_text(encoding="utf-8"))
    out, prep = G5.prepare_scene_dict(
        scene_raw,
        "/abs/knife_wrist_v6_real245.usda",
        rec=rec,
        clear=G5.DEFAULT_CLEAR_CATEGORIES,
        apply_level_board=True,
    )
    got_names = [item["name"] for item in prep["removed_objects"]]
    assert got_names == expected_removed
    for item in prep["removed_objects"]:
        assert item["name"] not in out["objects_info"]["init_info"]
        assert item["name"] not in out["state"]["registry"]["object_registry"]
        assert item["category"]
    assert "robot0" not in out["objects_info"]["init_info"]
    assert EO.KNIFE_NAME in out["objects_info"]["init_info"]
    assert prep["board_levelling"]["applied"] is True
    assert prep["board_levelling"]["method"] == "tofu_policy_episodes.level_board"
    assert abs(prep["board_levelling"]["after_bottom_z_m"]) < 1e-4


def test_load_robot_base_overrides_z(tmp_path):
    p = tmp_path / "base.json"
    p.write_text(json.dumps({"pos_m": [-0.36, -0.19, 0.15], "yaw_rad": -0.18}), encoding="utf-8")
    b0 = G5.load_robot_base(p, base_z_override=0.0)
    assert b0["pos_m"] == [-0.36, -0.19, 0.0]
    assert b0["yaw_rad"] == pytest.approx(-0.18)
    b_keep = G5.load_robot_base(p, base_z_override=None)
    assert b_keep["pos_m"] == [-0.36, -0.19, 0.15]


def test_arg_parser_defaults_and_flags():
    ap = G5.build_arg_parser()
    a0 = ap.parse_args([])
    assert a0.knife == "v7_realfit"
    assert a0.sample_ids == [1, 66]
    assert a0.base_z == 0.0
    assert a0.floor_plane_visible == 0
    assert a0.clear == ["paper_towel"]
    assert a0.render_16_9_resize is False
    assert a0.no_top_camera is False
    assert a0.skip_knife_render_sync is False

    a1 = ap.parse_args(["--render-16-9-resize", "--no-top-camera", "--skip-knife-render-sync", "--sample-ids", "1", "66"])
    assert a1.render_16_9_resize is True
    assert a1.no_top_camera is True
    assert a1.skip_knife_render_sync is True


def test_real_inputs_if_present():
    if not (G5.DEFAULT_SAMPLES_JSONL.is_file() and G5.DEFAULT_WRIST_MOUNT_JSON.is_file()):
        pytest.skip("real log inputs not present on this machine")
    rows = G5.load_samples(G5.DEFAULT_SAMPLES_JSONL, (1, 66))
    assert len(rows) == 2
    for row in rows:
        m = G5.map_real_q_to_sim(row["q"])
        assert np.all(np.isfinite(m["targets9"]))
        assert 0.0 < m["gripper_q_rad"] < EO.GEAR_CLOSED
    intr = G5.read_wrist_camera_intrinsics(G5.DEFAULT_WRIST_MOUNT_JSON)
    assert intr["focal_length_mm"] == pytest.approx(17.07221546875)
    assert intr["horizontal_aperture_mm"] == pytest.approx(20.995)

    args = G5.build_arg_parser().parse_args(["--render-16-9-resize"])
    inp = G5.validate_inputs(args, check_glu=False)
    assert inp["T_G_knife"].shape == (4, 4)
    assert np.all(np.isfinite(inp["T_G_knife"]))
    assert len(inp["mapped_samples"]) == 2
    assert inp["resize_targets"] == {"wrist": (224, 224), "top": (304, 224)}


def test_validate_inputs_libglu_fails_without_ld_library_path():
    if not Path(G5.COMPAT_LIB_DIR, "libGLU.so.1").is_file():
        pytest.skip(f"compat libGLU.so.1 not present at {G5.COMPAT_LIB_DIR}")
    env = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
    env["PYTHONPATH"] = str(REPO)
    env["CUDA_VISIBLE_DEVICES"] = ""
    code = (
        "import sys; sys.path.insert(0, 'scripts/cutting/tools'); "
        "import g5_render_real_q as G5; "
        "G5.validate_inputs(G5.build_arg_parser().parse_args(['--render-16-9-resize']))"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=str(REPO), timeout=60)
    assert proc.returncode != 0
    assert "libGLU.so.1" in proc.stderr
    assert G5.COMPAT_LIB_DIR in proc.stderr


def test_validate_inputs_libglu_passes_with_compat_ld_library_path():
    if not (Path(G5.COMPAT_LIB_DIR, "libGLU.so.1").is_file() and G5.DEFAULT_SAMPLES_JSONL.is_file()):
        pytest.skip("compat libGLU.so.1 or real inputs not present")
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = G5.COMPAT_LIB_DIR
    env["PYTHONPATH"] = str(REPO)
    env["CUDA_VISIBLE_DEVICES"] = ""
    code = (
        "import sys; sys.path.insert(0, 'scripts/cutting/tools'); "
        "import g5_render_real_q as G5; "
        "inp = G5.validate_inputs(G5.build_arg_parser().parse_args(['--render-16-9-resize'])); "
        "assert inp['T_G_knife'].shape == (4, 4); print('OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=str(REPO), timeout=60)
    assert proc.returncode == 0, proc.stderr[-1000:]
    assert proc.stdout.strip().endswith("OK")


def test_import_does_not_preload_warp_without_ld_library_path():
    env = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
    env["PYTHONPATH"] = str(REPO)
    env["CUDA_VISIBLE_DEVICES"] = ""
    code = (
        "import sys; sys.path.insert(0, 'scripts/cutting/tools'); "
        "import g5_render_real_q as G5; "
        "assert 'warp' not in sys.modules, f'warp preloaded: {getattr(sys.modules[\"warp\"], \"__file__\", None)}'; "
        "G5.check_no_preloaded_warp(); "
        "print('NO_WARP_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=str(REPO), timeout=60)
    assert proc.returncode == 0, proc.stderr[-1000:]
    assert proc.stdout.strip().endswith("NO_WARP_OK")


def test_check_no_preloaded_warp_raises_with_file(monkeypatch):
    fake_warp = type("FakeWarp", (), {"__file__": "/fake/pip/warp/__init__.py"})()
    monkeypatch.setitem(sys.modules, "warp", fake_warp)
    with pytest.raises(RuntimeError, match="/fake/pip/warp/__init__.py"):
        G5.check_no_preloaded_warp()


def test_verify_outputs_detects_missing_and_accepts_complete(tmp_path):
    with pytest.raises(RuntimeError, match="missing or empty expected outputs"):
        G5.verify_outputs(tmp_path, (1, 66), include_top=True)

    names = [
        G5.DEFAULT_META_FILENAME,
        "001_wrist_224x224.png",
        "001_wrist_knife_mask_224x224.png",
        "001_top_304x224.png",
        "001_top_knife_mask_304x224.png",
        "066_wrist_224x224.png",
        "066_wrist_knife_mask_224x224.png",
        "066_top_304x224.png",
        "066_top_knife_mask_304x224.png",
        "001b_wrist_224x224.png",
        "001b_wrist_knife_mask_224x224.png",
        "001b_top_304x224.png",
        "001b_top_knife_mask_304x224.png",
    ]
    for name in names:
        (tmp_path / name).write_bytes(b"ok")
    got = G5.verify_outputs(tmp_path, (1, 66), include_top=True)
    assert len(got) == 13

    # Removing any single mask or repeat frame must fail verify_outputs.
    (tmp_path / "001b_top_knife_mask_304x224.png").unlink()
    with pytest.raises(RuntimeError, match="001b_top_knife_mask_304x224.png"):
        G5.verify_outputs(tmp_path, (1, 66), include_top=True)


def test_build_render_sequence_repeats_first_with_b_suffix():
    rows = [{"i": 1, "q": [0.0] * 8}, {"i": 66, "q": [1.0] * 8}]
    seq = G5.build_render_sequence(rows, repeat_first=True)
    assert [tag for tag, _ in seq] == ["001", "066", "001b"]
    assert seq[0][1] is seq[2][1]


def test_extract_knife_mask_selects_knife_only():
    seg = np.array([[0, 2, 3], [4, 2, 1]], dtype=np.int64)
    info = {0: "background", 1: "unlabelled", 2: EO.KNIFE_NAME, 3: "robot0", 4: "iter_1"}
    mask = G5.extract_knife_mask(seg, info)
    assert mask.dtype == np.uint8
    assert set(np.unique(mask).tolist()) <= {0, 255}
    expected = np.array([[0, 255, 0], [0, 255, 0]], dtype=np.uint8)
    assert np.array_equal(mask, expected)


@pytest.mark.parametrize("target_wh", [(224, 224), (304, 224)])
def test_resize_mask_nearest_matches_resize_rgb_bilinear_geometry(target_wh):
    h, w = TPE.REAL_ASPECT_RENDER_WH[1], TPE.REAL_ASPECT_RENDER_WH[0]  # 252, 448
    mask_src = np.zeros((h, w), dtype=np.uint8)
    mask_src[40:180, 100:340] = 255
    rgb_src = np.zeros((h, w, 3), dtype=np.uint8)
    rgb_src[40:180, 100:340, :] = 255

    mask_dst = G5.resize_mask_nearest(mask_src, target_wh)
    rgb_dst = TPE.resize_rgb_bilinear(rgb_src, target_wh)
    assert mask_dst.shape == (target_wh[1], target_wh[0])
    assert rgb_dst.shape == (target_wh[1], target_wh[0], 3)
    assert set(np.unique(mask_dst).tolist()) == {0, 255}

    rgb_bin = (rgb_dst[:, :, 0] >= 128)
    mask_bin = (mask_dst == 255)
    iou = G5.compute_mask_iou(mask_bin, rgb_bin)["iou"]
    assert iou >= 0.99
    my, mx = np.where(mask_bin)
    ry, rx = np.where(rgb_bin)
    assert abs(float(my.mean()) - float(ry.mean())) < 0.5
    assert abs(float(mx.mean()) - float(rx.mean())) < 0.5


def test_compute_mask_iou_and_gate_a():
    a = np.zeros((10, 10), dtype=np.uint8)
    b = np.zeros((10, 10), dtype=np.uint8)
    assert G5.compute_mask_iou(a, b)["iou"] == 0.0

    a[2:6, 2:6] = 255
    b[2:6, 2:6] = 255
    assert G5.compute_mask_iou(a, b)["iou"] == pytest.approx(1.0)

    c = np.zeros((10, 10), dtype=np.uint8)
    c[2:6, 4:8] = 255  # intersection 8, union 24 -> 1/3
    assert G5.compute_mask_iou(a, c)["iou"] == pytest.approx(8.0 / 24.0)

    rgb1 = np.full((10, 10, 3), 100, dtype=np.uint8)
    rgb2 = rgb1.copy()
    rgb2[0, 0, 0] = 120  # diff 20 > 10 on 1/100 pixels
    first = {"wrist": {"rgb": rgb1, "mask": a}, "top": {"rgb": rgb1, "mask": a}}
    rep_ok = {"wrist": {"rgb": rgb2, "mask": b}, "top": {"rgb": rgb1, "mask": b}}
    ga_ok = G5.compute_gate_a("001", "001b", first, rep_ok)
    assert ga_ok["pass"] is True
    assert ga_ok["cameras"]["wrist"]["mask_iou"] == 1.0
    assert ga_ok["cameras"]["wrist"]["rgb_max_ch_diff_gt10_frac"] == pytest.approx(0.01)

    rep_fail = {"wrist": {"rgb": rgb1, "mask": c}, "top": {"rgb": rgb1, "mask": b}}
    ga_fail = G5.compute_gate_a("001", "001b", first, rep_fail)
    assert ga_fail["pass"] is False
    assert ga_fail["cameras"]["wrist"]["pass"] is False
    assert ga_fail["cameras"]["top"]["pass"] is True


def test_read_camera_rgb_and_seg_instance_annotator_backend():
    class _FakeAnnotator:
        def __init__(self, payload):
            self._payload = payload

        def get_data(self, device="cpu"):
            assert device == "cpu"
            return self._payload

    class _FakeCam:
        def __init__(self):
            self._rgba = np.full((4, 6, 4), 77, dtype=np.uint8)
            seg = np.array([[0, 5, 5, 0, 2, 0]] * 4, dtype=np.uint32)
            self._annotators = {
                "seg_instance": _FakeAnnotator({
                    "data": seg,
                    "info": {"idToLabels": {"0": "BACKGROUND", "2": "/World/scene_0/robot0", "5": "/World/scene_0/knife/knife_wrist_link"}},
                }),
            }

        def get_obs(self):
            return {"rgb": self._rgba}, {}

    rgb, seg, info, mode = G5.read_camera_rgb_and_seg_instance(_FakeCam())
    assert mode == "replicator_seg_instance_annotator"
    assert rgb.shape == (4, 6, 3) and rgb.dtype == np.uint8
    mask = G5.extract_knife_mask(seg, info, knife_name="knife", knife_prim_path="/World/scene_0/knife")
    assert int((mask == 255).sum()) == 8
    assert int((mask == 0).sum()) == 16


def test_script_answers_help_without_kit():
    env = dict(os.environ, PYTHONPATH=str(REPO), CUDA_VISIBLE_DEVICES="")
    proc = subprocess.run(
        [sys.executable, str(TOOLS / "g5_render_real_q.py"), "--help"],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(REPO),
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr[-1000:]
    assert "--render-16-9-resize" in proc.stdout
    assert "--knife" in proc.stdout
