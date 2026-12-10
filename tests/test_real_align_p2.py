# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU regression tests for P2 real-alignment options (G4 sawing, G6 default-off identity, G9 wrist _hw)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for _p in (str(REPO), str(REPO / "scripts" / "cutting")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from simfoundry.cutting.knife import KnifeGeometry, KnifeTrajectory  # noqa: E402
import elrobot_onearm as EO  # noqa: E402
import elrobot_self_eye as SE  # noqa: E402
import elrobot_strokes as ES  # noqa: E402
import tofu_policy_episodes as TPE  # noqa: E402


def test_saw_stroke_satisfies_g4_and_no_rearm():
    """Verify KnifeTrajectory.saw_stroke satisfies G4 (entry pitch 2-8 deg, leg median in [2.72, 5.05] cm,
    push-pull-push, horizontal bottom wipe, heel-first lift, and z <= top_z throughout sawing -> 0 rearm)."""
    top_z, board_z = 0.0455, 0.0105  # 3.5 cm tofu on 1.05 cm board
    traj = KnifeTrajectory.saw_stroke(
        0.0, 0.0, 0.0,
        top_z=top_z, board_z=board_z,
        cycles=2, push_m=0.050, pull_m=0.039, pitch_deg=6.5, speed_m_s=0.045,
        dwell=0.08, ascend_speed=0.10, settle=0.05,
    )
    # Exactly 1 cut event (entry segment)
    assert len(traj.cut_times) == 1

    # Entry segment has tip pitched down +6.5 deg in [2, 8] deg
    entry_seg = next(s for s in traj.segments if s.begins_cut)
    assert 2.0 <= math.degrees(entry_seg.pitch0) <= 8.0
    assert abs(math.degrees(entry_seg.pitch0) - 6.5) < 1e-6

    # Sawing legs (4 legs right after entry)
    entry_idx = traj.segments.index(entry_seg)
    saw_segs = traj.segments[entry_idx + 1 : entry_idx + 5]
    assert len(saw_segs) == 4
    dx = [float(s.p1[0] - s.p0[0]) for s in saw_segs]
    # Push-pull-push-pull signs
    assert dx[0] > 0 and dx[1] < 0 and dx[2] > 0 and dx[3] < 0
    leg_cm = [100.0 * abs(v) for v in dx]
    med_cm = float(np.median(leg_cm))
    assert 2.72 <= med_cm <= 5.05, f"median leg {med_cm} cm outside G4-2 [2.72, 5.05]"

    # Throughout all 4 sawing legs, origin z stays <= top_z (well below ARM_M=8 mm and rearm_height=10 mm)
    for s in saw_segs:
        assert s.p0[2] <= top_z + 1e-9 and s.p1[2] <= top_z + 1e-9
        assert s.p0[2] < top_z + ES.ARM_M and s.p1[2] < top_z + 0.010

    # Final sawing leg is horizontal (pitch == 0) at bottom_z = board_z + board_gap
    assert saw_segs[-1].pitch0 == 0.0 and saw_segs[-1].pitch1 == 0.0
    assert abs(saw_segs[-1].p1[2] - (board_z + 0.3e-3)) < 1e-6

    # Lift segment pitches heel-first (0 -> +6.5 deg while ascending)
    lift_seg = next(s for s in traj.segments[entry_idx + 5 :] if s.p1[2] > s.p0[2] + 0.01)
    assert lift_seg.pitch0 == 0.0 and abs(math.degrees(lift_seg.pitch1) - 6.5) < 1e-6

    # cycles < 2 is refused (cycles=1 cannot finish leveling + horizontal bottom wipe)
    import pytest
    with pytest.raises(ValueError):
        KnifeTrajectory.saw_stroke(0.0, 0.0, 0.0, top_z=top_z, board_z=board_z, cycles=1)


def test_g6_default_off_and_custom_wrist_mount_focal(tmp_path):
    """Verify default-OFF behavior matches 4d071e9 (CAM_PTS, right_wrist_mount), custom standard-schema
    wrist mount loads through wrist_mount.load_fixed_mounts with sha256, and bad rotations are refused."""
    import hashlib
    import pytest

    assert np.array_equal(SE.cam_pts_for_focal(None), SE.CAM_PTS)
    assert np.array_equal(SE.cam_pts_for_focal(24.0), SE.CAM_PTS)
    wide = SE.cam_pts_for_focal(16.0)
    assert wide[2, 0] > SE.CAM_PTS[2, 0]

    T_def, sha_def, p_def = EO.right_wrist_mount(None)
    assert sha_def == EO.WRIST_MOUNT_SHA256 and str(p_def) == str(EO.WRIST_MOUNT_PATH)

    # Valid standard-schema wrist_mounts.json loads cleanly with file-byte sha256
    custom_p = tmp_path / "wrist_mount_real.json"
    custom_doc = {
        "left": {"T_G_cam": {"position_m": [0.0, 0.0, 0.0], "rotation_matrix": np.eye(3).tolist()}},
        "right": {"T_G_cam": {"position_m": [0.01, -0.02, 0.03], "rotation_matrix": np.eye(3).tolist()}},
    }
    custom_p.write_text(json.dumps(custom_doc), encoding="utf-8")
    T_c, sha_c, p_c = EO.right_wrist_mount(custom_p)
    assert p_c == str(custom_p) and sha_c == hashlib.sha256(custom_p.read_bytes()).hexdigest() and sha_c != sha_def
    assert np.allclose(T_c[:3, 3], [0.01, -0.02, 0.03])

    # Non-orthogonal / bad-det rotation matrix is rejected via wrist_mount.load_fixed_mounts
    bad_p = tmp_path / "wrist_mount_bad_rot.json"
    bad_doc = {
        "left": {"T_G_cam": {"position_m": [0.0, 0.0, 0.0], "rotation_matrix": np.eye(3).tolist()}},
        "right": {"T_G_cam": {"position_m": [0.01, -0.02, 0.03], "rotation_matrix": (2.0 * np.eye(3)).tolist()}},
    }
    bad_p.write_text(json.dumps(bad_doc), encoding="utf-8")
    with pytest.raises(ValueError):
        EO.right_wrist_mount(bad_p)

    # Reflection (det = -1) is also rejected
    refl_p = tmp_path / "wrist_mount_refl.json"
    R_refl = np.diag([1.0, 1.0, -1.0]).tolist()
    refl_doc = {
        "left": {"T_G_cam": {"position_m": [0.0, 0.0, 0.0], "rotation_matrix": np.eye(3).tolist()}},
        "right": {"T_G_cam": {"position_m": [0.01, -0.02, 0.03], "rotation_matrix": R_refl}},
    }
    refl_p.write_text(json.dumps(refl_doc), encoding="utf-8")
    with pytest.raises(ValueError):
        EO.right_wrist_mount(refl_p)


def test_v6_real245_geometry_edge_span_covers_128mm_tofu_and_saw():
    """Verify P2 design condition 3: 24.5 cm blade edge_span covers 12.8 cm tofu + 5.0 cm saw push."""
    g = KnifeGeometry(
        half_length=0.1225,
        height=0.070,
        belly_length=0.045,
        tip_rise=0.012,
        spine_taper=0.090,
        edge_thickness=0.40e-3,
        spine_thickness=1.87e-3,
        bevel_height=0.070,
    )
    u_lo, u_hi = TPE.edge_span(g)
    usable_span = u_hi - u_lo
    # 12.8 cm tofu + 5.0 cm saw push = 17.8 cm must fit strictly inside usable_span!
    assert usable_span >= 0.128 + 0.050, f"usable_span={usable_span:.4f} m < 0.178 m"


def test_g9_v6_real245_five_pins_load_and_v5b_unchanged():
    """Verify G9: v6_real245 has all 5 independent pinned files/values (distinct from v5b_visual),
    loads cleanly through elrobot_knife, elrobot_onearm, elrobot_self_eye, and elrobot_hand."""
    import elrobot_hand as EH
    import elrobot_knife as EK

    rec_v6 = EK.record("v6_real245")
    rec_v5b = EK.record("v5b_visual")
    for k in ("usd_sha256", "mount_sha256", "hulls_sha256", "hand_points_sha256"):
        assert rec_v6[k] and rec_v6[k] != rec_v5b[k], f"v6_real245 {k} must be distinct from v5b_visual"

    mnt = EO.load_knife_mount_pinned("v6_real245")
    assert mnt["T"].shape == (4, 4)
    g_v6 = SE.geometry("v6_real245")
    assert set(g_v6["knife"]) == {"knife_blade", "knife_bolster", "knife_handle"}
    pts, _ = EH.load_points(EK.get("v6_real245")["hand_points"]["path"], EK.get("v6_real245")["hand_points"]["sha256"])
    assert pts.ndim == 2 and pts.shape[1] == 3 and len(pts) > 5000
    u_lo, u_hi = TPE.edge_span(EK.get("v6_real245")["mpm"]["geometry"])
    assert (u_hi - u_lo) >= 0.128 + 0.050


def test_v7_realfit_registered_and_v6_real245_unchanged():
    """Verify v7_realfit is registered with REAL_KNIFE_MOUNT_FIT_r1 full_fit.T_G_knife verbatim,
    loads cleanly across all 5 pins, and leaves v6_real245 completely untouched."""
    import elrobot_hand as EH
    import elrobot_knife as EK

    rec_v7 = EK.record("v7_realfit")
    rec_v6 = EK.record("v6_real245")
    # v6_real245 pins remain byte-identical
    assert rec_v6["mount_sha256"] == "79ede9c29ba600761c599e727090dc70b38e192c0c68719ce1f567409d65a3f7"
    assert rec_v6["hand_points_sha256"] == "076390b47c08995a7ce85c34793399f09fe3b768d2f30b4d0db5b0d632f1a296"
    # v7_realfit has its own mount and hand_points pins while sharing 24.5x7.0 cm blade geometry/USD/hulls
    assert rec_v7["mount_sha256"] == "b9079da9859b87d4a43591dbc7c3de89ac448fd5d034924f40c03a7434c910a5"
    assert rec_v7["mount_sha256"] != rec_v6["mount_sha256"]
    assert rec_v7["hand_points_sha256"] == "7b8b9b5d5f0e697dd773d56ec037b4886e28c78fb382b8611d50e4a62fe491f9"
    assert rec_v7["usd_sha256"] == rec_v6["usd_sha256"]
    assert rec_v7["hulls_sha256"] == rec_v6["hulls_sha256"]

    mnt = EO.load_knife_mount_pinned("v7_realfit")
    assert mnt["T"].shape == (4, 4)
    assert np.allclose(EK.get("v7_realfit")["mpm"]["knife_in_link"][:3, 3], [0.1225, 0.0, 0.0])
    pts7, _ = EH.load_points(EK.get("v7_realfit")["hand_points"]["path"], EK.get("v7_realfit")["hand_points"]["sha256"])
    assert pts7.ndim == 2 and pts7.shape[1] == 3 and len(pts7) > 5000


def test_h_ped_with_pedestal_is_unchanged():
    """Item 1 (a): With a pedestal box present (pos_m[2] > 0), h_ped and safety_posthoc.measure
    match the exact pedestal-box GJK path."""
    import safety_posthoc as SP
    q = np.array([[0.0, 0.3, -0.2, 0.5, 0.0, 1.2, 0.0]], dtype=float)
    pos_m = [-0.36596134814244685, -0.18957445768112707, 0.15]
    yaw = -0.18364014726046474
    B = EO.base_pose(pos_m, yaw)
    box = EO.pedestal_box_entry(pos_m, yaw)
    assert box is not None
    ped = (box[3]["lo"], box[3]["hi"])
    T_k = EO.load_knife_mount_pinned("v5b_visual")["T"]
    T_c, _, _ = EO.right_wrist_mount(None)
    hp = SE.h_ped(q, B, T_k, ped, knife="v5b_visual")
    doc = SP.measure(q, {"B": B, "ped": ped, "T_G_knife": T_k, "knife": "v5b_visual", "T_G_cam": T_c, "focal_mm": None})
    assert doc["h_ped"]["mm"] == hp["mm"] and doc["h_ped"]["part"] == hp["part"]
    assert doc["h_ped"]["mm"] is not None and doc["h_ped"]["mm"] > 0.0
    assert doc["contact"]["h_ped"] is False


def test_h_ped_no_pedestal_measures_counter_halfspace_z0():
    """Item 1 (b): Without a pedestal box (pos_m[2] == 0, ped=None), h_ped measures the
    exact distance from non-installation links + knife to the counter top half-space z <= 0."""
    import safety_posthoc as SP
    import arm_ik
    q = np.array([[0.0, 0.3, -0.2, 0.5, 0.0, 1.2, 0.0]], dtype=float)
    pos_m = [0.0, 0.0, 0.0]
    assert EO.pedestal_box_entry(pos_m, 0.0) is None
    B = EO.base_pose(pos_m, 0.0)
    T_k = EO.load_knife_mount_pinned("v5b_visual")["T"]
    T_c, _, _ = EO.right_wrist_mount(None)
    hp = SE.h_ped(q, B, T_k, None, knife="v5b_visual")
    g = SE.geometry("v5b_visual")
    excluded = set(SE.installation_links("v5b_visual"))
    Tl, _ = g["robot"].fk(arm_ik._joints(q[0]))
    placed = [(n, B @ Tl[n], p) for n, p in g["links"].items() if n not in excluded and n in Tl]
    Kw = B @ Tl["Gripper_Base_v1_1"] @ T_k
    placed += [(n, Kw, p) for n, p in g["knife"].items()]
    manual_min_z = min(float(np.min((p.points @ T[:3, :3].T + T[:3, 3])[:, 2])) for _, T, p in placed)
    assert hp["mm"] is not None
    if manual_min_z < SE.PED_CLEAR_M:
        assert hp["mm"] == round(1e3 * max(0.0, manual_min_z), 3)
    else:
        assert hp["mm"] <= round(1e3 * manual_min_z, 3) + 1e-6
    doc = SP.measure(q, {"B": B, "ped": None, "T_G_knife": T_k, "knife": "v5b_visual", "T_G_cam": T_c, "focal_mm": None})
    assert doc["h_ped"]["mm"] == hp["mm"]


def test_h_ped_no_pedestal_threshold_boundary():
    """Item 1 (c): Threshold boundary on counter top half-space z <= 0:
    shifting base Z so min_z == +0.001 m gives h_ped == 1.0 mm (contact=False);
    shifting base Z so min_z <= 0.0 m gives h_ped == 0.0 mm (contact=True)."""
    import safety_posthoc as SP
    import arm_ik
    q = np.array([[0.0, 0.3, -0.2, 0.5, 0.0, 1.2, 0.0]], dtype=float)
    T_k = EO.load_knife_mount_pinned("v5b_visual")["T"]
    T_c, _, _ = EO.right_wrist_mount(None)
    g = SE.geometry("v5b_visual")
    excluded = set(SE.installation_links("v5b_visual"))
    Tl, _ = g["robot"].fk(arm_ik._joints(q[0]))
    placed = [(n, Tl[n], p) for n, p in g["links"].items() if n not in excluded and n in Tl]
    Kw = Tl["Gripper_Base_v1_1"] @ T_k
    placed += [(n, Kw, p) for n, p in g["knife"].items()]
    min_z_at_0 = min(float(np.min((p.points @ T[:3, :3].T + T[:3, 3])[:, 2])) for _, T, p in placed)

    B_above = EO.base_pose([0.0, 0.0, 0.001 - min_z_at_0], 0.0)
    doc_above = SP.measure(q, {"B": B_above, "ped": None, "T_G_knife": T_k, "knife": "v5b_visual", "T_G_cam": T_c, "focal_mm": None})
    assert abs(doc_above["h_ped"]["mm"] - 1.0) <= 0.002
    assert doc_above["contact"]["h_ped"] is False

    B_touch = EO.base_pose([0.0, 0.0, -0.001 - min_z_at_0], 0.0)
    doc_touch = SP.measure(q, {"B": B_touch, "ped": None, "T_G_knife": T_k, "knife": "v5b_visual", "T_G_cam": T_c, "focal_mm": None})
    assert doc_touch["h_ped"]["mm"] == 0.0
    assert doc_touch["contact"]["h_ped"] is True


def test_second_offset_deg_default_90_is_byte_identical():
    """With default second_offset_deg=90.0 (or omitted in base JSON), dice_knife_plan,
    dice_place, direction_yaws, and read_second_offset_deg match legacy 90-deg behavior byte-identically."""
    from types import SimpleNamespace
    import elrobot_knife as EK

    assert EO.read_second_offset_deg({}) == 90.0
    assert EO.read_second_offset_deg({"dice": {"second_deg": -90}}) == 90.0
    assert TPE.direction_yaws(0.5, 90) == TPE.direction_yaws(0.5, 90, second_offset_deg=90.0)
    assert TPE.direction_yaws(0.5, -90) == TPE.direction_yaws(0.5, -90, second_offset_deg=90.0)

    sim = SimpleNamespace(
        knife_geometry=EK.get("v5b_visual")["mpm"]["geometry"],
        block_min=np.array([-0.048, -0.046, 0.0], dtype=float),
        block_max=np.array([0.048, 0.046, 0.023], dtype=float),
        board_z=0.012,
    )
    W = np.eye(4, dtype=float)
    base_xy = np.array([-0.36, -0.19], dtype=float)
    p_def = TPE.dice_knife_plan(W, sim, (2, 2), [], base_xy, 0.2, second_deg=90, first_deg=0)
    p_90 = TPE.dice_knife_plan(W, sim, (2, 2), [], base_xy, 0.2, second_deg=90, first_deg=0, second_offset_deg=90.0)
    assert json.dumps(p_def) == json.dumps(p_90)


def test_second_offset_deg_oblique_r3_delta():
    """Oblique second_offset_deg=-29.3075 (r3 real two-dir Delta) produces exact second-direction
    yaw = yaw_a - 29.3075 deg and rejects invalid offsets (0, +-180, bool, non-finite)."""
    from types import SimpleNamespace
    import pytest
    import elrobot_knife as EK

    delta = -29.3075
    assert EO.read_second_offset_deg({"dice": {"second_offset_deg": delta}}) == pytest.approx(delta)
    for bad in (0, 0.0, 180, -180, 200, True, "90", float("nan")):
        with pytest.raises(EO.BaseError):
            EO.read_second_offset_deg({"dice": {"second_offset_deg": bad}})

    sim = SimpleNamespace(
        knife_geometry=EK.get("v7_realfit")["mpm"]["geometry"],
        block_min=np.array([-0.062, -0.064, 0.0], dtype=float),
        block_max=np.array([0.062, 0.064, 0.035], dtype=float),
        board_z=0.012,
    )
    W = np.eye(4, dtype=float)
    base_xy = np.array([0.0, 0.0], dtype=float)
    yaw_a = math.radians(92.5386)
    plan = TPE.dice_knife_plan(W, sim, (2, 2), [], base_xy, yaw_a, second_deg=90, first_deg=0, second_offset_deg=delta)
    expected_y2 = math.atan2(math.sin(yaw_a + math.radians(delta)), math.cos(yaw_a + math.radians(delta)))
    assert abs(plan[0][0] - yaw_a) < 1e-9
    assert abs(plan[1][0] - expected_y2) < 1e-9


def test_render_16_9_resize_default_off_and_bilinear_resize():
    """Item 7: --render-16-9-resize is omitted from setup_args when False (default-OFF G6 identity),
    included when True, and resize_rgb_bilinear matches PIL.Image.Resampling.BILINEAR bit-for-bit."""
    from types import SimpleNamespace
    from PIL import Image

    assert TPE.REAL_ASPECT_RENDER_WH == (448, 252)
    assert 448 * 9 == 252 * 16 and 448 >= 304 and 252 >= 224

    rec_off = TPE.setup_args(SimpleNamespace(visual_background=None, render_16_9_resize=False))
    assert "render_16_9_resize" not in rec_off
    rec_on = TPE.setup_args(SimpleNamespace(visual_background=None, render_16_9_resize=True))
    assert rec_on["render_16_9_resize"] is True

    rng = np.random.default_rng(7)
    src = rng.integers(0, 256, size=(252, 448, 3), dtype=np.uint8)
    top_out = TPE.resize_rgb_bilinear(src, (304, 224))
    wrist_out = TPE.resize_rgb_bilinear(src, (224, 224))
    assert top_out.shape == (224, 304, 3) and top_out.dtype == np.uint8
    assert wrist_out.shape == (224, 224, 3) and wrist_out.dtype == np.uint8
    ref_top = np.asarray(Image.fromarray(src).resize((304, 224), Image.Resampling.BILINEAR), dtype=np.uint8)
    ref_wrist = np.asarray(Image.fromarray(src).resize((224, 224), Image.Resampling.BILINEAR), dtype=np.uint8)
    assert np.array_equal(top_out, ref_top)
    assert np.array_equal(wrist_out, ref_wrist)
    # No-op when already at target size
    assert TPE.resize_rgb_bilinear(wrist_out, (224, 224)) is wrist_out


def test_wrist_render_16_9_resize_is_wrist_only_and_default_off():
    """--wrist-render-16-9-resize (12-10): off = the previous demonstrations' camera path (nothing in setup.json, no resize target, the top camera file
    read at --top-size); on = the wrist alone rendered at 448x252 and resized to --img x --img, the top camera untouched; --render-16-9-resize still does both."""
    from types import SimpleNamespace

    ns = lambda **kw: SimpleNamespace(**{"render_16_9_resize": False, "wrist_render_16_9_resize": False, "img": 224, "top_size": [304, 224], **kw})  # noqa: E731
    # the helper: the wrist is rendered at 16:9 with either flag, and with neither it is not
    assert TPE.wrist_render_16_9(ns()) is False
    assert TPE.wrist_render_16_9(ns(wrist_render_16_9_resize=True)) is True
    assert TPE.wrist_render_16_9(ns(render_16_9_resize=True)) is True
    # an args object without the new attribute (the older tests' stubs) is the old behaviour
    assert TPE.wrist_render_16_9(SimpleNamespace(render_16_9_resize=False)) is False
    assert TPE.wrist_render_16_9(SimpleNamespace(render_16_9_resize=True)) is True
    # resize targets: wrist alone for the new flag (the top camera present or not), both for the old flag
    assert TPE.resize_targets_for(ns(wrist_render_16_9_resize=True), True) == {"wrist": (224, 224)}
    assert TPE.resize_targets_for(ns(wrist_render_16_9_resize=True), False) == {"wrist": (224, 224)}
    assert TPE.resize_targets_for(ns(render_16_9_resize=True), True) == {"wrist": (224, 224), "top": (304, 224)}
    assert TPE.resize_targets_for(ns(render_16_9_resize=True), False) == {"wrist": (224, 224)}
    # setup.json: the key is left out when False (the previous record, byte for byte), recorded when True
    rec_off = TPE.setup_args(SimpleNamespace(visual_background=None, render_16_9_resize=False, wrist_render_16_9_resize=False))
    assert "wrist_render_16_9_resize" not in rec_off and "render_16_9_resize" not in rec_off
    rec_on = TPE.setup_args(SimpleNamespace(visual_background=None, render_16_9_resize=False, wrist_render_16_9_resize=True))
    assert rec_on["wrist_render_16_9_resize"] is True and "render_16_9_resize" not in rec_on
    # the command line
    src = (Path(TPE.__file__)).read_text()
    assert 'ap.add_argument("--wrist-render-16-9-resize", action="store_true"' in src
    # the sources: the top camera file is still read at REAL_ASPECT_RENDER_WH only with the old flag, and the new helper stands at the wrist's three places
    assert "TC.load(args.top_camera, REAL_ASPECT_RENDER_WH if args.render_16_9_resize else args.top_size)" in src
    assert src.count("if wrist_render_16_9(args)") == 3  # the wrist sensor size, the wrist aperture, the resize targets
    assert src.count("args.render_16_9_resize") == 3  # the helper, resize_targets_for, and the top camera file (TC.load): the old flag is the only one that reaches the top


def test_dice_outcome_expected_pieces_generalized():
    """Verify dice_outcome / expected_dice_pieces:
    - default (90 deg) is byte-identical to (c0+1)*(c1+1) (9 for 2x2, 16 for 3x3),
    - oblique 29.31 deg (and -29.3075 deg) on 124x128 mm tofu yields 7 positive-area cells,
    - explicit expected_pieces argument overrides cleanly."""
    from types import SimpleNamespace

    lo = np.array([-0.062, -0.064, 0.0], dtype=float)
    hi = np.array([0.062, 0.064, 0.035], dtype=float)
    assert TPE.expected_dice_pieces((2, 2), lo, hi, second_offset_deg=90.0) == 9
    assert TPE.expected_dice_pieces((3, 3), lo, hi, second_offset_deg=90.0) == 16
    assert TPE.expected_dice_pieces((2, 2), lo, hi, second_offset_deg=29.31) == 7
    assert TPE.expected_dice_pieces((2, 2), lo, hi, second_offset_deg=-29.3075) == 7

    # Stub sim for dice_outcome byte-identity check at default 90 deg vs explicit 90.0
    pts = np.zeros((90, 3), dtype=float)
    pts[:, 2] = 0.02
    sim = SimpleNamespace(
        positions=lambda: pts,
        pieces=lambda: np.repeat(np.arange(9), 10),
        piece_groups=lambda: np.arange(9),
        board_z=0.012,
        n_cuts=4,
        cut_complete=lambda c: True,
        particle_mass=0.005,
    )
    o_def = TPE.dice_outcome(sim, (2, 2), lo, hi)
    o_90 = TPE.dice_outcome(sim, (2, 2), lo, hi, second_offset_deg=90.0)
    assert json.dumps(o_def, sort_keys=True) == json.dumps(o_90, sort_keys=True)
    assert o_def["expected_pieces"] == 9

    o_obl = TPE.dice_outcome(sim, (2, 2), lo, hi, second_offset_deg=-29.3075)
    assert o_obl["expected_pieces"] == 7

    o_exp = TPE.dice_outcome(sim, (2, 2), lo, hi, expected_pieces=7)
    assert o_exp["expected_pieces"] == 7


def test_dice_place_forwards_non_orthogonal_second_offset_deg_and_fallback(monkeypatch):
    """Verify dice_place(..., second_offset_deg=-29.3075) explicitly forwards delta to every
    dice_knife_plan call on both the grid-search path and the best-is-None fallback path."""
    from types import SimpleNamespace
    import elrobot_knife as EK

    delta = -29.3075
    seen_offsets = []
    real_plan = TPE.dice_knife_plan

    def spy(W, sim, counts, obstacles, base_xy, yaw_a, second_deg=None, first_deg=None, second_offset_deg="not passed"):
        seen_offsets.append(second_offset_deg)
        plan = real_plan(W, sim, counts, obstacles, base_xy, yaw_a, second_deg=second_deg, first_deg=first_deg,
                         second_offset_deg=second_offset_deg)
        return [(y, u, min(c, 0.0)) for y, u, c in plan]  # force every grid point to be tried

    monkeypatch.setattr(TPE, "dice_knife_plan", spy)
    sim = SimpleNamespace(
        knife_geometry=EK.get("v7_realfit")["mpm"]["geometry"],
        block_min=np.array([-0.062, -0.064, 0.0], dtype=float),
        block_max=np.array([0.062, 0.064, 0.035], dtype=float),
        board_z=0.012,
    )
    W = np.eye(4, dtype=float)
    base_xy = np.array([0.0, 0.0], dtype=float)
    yaw_a = math.radians(92.5386)

    # Grid search path: every tried placement must forward second_offset_deg == delta
    TPE.dice_place(lambda d: W, sim, (2, 2), [], base_xy, yaw_a, np.array([-1.0, -1.0]), np.array([1.0, 1.0]),
                   step=0.1, second_deg=90, first_deg=0, second_offset_deg=delta)
    assert len(seen_offsets) > 5 and set(seen_offsets) == {delta}

    # Fallback path (best is None: food fits nowhere on board): fallback must also forward delta
    seen_offsets.clear()
    TPE.dice_place(lambda d: W, sim, (2, 2), [], base_xy, yaw_a, np.array([9.0, 9.0]), np.array([9.1, 9.1]),
                   step=0.1, second_deg=90, first_deg=0, second_offset_deg=delta)
    assert seen_offsets == [delta]
