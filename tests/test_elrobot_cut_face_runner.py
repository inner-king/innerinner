# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Source-text checks of the runner's cut-face check picture (scripts/elrobot/twoarm/episode_tofu.py, coder 2, 2026-11-14; the code lead's GO 11,
and the fix after its review of the camera choice). The block takes the two pieces' last poses, the environment that can stand in the view (the
board, the table and the pedestals as world boxes; the knife and the arms' visible shells as boxes of their placed points at the last physics step),
and chooses the camera with the hidden piece together (cut_view.choose_pair). It hides the chosen piece in the render only, takes CUT_FACE_RENDERS
renders of the chosen pose with the front camera, saves the last read, restores the piece's visibility, and writes meta["cut_face_view"] with the
eye, the pose, the hidden piece, the scores of every scenario, and the render count. It takes no physics step. The camera geometry is checked in
tests/test_elrobot_cut_view.py; the render needs the GPU."""

from pathlib import Path

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"


def _src():
    return (TWOARM / "episode_tofu.py").read_text(encoding="utf-8")


def _block(src):
    begin = src.index("# --- 두부 전용 begin: cut face picture ---")
    return src[begin:src.index("# --- 두부 전용 end: cut face picture ---")]


def test_the_block_chooses_the_camera_with_the_hidden_piece_from_the_last_piece_poses_and_the_environment():
    block = _block(_src())
    assert "import cut_view" in block
    assert 'geo = cut_view.cut_face_samples(cut0, size, last["mats"])' in block
    assert "pair = cut_view.choose_pair(geo[\"hull_points\"], geo[\"cap_samples\"], geo[\"cap_normals\"], geo[\"labels\"], env_points, env_labels," in block
    assert 'for label, obj in (("board", board), ("table", table), ("pedestal_right", ped_r), ("pedestal_left", ped_l)):' in block
    assert "lo, hi = (np.asarray(v, dtype=float) for v in obj.aabb)" in block
    assert "shells = ExactClearance(Path(__file__).resolve().parent / \"collider_hulls.npz\", T_G_knife=T_G_KNIFE, shape=\"stl\")" in block
    assert 'poses = gap_poses[side][-1]' in block
    assert 'knife_T = geom_steps[-1]["knife_mat"]' in block
    assert 'last.get("cut_count") != 1' in block  # a second cut is not pictured from the first cut's geometry


def test_the_hidden_piece_is_hidden_in_the_render_only_and_its_visibility_is_restored():
    block = _block(_src())
    assert "hidden_obj.visible = False" in block
    assert "hidden_obj.visible = True" in block
    assert "try:" in block and "finally:" in block
    assert block.index("hidden_obj.visible = False") < block.index("try:") < block.index("finally:") < block.index("hidden_obj.visible = True")


def test_the_render_is_twenty_renders_of_the_chosen_pose_and_the_last_read_is_saved():
    block = _block(_src())
    assert "CUT_FACE_RENDERS = 20" in block
    assert "for _ in range(CUT_FACE_RENDERS):" in block
    assert "obs = cam.get_obs()" in block
    assert 'Image.fromarray(rgb).save(OUT / "cut_face.png")' in block
    assert 'cam.set_position_orientation(position=th.tensor(view["eye_m"], dtype=th.float)' in block
    assert 'cam = cams["front"]' in block


def test_the_renders_come_before_the_one_read_and_the_hiding_comes_before_the_renders():
    # get_obs() reads the annotators' last frame and renders nothing (omnigibson/sensors/sensor_base.py get_obs, vision_sensor.py _get_obs):
    # the frame comes from og.sim.render(), so the picture is read after CUT_FACE_RENDERS renders, all of them after the hiding
    block = _block(_src())
    loop = block.index("for _ in range(CUT_FACE_RENDERS):\n                og.sim.render()")
    read = block.index("obs = cam.get_obs()")
    assert block.count("og.sim.render()") == 1  # one render per turn of the loop, so the loop's count is the render count
    assert block.count("obs = cam.get_obs()") == 1
    assert block.index("hidden_obj.visible = False") < block.index("try:") < loop < read < block.index("finally:")


def test_the_two_expected_absences_come_back_as_a_reason_and_only_the_unexpected_cases_raise():
    # no cut, or two or more cuts, is a reason the record names (cut_view.picture_absence), and the block returns it before anything else can raise.
    # The raises left are the unexpected ones: the one cut's last pieces poses, the arms' link poses, a piece missing from the scene.
    block = _block(_src())
    decided = block.index("absent = cut_view.picture_absence(cut_rule.cut_log)")
    returned = block.index('return {"file": None, "reason": absent}')
    assert decided < returned < block.index("raise ValueError(")
    raises = [line.strip() for line in block.splitlines() if "raise ValueError(" in line]
    assert len(raises) == 3 and not any("no cut" in line or "two" in line for line in raises)


def test_no_physics_step_is_taken_in_the_block():
    block = _block(_src())
    for call in ("step_physics", "og.sim.step", "physics_step(", "transition_rule_api.step"):
        assert call not in block, call
    assert '"physics_steps": 0' in block


def test_the_record_names_the_hidden_piece_the_scores_the_camera_pose_and_the_render_count_and_is_guarded_and_written():
    src = _src()
    block = _block(src)
    for key in ('"hidden_piece": hidden', '"chosen_scenario": pair["chosen"]', '"renders": CUT_FACE_RENDERS', '"eye_m": view["eye_m"]',
                '"camera_orientation_xyzw": view["quat_xyzw"]', '"unhidden_best"', '"scenarios"', '"grazing_only": view["grazing_only"]'):
        assert key in block, key
    assert "the hidden piece is hidden in the render only" in block  # the record says the hiding is for the picture alone
    assert 'tofu_record.guarded_record(record_errors, "cut_face_view", cut_face_block, default=None)' in src
    assert 'meta["cut_face_view"] = cut_face_out' in src


def test_the_block_sits_after_the_bolster_path_and_before_the_episode_record():
    src = _src()
    assert src.index("# --- 두부 전용 end: bolster path record ---") < src.index("# --- 두부 전용 begin: cut face picture ---") < src.index(
        "# --- 두부 전용 begin: episode record ---")
