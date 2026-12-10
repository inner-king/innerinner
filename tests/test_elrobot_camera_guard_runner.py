# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Source-text checks of the runner's camera guard wiring (scripts/elrobot/twoarm/episode_tofu.py; coder 2, 2026-11-14; the brief's B5 and B6).

No CPU test boots the runner, so the order of the guard, its refusals and its exits, and the calls it makes are checked here, as in
tests/test_elrobot_press_runner.py. The rules the guard applies are tested in tests/test_elrobot_camera_guard_arms.py, and the copy table by
copy_table.py --check and tests/test_elrobot_tofu_copy.py."""

from pathlib import Path

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
GUARD_START = "# --- 두부 전용 begin: camera guard ---"
GUARD_END = "# --- 두부 전용 end: camera guard ---"


def _src():
    return (TWOARM / "episode_tofu.py").read_text(encoding="utf-8")


def _main_src():
    src = _src()
    return src[src.index("def main():"):src.index('if __name__ == "__main__":')]


def _guard_block():
    src = _src()
    return src[src.index(GUARD_START):src.index(GUARD_END)]


def test_the_guard_runs_after_the_plan_gap_refusals_and_before_the_press_targets():
    main = _main_src()
    gap = main.index('refuse_seed("plan_gap"')
    guard = main.index("camera_guard_arms.check_variant(")
    targets = main.index('press_top_plan_q = np.asarray(press_plan["variants"]["top"]["q_hold"], dtype=float)')
    assert gap < guard < targets


def test_the_guard_comes_before_the_episode_folder_and_a_guard_only_run_returns_before_it():
    main = _main_src()
    guard = main.index("camera_guard_arms.check_variant(")
    only_return = main.index("        return\n", guard)  # the guard-only run's return: at the body's indentation, not a nested function's
    folder = main.index("OUT.mkdir(parents=True, exist_ok=True)")
    assert guard < only_return < folder


def test_a_camera_the_guard_refuses_is_a_refused_seed_and_the_guards_own_failure_stops_the_run():
    block = _guard_block()
    assert 'refuse_seed("camera_clearance", camera_guard_arms.refusal_detail(guard_result), episode_draws)' in block
    assert "if not guard_result[\"check\"][\"ok\"] and not CAMERA_GUARD_ONLY:" in block  # a guard-only run records the refusal instead
    assert "except Exception as guard_exc" in block
    assert 'raise SystemExit(f"refused: the camera guard failed: {guard_error}") from guard_exc' in block


def test_the_variants_are_checked_top_then_bound_with_the_runners_clearance_and_both_wrist_apertures():
    block = _guard_block()
    assert 'for guard_name in ("top", "bound"):' in block
    assert 'press_plan["variants"][guard_name]' in block
    assert "clearance=clearance, width=IMG, height=IMG)" in block
    assert 'clearance = ExactClearance(str(Path(__file__).resolve().parent / "collider_hulls.npz"), T_G_knife=T_G_KNIFE)' in _src()
    assert 'WRIST_APERTURE_MM["wrist_left"]' in block and 'WRIST_APERTURE_MM["wrist_right"]' in block


def test_the_static_surfaces_are_read_from_the_stage_with_both_robots_and_the_knife_left_out():
    block = _guard_block()
    assert 'scene_surfaces.read_surfaces(og.sim.stage, root_path="/World",' in block
    assert "exclude_prefixes=(left.prim_path, right.prim_path, knife.prim_path)" in block
    assert "camera_clearance.StaticSurfaces(guard_soups)" in block


def test_the_guard_only_variables_are_read_before_the_simulator_boots_and_a_mounts_file_is_refused_without_guard_only():
    src = _src()
    assert src.index("GUARD_ENV = camera_guard_arms.guard_settings(os.environ)") < src.index("import omnigibson as og")
    assert "raise SystemExit(str(_guard_env_err))" in src
    assert 'WRIST_MOUNTS_FILE = wm.load_fixed_mounts(GUARD_ENV["wrist_mounts_json"])' in src
    assert 'raise SystemExit(f"refused: WRIST_MOUNTS_JSON' in src


def test_the_mounts_in_use_are_the_pinned_file_or_the_guard_only_override_and_both_arms_take_them():
    src = _src()
    assert "wrist_in_use = WRIST_MOUNTS_FILE if WRIST_MOUNTS_FILE is not None else wrist_pinned" in src
    assert 'LEFT_MOUNT = wrist_in_use["left"]' in src
    assert 'RIGHT_MOUNT = wrist_in_use["right"]' in src
    assert "guard_src = wrist_in_use" in src


def test_the_guard_only_record_is_named_for_the_episode_and_carries_the_mounts_file_and_its_hash():
    block = _guard_block()
    assert 'guard_json = Path(OUT_DIR) / f"camera_guard_{NAME}.json"' in block
    assert 'guard_only=GUARD_ENV["guard_only_value"] or None' in block
    assert "mounts=camera_guard_arms.mount_record(LEFT_MOUNT, RIGHT_MOUNT, source=guard_src[\"path\"], sha256=guard_src[\"sha256\"]," in block


def test_the_guard_record_reaches_the_episode_json_as_meta_camera_guard():
    assert 'meta["camera_guard"] = camera_guard_out' in _src()
