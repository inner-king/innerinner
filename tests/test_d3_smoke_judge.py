# SPDX-License-Identifier: Apache-2.0
"""The D3 smoke judge (scripts/cutting/d3_smoke_judge.py): the positive control and the breaks.

The good record is built with the generator's own record functions (backgrounds.background_static and draw_background,
the dice field names of tofu_policy_episodes.dice_outcome, top_camera's readback names, elrobot_onearm's prep names), so it
carries the keys the generator writes. Each break changes one input and must turn only its own item away from PASS; an
omitted input must not be PASS either.
"""

import copy, os
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts" / "cutting"), str(REPO / "scripts" / "elrobot" / "twoarm")]

import backgrounds as BG  # noqa: E402
import d3_smoke_judge as J  # noqa: E402

ARM = [f"arm_{i}" for i in range(7)]
KP, KD, EFFORT = 2.5, 0.05, 2.94
ALL_GROUPS = ("1", "2", "3", "4")
EXPECTED_COMMIT = "c" * 40  # the GO's commit, passed to the judge
RUNNER = {"commit": EXPECTED_COMMIT, "generator_sha256": "d" * 64, "dirty": False}  # the positive control: a clean tree


def _good(tmp):
    scene = tmp / "scene"
    (scene / "s14_og").mkdir(parents=True)
    (scene / "s14_og" / "reconstructed_og_scene.json").write_text(json.dumps({"objects_info": {"init_info": {}}}))
    static = BG.background_static("kitchen_p1", files=[], removed=BG.removed_objects({}, "kitchen_p1"))
    draw = BG.draw_background(static, seed=0)
    draw["applied"] = {"lighting": True, "mesh_hue": False, "plate": False}  # a splat: no hue; the plate is reported only
    readback = {j: {"stiffness": KP, "damping": KD, "max_effort": EFFORT} for j in ARM + ["jaw_1", "jaw_2"]}
    setup = {
        "args": {"scene": str(scene), "max_hand_drift_deg": 5.0, "max_board_move_mm": 2.0},
        "runner": dict(RUNNER),
        "background": static,
        "top_camera": {"readback": {"fx": 0.1, "fy": 0.1, "cx": 0.1, "cy": 0.1, "position_mm": 0.05, "rotation_deg": 0.005}},
        "elrobot": {
            "drives": {"drive_readback": readback,
                       "drive_check": {"expected": {"stiffness": KP, "damping": KD, "max_effort": EFFORT}, "arm_checked": ARM}},
            "robot_base": {"pos_m": [0.1, 0.2, 0.0], "yaw_rad": 0.0, "diff_mm": 0.0, "diff_deg": 0.0, "ok": True},
            "scene_unmoved": {"tolerance": {"pos_mm": 1.0, "angle_deg": 0.1}, "objects_checked": 3, "max_move_mm": 0.0,
                              "max_move_name": None, "max_turn_deg": 0.0, "ok": True},
        },
    }
    dice = {"planned_cuts": 8, "expected_pieces": 25, "cut_complete": [True] * 8, "all_cuts_complete": True, "n_cuts": 8,
            "pieces": 25, "pieces_over_tenth": 25, "piece_mass_g": [11.2] * 25, "mass_cv": 0.1, "mass_ratio_to_ideal": [1.0] * 25,
            "ratio_min": 0.7, "ratio_max": 1.1, "crumbs_mass_frac": 0.0, "escaped_frac": 0.0}
    ep = {"seed": 0, "mode": "dice", "background": draw,
          "outcome": {"held": True, "hand_drift_deg": 0.1, "board_moved_mm": 0.1, "ik_over_limit": False, "sim_blown": False,
                      "dice": dice, "dice_basic": True, "dice_strict": True, "other_objects_moved_mm": {"iter_2": 0.3},
                      "mount_drift_max_mm": 0.1, "mount_drift_max_deg": 0.1, "limit_step_clipped_ticks": 0,
                      "wall_s": 100.0, "mpm_step_ms": 40.0}}
    rng = np.random.default_rng(0)
    npz = {"images_top": rng.integers(40, 200, (8, 32, 32, 3), dtype=np.uint8),
           "images_wrist": rng.integers(40, 200, (8, 32, 32, 3), dtype=np.uint8)}
    warn = "[WARN] deprecated call 3 times in tofu\n"
    return {"setup": setup, "ep": ep, "npz": npz, "log": "INFO start\n" + warn, "ref": "INFO start\n" + warn}


def _write(tmp, rec):
    run = tmp / "run"
    run.mkdir(parents=True, exist_ok=True)
    (run / "setup.json").write_text(json.dumps(rec["setup"]))
    (run / "ep_00000.json").write_text(json.dumps(rec["ep"]))
    np.savez(run / "ep_00000.npz", **rec["npz"])
    (run / "run.log").write_text(rec["log"])
    ref = tmp / "ref.log"
    ref.write_text(rec["ref"])
    return run, ref


def _judge(tmp, rec, dispositions=None):
    run, ref = _write(tmp, rec)
    (res,) = J.judge_run(run, reference_log=ref, log=run / "run.log", dispositions=dispositions, expected_commit=EXPECTED_COMMIT)
    return res


def _others_pass(groups, target):
    return all(groups[g] == J.PASS for g in ALL_GROUPS if g != target)


def test_the_good_record_passes_every_item(tmp_path):
    res = _judge(tmp_path, _good(tmp_path))
    assert res["groups"] == {g: J.PASS for g in ALL_GROUPS}, [r for r in res["rows"] if r["state"] != J.PASS]
    assert res["verdict"] == J.PASS


def _break(rec, path, value=None, delete=False):
    node = rec
    for key in path[:-1]:
        node = node[key]
    if delete:
        del node[path[-1]]
    else:
        node[path[-1]] = value
    return rec


BREAKS = [
    # item 1: the setup gate
    ("1", "drive readback off", lambda r: _break(r, ["setup", "elrobot", "drives", "drive_readback", "arm_0", "stiffness"], 1.0)),
    ("1", "drive readback omitted", lambda r: _break(r, ["setup", "elrobot", "drives", "drive_check"], delete=True)),
    ("1", "robot base not ok", lambda r: _break(r, ["setup", "elrobot", "robot_base", "ok"], False)),
    ("1", "robot base omitted", lambda r: _break(r, ["setup", "elrobot", "robot_base"], delete=True)),
    ("1", "a prop moved", lambda r: _break(r, ["setup", "elrobot", "scene_unmoved", "max_move_mm"], 2.0)),
    ("1", "scene check omitted", lambda r: _break(r, ["setup", "elrobot", "scene_unmoved"], delete=True)),
    ("1", "top camera readback off", lambda r: _break(r, ["setup", "top_camera", "readback", "fx"], 0.9)),
    ("1", "top camera readback omitted", lambda r: _break(r, ["setup", "top_camera"], delete=True)),
    ("1", "lighting not read back", lambda r: _break(r, ["ep", "background", "applied", "lighting"], False)),
    ("1", "removed object not the rule's", lambda r: _break(r, ["setup", "background", "removed"],
                                                           [{"name": "x", "category": "onion", "reason": "y"}])),
    ("1", "background record omitted", lambda r: _break(r, ["setup"], r["setup"] | {"background": None})),
    ("1", "z offset off", lambda r: _break(r, ["setup", "background", "background_z_offset_m"], 0.02)),
    ("1", "z offset omitted", lambda r: _break(r, ["setup", "background"], {k: v for k, v in r["setup"]["background"].items()
                                                                           if k != "background_z_offset_m"})),
    # item 2: the result
    ("2", "dice recomputed basic False, record True", lambda r: _break(r, ["ep", "outcome", "dice", "pieces_over_tenth"], 10)),
    ("2", "dice_basic omitted", lambda r: _break(r, ["ep", "outcome", "dice_basic"], delete=True)),
    ("2", "not held", lambda r: _break(r, ["ep", "outcome", "held"], False)),
    ("2", "held omitted", lambda r: _break(r, ["ep", "outcome", "held"], delete=True)),
    ("2", "knife-hand drift over V1", lambda r: _break(r, ["ep", "outcome", "mount_drift_max_mm"], 0.9)),
    ("2", "ik over limit", lambda r: _break(r, ["ep", "outcome", "ik_over_limit"], True)),
    ("2", "sim blown", lambda r: _break(r, ["ep", "outcome", "sim_blown"], True)),
    ("2", "runner commit differs", lambda r: _break(r, ["setup", "runner", "commit"], "e" * 40)),
    ("2", "runner commit omitted", lambda r: _break(r, ["setup", "runner"], delete=True)),
    ("2", "generator sha not a sha", lambda r: _break(r, ["setup", "runner", "generator_sha256"], "xyz")),
    ("2", "runner tree dirty", lambda r: _break(r, ["setup", "runner", "dirty"], True)),
    ("2", "runner dirty omitted", lambda r: _break(r, ["setup", "runner"], {k: v for k, v in r["setup"]["runner"].items()
                                                                          if k != "dirty"})),
    ("2", "runner dirty not a bool", lambda r: _break(r, ["setup", "runner", "dirty"], "no")),
    # item 3: the cameras (the frames are in the npz; break them there)
    ("3", "wrist frame black", lambda r: _npz(r, "images_wrist", lambda a: np.zeros_like(a))),
    ("3", "top frames saturated", lambda r: _npz(r, "images_top", lambda a: np.full_like(a, 255))),
    ("3", "top frames omitted", lambda r: _npz(r, "images_top", None)),
    # item 4: the new warnings (the log is changed, the reference is not)
    ("4", "new warning, not dispositioned", lambda r: _log(r, "[WARN] a brand new kind 7\n")),
]


def _npz(rec, key, fn):
    if fn is None:
        rec["npz"].pop(key)
    else:
        rec["npz"][key] = fn(rec["npz"][key])
    return rec


def _log(rec, extra):
    rec["log"] = rec["log"] + extra
    return rec


@pytest.mark.parametrize("group, name, breaker", BREAKS, ids=[b[1] for b in BREAKS])
def test_one_break_turns_only_its_item_away_from_pass(tmp_path, group, name, breaker):
    rec = breaker(_good(tmp_path))
    res = _judge(tmp_path, rec)
    assert res["groups"][group] != J.PASS, (name, res["groups"])
    assert _others_pass(res["groups"], group), (name, res["groups"])


def test_the_commit_row_reads_the_dirty_flag(tmp_path):
    dirty = _good(tmp_path / "d")
    dirty["setup"]["runner"]["dirty"] = True  # the commit matches, the tree did not
    assert {r["code"]: r["state"] for r in _judge(tmp_path / "d2", dirty)["rows"]}["2.6"] == J.FAIL
    clean = _good(tmp_path / "c")
    assert {r["code"]: r["state"] for r in _judge(tmp_path / "c2", clean)["rows"]}["2.6"] == J.PASS
    unknown = _good(tmp_path / "u")
    del unknown["setup"]["runner"]["dirty"]  # a record without the flag cannot show a clean tree
    assert {r["code"]: r["state"] for r in _judge(tmp_path / "u2", unknown)["rows"]}["2.6"] == J.NA


def test_a_new_warning_with_a_disposition_passes_and_an_affecting_one_fails(tmp_path):
    rec = _log(_good(tmp_path), "[WARN] a brand new kind 7\n")
    run, ref = _write(tmp_path, rec)
    kind = sorted(J.warning_kinds(run / "run.log") - J.warning_kinds(ref))[0]
    ok = J.judge_run(run, reference_log=ref, log=run / "run.log", dispositions={kind: {"disposition": "no_effect",
                                                                                       "reason": "a print in the viewer"}})[0]
    assert ok["groups"]["4"] == J.PASS
    bad = J.judge_run(run, reference_log=ref, log=run / "run.log", dispositions={kind: {"disposition": "affects",
                                                                                         "reason": "it changes a value"}})[0]
    assert bad["groups"]["4"] == J.FAIL


def test_the_existing_one_arm_record_shows_the_missing_dice_items():
    run = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/one_arm_elrobot/runs/main_seed0'))
    if not (run / "ep_00000.json").exists():
        pytest.skip("the one-arm run record is not on this machine")
    (res,) = J.judge_run(run, reference_log=run.parent / "main_seed0.log", log=run.parent / "main_seed0.log")
    states = {r["code"]: r["state"] for r in res["rows"]}
    assert states["2.1"] == J.NA  # the record has no dice block: 자료 없음, not PASS
    assert states["1.4"] == J.NA and states["1.5"] == J.NA and states["1.6"] == J.NA
    assert states["3.top"] == J.NA  # no top-camera frames in the npz
    assert res["verdict"] != J.PASS


def test_the_judge_is_deterministic(tmp_path):
    a = _judge(tmp_path, _good(tmp_path))
    b = _judge(tmp_path / "again", _good(tmp_path / "again"))
    assert [r["state"] for r in a["rows"]] == [r["state"] for r in b["rows"]]


def test_the_clipped_ticks_count_only_in_a_policy_run(tmp_path):
    dice = _good(tmp_path)
    dice["ep"]["outcome"]["limit_step_clipped_ticks"] = 3  # a dice smoke does not judge it
    assert _judge(tmp_path / "d", dice)["groups"]["2"] == J.PASS
    pol = _good(tmp_path / "p")
    pol["ep"]["mode"] = "policy"
    pol["ep"]["outcome"]["limit_step_clipped_ticks"] = 3
    assert _judge(tmp_path / "p2", pol)["groups"]["2"] == J.FAIL
    pol2 = _good(tmp_path / "q")
    pol2["ep"]["mode"] = "policy"
    del pol2["ep"]["outcome"]["limit_step_clipped_ticks"]
    assert _judge(tmp_path / "q2", pol2)["groups"]["2"] == J.NA  # policy, count not written: not PASS


@pytest.mark.parametrize("clipped, state", [(0, "PASS"), (1, "FAIL"), (None, "자료 없음")])
def test_an_elrobot_policy_episode_judges_its_joint_targets_clipped_ticks(tmp_path, clipped, state):
    """The ElRobot's joint policy has no step limit: 2.7 reads joint_clipped_ticks, and the Franka's key says nothing for it."""
    rec = _good(tmp_path)
    rec["ep"].update(mode="policy", robot="elrobot")
    rec["ep"]["outcome"]["limit_step_clipped_ticks"] = 0
    if clipped is not None:
        rec["ep"]["outcome"]["joint_clipped_ticks"] = clipped
    row = _row(_judge(tmp_path / "e", rec), "2.7")
    assert row["state"] == state and row["name"] == "joint targets clipped ticks", row


def test_the_frankas_policy_row_still_reads_the_step_limits(tmp_path):
    rec = _good(tmp_path)
    rec["ep"].update(mode="policy", robot="franka")
    rec["ep"]["outcome"].update(joint_clipped_ticks=5, limit_step_clipped_ticks=0)
    row = _row(_judge(tmp_path / "f", rec), "2.7")
    assert row["state"] == J.PASS and row["name"] == "limit step clipped ticks", row


def _mesh_record(tmp, hue):
    rec = _good(tmp)
    static = BG.background_static("kitchen_mesh", files=[], removed=BG.removed_objects({}, "kitchen_mesh"))
    draw = BG.draw_background(static, seed=0)
    draw["applied"] = {"lighting": True, "mesh_hue": hue, "plate": False}
    rec["ep"]["background"] = draw
    rec["setup"]["background"] = static
    return rec


def test_a_mesh_background_needs_its_hue_read_back(tmp_path):
    assert _judge(tmp_path / "ok", _mesh_record(tmp_path / "ok", True))["groups"]["1"] == J.PASS
    assert _judge(tmp_path / "no", _mesh_record(tmp_path / "no", False))["groups"]["1"] == J.FAIL


def _background_record(tmp, background_id, applied):
    rec = _good(tmp)
    static = BG.background_static(background_id, files=[], removed=BG.removed_objects({}, background_id))
    draw = BG.draw_background(static, seed=0)
    draw["applied"] = applied
    rec["ep"]["background"] = draw
    rec["setup"]["background"] = static
    return rec


def _row15(tmp, background_id, applied):
    return _row(_judge(tmp, _background_record(tmp, background_id, applied)), "1.5")


@pytest.mark.parametrize("background_id", ["mailbox", "droid1_norobot", "droid2", "droid2_0", "droid2_270"])
def test_a_replaced_background_needs_its_lighting_only_the_runner_draws_no_hue_for_it(tmp_path, background_id):
    """The runner draws the mesh hue for the 5c mesh only (background_apply.py, tests/test_bg_runner_placement.py): the plumbing run r4c
    (2026-12-02) read mesh_hue False on B, C and D, which is what the runner does, and the judge failed them for it."""
    assert BG.BACKGROUNDS[background_id].source == "replaced", "the premise"
    row = _row15(tmp_path / "ok", background_id, {"lighting": True, "mesh_hue": False, "plate": False})
    assert row["state"] == J.PASS and row["reason"] == "", row
    row = _row15(tmp_path / "hue", background_id, {"lighting": True, "mesh_hue": True, "plate": False})
    assert row["state"] == J.PASS, "a hue that was applied is not a fault either"


@pytest.mark.parametrize("background_id", ["mailbox", "kitchen_mesh", "kitchen_p1"])
def test_every_background_needs_its_lighting_read_back(tmp_path, background_id):
    row = _row15(tmp_path / "off", background_id, {"lighting": False, "mesh_hue": True, "plate": False})
    assert row["state"] == J.FAIL and row["reason"] == "not applied: ['lighting']", row
    row = _row15(tmp_path / "none", background_id, {"mesh_hue": True, "plate": False})
    assert row["state"] == J.NA and row["reason"] == "not read back: ['lighting']", row


def test_the_5c_mesh_needs_its_hue_and_names_it(tmp_path):
    row = _row15(tmp_path, "kitchen_mesh", {"lighting": True, "mesh_hue": False, "plate": False})
    assert row["state"] == J.FAIL and row["reason"] == "not applied: ['mesh_hue']", row
    assert row["rule"].startswith("lighting True; mesh_hue True on the 5c mesh"), row


def test_a_splat_background_does_not_need_a_hue_and_the_plate_is_only_reported(tmp_path):
    rec = _good(tmp_path)  # kitchen_p1 (splat): mesh_hue False, plate False
    res = _judge(tmp_path / "s", rec)
    assert res["groups"]["1"] == J.PASS
    row15 = [r for r in res["rows"] if r["code"] == "1.5"][0]
    assert row15["state"] == J.PASS


# ---- 2.1, 2.2 and the saturation rule: the cases the breaks above do not separate -------------------------------------------

def _row(res, code):
    (row,) = [r for r in res["rows"] if r["code"] == code]
    return row


@pytest.mark.parametrize("recorded", [False, True])
def test_the_basic_row_fails_when_the_record_disagrees_with_the_recomputed_verdict(tmp_path, recorded):
    """The dice block says basic; a record that says False must fail the row although the recomputed verdict passes."""
    rec = _good(tmp_path)
    rec["ep"]["outcome"]["dice_basic"] = recorded
    row = _row(_judge(tmp_path, rec), "2.1")
    assert row["value"] is True, "the premise: recomputed from the dice block, basic holds"
    if recorded:
        assert row["state"] == J.PASS and row["reason"] == ""
    else:
        assert row["state"] == J.FAIL and row["reason"] == "record says False, recomputed True"


def test_a_basic_that_fails_and_a_record_that_agrees_is_still_a_fail(tmp_path):
    rec = _good(tmp_path)
    rec["ep"]["outcome"]["dice"]["pieces_over_tenth"] = 10
    rec["ep"]["outcome"]["dice_basic"] = False
    row = _row(_judge(tmp_path, rec), "2.1")
    assert row["value"] is False and row["state"] == J.FAIL and row["reason"] == ""


@pytest.mark.parametrize("held, state", [(True, J.PASS), (False, J.FAIL), (np.True_, J.FAIL), ("True", J.FAIL), ("true", J.FAIL),
                                         (1, J.FAIL), (1.0, J.FAIL), (np.False_, J.FAIL)])
def test_only_the_bool_true_is_held(tmp_path, held, state):
    """The runner writes a Python bool (the next test), so a JSON record holds true or false. Anything else is not that record: a
    string is what json.dumps(default=str) makes of a numpy bool, and it is truthy even when it says False."""
    rec = _good(tmp_path)
    rec["ep"]["outcome"]["held"] = held
    (row,) = [r for r in J.item2(rec["setup"], rec["ep"], EXPECTED_COMMIT) if r["code"] == "2.2"]
    assert row["state"] == state, (held, row)


@pytest.mark.parametrize("mm, deg, want", [(0.1, 0.1, True), (0.9, 0.1, False), (0.1, 0.9, False)])
def test_the_runner_writes_held_as_a_python_bool_from_numpy_numbers_too(mm, deg, want):
    import elrobot_onearm as EO

    got = EO.held_outcome(np.float64(mm), np.float64(deg))
    assert type(got) is bool and got is want
    rows = [{"mount_drift_mm": np.float64(mm), "mount_drift_deg": np.float64(deg)}]
    assert EO.episode_held(rows) is want


def _frame(saturated_share=0.0, level=(255, 255, 255), seed=0):
    """A textured frame (not black, flat or occluded) with this share of its pixels set to ``level``."""
    f = np.random.default_rng(seed).integers(40, 200, (32, 32, 3), dtype=np.uint8)
    f.reshape(-1, 3)[: int(round(saturated_share * 32 * 32))] = level
    return f


@pytest.mark.parametrize("level, saturated", [((255, 255, 255), True), ((251, 251, 251), True), ((250, 250, 250), False),
                                              ((255, 90, 90), False), ((90, 255, 90), False), ((90, 90, 255), False),
                                              ((255, 255, 90), False), ((255, 255, 250), False)])
def test_a_pixel_is_saturated_only_when_all_three_channels_are_over_250(level, saturated):
    assert J.frame_flags(_frame(0.0)) == (False, False, False, False), "the premise: the textured frame is good"
    assert J.frame_flags(_frame(0.8, level)) == (False, False, False, saturated), level


def test_a_frame_with_one_channel_full_does_not_fail_the_camera_row(tmp_path):
    rec = _good(tmp_path)
    rec["npz"]["images_top"] = np.stack([_frame(0.8, (255, 90, 90), seed=k) for k in range(8)])
    assert _row(_judge(tmp_path, rec), "3.top")["state"] == J.PASS
    rec["npz"]["images_top"] = np.stack([_frame(0.8, seed=k) for k in range(8)])
    assert _row(_judge(tmp_path / "all", rec), "3.top")["state"] == J.FAIL
