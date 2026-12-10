# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The V1 report (scripts/elrobot/twoarm/t2_v1_report.py) on synthetic episodes (coder 1, 2026-11-15): the table's rows and order, the pair and
the references' hashes, the thin margins, the plane command, the record-only banner, the out-of-scope rows, the expected steps from the plan.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import t2_record as R  # noqa: E402
import t2_v1_judge as J  # noqa: E402
import t2_v1_report as RP  # noqa: E402
from t2_synthetic_run import N, synthetic  # noqa: E402

WINDOW = (37, 84)  # the synthetic run's R3b descent window, the force verdict's window
ITEM_ORDER = J.ITEM_ORDER


def _default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _episode(speed, **changes):
    run = synthetic(v_cut_m_s=speed, blade_min_z_mm=np.full(N, 0.5), small_piece_thickness_mm=5.0,
                    small_piece_pca_thickness_mm=5.0, block_height_mm=30.0, **changes)
    return R.build_episode_record(run)


def _write_episode(directory, ep, arrays):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "episode.json").write_text(json.dumps(ep, default=_default), encoding="utf-8")
    np.savez(directory / "episode.npz", **arrays)


def _reference(arrays, speed, plane=0.1223, scale=1.0):
    force = np.asarray(arrays["knife_force_meas_N"], dtype=float) * scale
    mags = np.linalg.norm(force, axis=1)
    first, last = WINDOW
    part = mags[first - 1:last]
    return {"speed_m_s": speed, "window_steps": [first, last], "window_max_step": first + int(np.argmax(part)),
            "window_max_N": float(part.max()), "force_N": force.tolist(), "plane_y_arg_m": plane}


def _expected(ep):
    return {key: ep["solver"][key] for key in ("knife", "config", "coupling", "plate")}


def _data(ep75, arr75, ep30, arr30, refs=None, steps=None):
    """The report data for two episodes, with references made from their own forces (ratio 1) unless given."""
    episodes = {0.075: {"ep": ep75, "arrays": arr75}, 0.03: {"ep": ep30, "arrays": arr30}}
    if refs is None:
        refs = {s: J.reference_from_result(_reference(a, s), s) for s, a in ((0.075, arr75), (0.03, arr30))}
    steps = steps or {0.075: N, 0.03: N}
    return RP.verdict_report(episodes, refs, _expected(ep75), steps)


@pytest.fixture
def good():
    ep75, arr75 = _episode(0.075)
    ep30, arr30 = _episode(0.03)
    return ep75, arr75, ep30, arr30


def test_the_table_has_the_26_items_in_order_for_each_speed_and_the_pair_passes(good):
    data = _data(*good)
    assert data["pair"]["verdict"] == J.PASS
    lines = RP.format_report(data)
    rows = [ln for ln in lines if ln.count(" | ") == 5 and ln.split(" | ")[0].strip() != "항목"]  # the two headers are not rows
    assert len(rows) == 52  # 26 items for each of the two speeds, the 0.075 m/s table first
    assert [r.split(" | ")[0].strip() for r in rows[:26]] == list(ITEM_ORDER)
    assert [r.split(" | ")[0].strip() for r in rows[26:]] == list(ITEM_ORDER)
    assert "[묶음 판정] PASS" in lines
    assert [row["item"] for row in data["episodes"]["0.075"]["items"]] == list(ITEM_ORDER)


def test_a_force_ten_times_the_reference_fails_the_pair_at_item_3(good):
    ep75, arr75, ep30, arr30 = good
    refs = {s: J.reference_from_result(_reference(a, s, scale=0.1), s) for s, a in ((0.075, arr75), (0.03, arr30))}
    data = _data(ep75, arr75, ep30, arr30, refs=refs)
    assert data["pair"]["verdict"] == J.FAIL and data["pair"]["item"] == "3" and data["pair"]["reason"] == J.R_RATIO


def test_a_missing_cut_plane_is_not_measured_and_the_pair_is_inconclusive(good):
    ep75, arr75, ep30, arr30 = good
    ep30 = dict(ep30)
    ep30.pop("cut_plane_solver_y_m")
    data = _data(ep75, arr75, ep30, arr30)
    assert data["episodes"]["0.03"]["items"][2]["reason"] == J.R_NOT_MEASURED or data["episodes"]["0.03"]["verdict"] == J.INCONCLUSIVE
    assert data["pair"]["verdict"] == J.INCONCLUSIVE


def test_a_reference_with_the_wrong_hash_is_an_error_not_a_verdict(tmp_path, good):
    ep75, arr75, ep30, arr30 = good
    _write_episode(tmp_path / "e75", ep75, arr75)
    _write_episode(tmp_path / "e30", ep30, arr30)
    ref = tmp_path / "ref75.json"
    ref.write_text(json.dumps(_reference(arr75, 0.075)), encoding="utf-8")
    sha = hashlib.sha256(ref.read_bytes()).hexdigest()
    with pytest.raises(J.ReferenceError):
        J.load_reference(ref, 0.075, "0" * 64)
    assert J.load_reference(ref, 0.075, sha)["speed_m_s"] == J.speed_key(0.075)


def test_the_thin_margins_are_the_eight_lines_in_order_with_the_planned_margins(good):
    data = _data(*good)
    rows = data["thin_margins"]
    assert [r["id"] for r in rows] == ["A3", "A10", "A4", "A7", "A8", "A5", "A6", "6c"]
    planned = {r["id"]: round(r["planned_margin"], 3) for r in rows}
    assert planned["A3"] == pytest.approx(0.063) and planned["A10"] == pytest.approx(0.196) and planned["6c"] == pytest.approx(0.236)
    assert planned["A6"] == pytest.approx(2.287) and planned["A5"] == pytest.approx(0.924)
    kinds = {r["id"]: r["kind"] for r in rows}
    assert kinds["A5"] == "판정" and kinds["6c"] == "판정" and kinds["A6"] == "기록 전용"


def test_a_line_without_a_v1_measurement_says_so_and_a_measured_value_gets_its_margin(good):
    data = _data(*good)
    rows = {r["id"]: r for r in data["thin_margins"]}
    assert rows["A4"]["measured"]["0.075"]["value"] is None and rows["A7"]["measured"]["0.03"]["value"] is None
    assert rows["A5"]["measured"]["0.075"]["margin"] == pytest.approx(10.5 - 10.0)  # the synthetic run's gap minimum
    assert rows["6c"]["measured"]["0.075"]["margin"] == pytest.approx(0.5)  # the collider is 0.5 mm below the plane


def test_a_measured_value_over_its_limit_is_marked_in_the_report(good):
    ep75, arr75, ep30, arr30 = good
    ep75 = dict(ep75, board=dict(ep75["board"], collider_above_plane_under_path_max_mm=0.2))  # over 0.0: the 6c margin is negative
    data = _data(ep75, arr75, ep30, arr30)
    lines = RP.format_report(data)
    six_c = [ln for ln in lines if ln.startswith("      0.075 m/s:") and "여유 -" in ln]
    assert any("!! 넘음 !!" in ln for ln in lines)
    assert six_c


def test_the_record_only_banner_comes_first_and_names_the_values_it_does_not_decide(good):
    lines = RP.format_report(_data(*good))
    assert lines[2].startswith("[판정에 안 쓰는 값]")
    assert any(ln.strip().startswith("board.highest_point_mm") for ln in lines[:20])


def test_the_finish_clock_is_a_record_only_line_and_a_dash_for_a_record_that_has_none(good):
    """finish_timing_s (the finish's own clock, written by t2_finish on coder 2's branch) is printed beside the record-only values, not in the
    verdict; a record without it (this tree's finish) prints a dash for that speed."""
    ep75, arr75, ep30, arr30 = good
    ep75 = {**ep75, "finish_timing_s": {"board_geometry": 1.5, "readings_and_record": 4.25}}
    lines = RP.format_report(_data(ep75, arr75, ep30, arr30))
    rows = [ln for ln in lines if ln.strip().startswith("finish_timing_s")]
    assert len(rows) == 1
    assert "'board_geometry': 1.5" in rows[0] and "0.03 m/s: -" in rows[0]


def test_the_live_6c_value_is_record_only_and_its_difference_from_the_judged_one_is_printed_beside_the_6c_margin(good):
    ep75, arr75, ep30, arr30 = good
    judged = ep75["board"]["collider_above_plane_under_path_max_mm"]
    ep75 = {**ep75, "board": {**ep75["board"], "collider_above_plane_under_live_path_max_mm": judged + 5.0}}
    lines = RP.format_report(_data(ep75, arr75, ep30, arr30))
    assert len([ln for ln in lines[:20] if ln.strip().startswith("board.collider_above_plane_under_live_path_max_mm")]) == 1
    diffs = [ln for ln in lines if ln.startswith("  6c 차")]
    assert len(diffs) == 1 and f"0.075 m/s: {5.0:.3f}" in diffs[0] and "0.03 m/s: -" in diffs[0]  # the 0.03 record has no live key


def test_a_missing_live_6c_value_prints_a_dash_and_does_not_change_the_judged_margin(good):
    ep75, arr75, ep30, arr30 = good
    lines = RP.format_report(_data(ep75, arr75, ep30, arr30))
    diffs = [ln for ln in lines if ln.startswith("  6c 차")]
    assert len(diffs) == 1 and diffs[0].endswith("0.075 m/s: -, 0.03 m/s: -")


def test_a_plane_mismatch_names_the_pending_reference_and_the_research2_command(good):
    ep75, arr75, ep30, arr30 = good
    refs = {0.075: J.reference_from_result(_reference(arr75, 0.075, plane=0.1224), 0.075),
            0.03: J.reference_from_result(_reference(arr30, 0.03), 0.03)}
    data = _data(ep75, arr75, ep30, arr30, refs=refs)
    assert data["planes"]["0.075"]["same"] is False and data["planes"]["0.03"]["same"] is True
    lines = RP.format_report(data)
    pending = [ln for ln in lines if "≠" in ln and "reference_plane_pending" in ln]
    assert pending and "0.1223" in pending[0] and "0.1224" in pending[0]
    command = [ln for ln in lines if "--plane-y" in ln]
    assert command and repr(0.1223) in command[0] and RP.RESEARCH2_SCRIPT_MD5 in "".join(lines)


def test_an_out_of_scope_fault_is_listed_and_does_not_decide(good):
    ep75, arr75, ep30, arr30 = good
    ep75, arr75 = _episode(0.075, vis_particle_min_step_mm=np.full(N, -1.0))  # the particle probe's fault: out of scope
    data = _data(ep75, arr75, ep30, arr30)
    lines = RP.format_report(data)
    assert any("visual_penetration (particle)" in ln and "FAIL" in ln for ln in lines)
    assert data["pair"]["verdict"] == J.PASS


def test_the_out_of_scope_banner_and_the_a8_note_say_the_mount_body_is_not_checked_at_run_time(good):
    """The coordinator's line: 5a, 5e and the camera guard leave out the camera mounts, the board and LED and the lens, and A8 (the left mount
    against the blade) has no run-time check in V1. The A8 line says its measured value is the arm shell's, without the mount body. It is text:
    the verdict is the same with or without it."""
    ep75, arr75, ep30, arr30 = good
    data = _data(ep75, arr75, ep30, arr30)
    lines = RP.format_report(data)
    banner = ("  범위 밖(런타임에 안 봄): 5a, 5e와 카메라 가드는 카메라 마운트, 보드 · LED, 렌즈를 포함하지 않는다. "
              "A8(왼 마운트 ↔ 칼날, 계획 여유 0.911 mm; 계획값 10.911 mm, 임계 10 mm)은 V1에서 런타임 검사가 없다.")
    assert banner in lines
    assert any("V1 런타임 대응 없음(마운트 몸체 미포함)" in ln for ln in lines if ln.startswith("      "))
    assert data["pair"]["verdict"] == J.PASS


def test_the_probe_timing_and_the_read_errors_are_printed(good):
    ep75, arr75, ep30, arr30 = good
    ep75 = dict(ep75, vis_particle_probe_median_ms=9.0, vis_particle_probe_max_ms=9.5, vis_particle_probe_steps=3)
    ep30 = dict(ep30, record_errors={"knife_mount_drift": {"first_error": "boom", "count": 1}})
    lines = RP.format_report(_data(ep75, arr75, ep30, arr30))
    assert any("vis_particle_probe_median_ms=9" in ln and "vis_particle_probe_steps=3" in ln for ln in lines)
    assert any("knife_mount_drift" in ln and "boom" in ln for ln in lines)


def test_the_expected_steps_are_the_plans_not_the_records(good):
    ep75, arr75, ep30, arr30 = good
    data = _data(ep75, arr75, ep30, arr30, steps={0.075: N + 1, 0.03: N})
    gap = {row["item"]: row for row in data["episodes"]["0.075"]["items"]}["5a"]
    assert gap["status"] == J.INCONCLUSIVE and gap["reason"] == J.R_STEPS_MISSING


def test_the_plan_steps_are_the_v1_rows_times_twelve_at_each_speed():
    assert RP.plan_steps(0.075) == 152 * 12
    assert RP.plan_steps(0.030) == 158 * 12


def test_the_report_main_exits_with_2_on_a_wrong_reference_hash(tmp_path, good):
    ep75, arr75, ep30, arr30 = good
    _write_episode(tmp_path / "e75", ep75, arr75)
    _write_episode(tmp_path / "e30", ep30, arr30)
    ref75 = tmp_path / "ref75.json"
    ref75.write_text(json.dumps(_reference(arr75, 0.075)), encoding="utf-8")
    ref30 = tmp_path / "ref30.json"
    ref30.write_text(json.dumps(_reference(arr30, 0.03)), encoding="utf-8")
    code = RP.main(["--episode-075", str(tmp_path / "e75"), "--episode-030", str(tmp_path / "e30"),
                    "--reference-075", str(ref75), "--sha256-075", "0" * 64,
                    "--reference-030", str(ref30), "--sha256-030", "0" * 64])
    assert code == 2


def _main_argv(tmp_path, ep75, arr75, ep30, arr30, plane75=0.1223):
    """The report's command line for two episodes and their references (made from their own forces, with correct hashes)."""
    _write_episode(tmp_path / "e75", ep75, arr75)
    _write_episode(tmp_path / "e30", ep30, arr30)
    ref75, ref30 = tmp_path / "ref75.json", tmp_path / "ref30.json"
    ref75.write_text(json.dumps(_reference(arr75, 0.075, plane=plane75)), encoding="utf-8")
    ref30.write_text(json.dumps(_reference(arr30, 0.03)), encoding="utf-8")
    return ["--episode-075", str(tmp_path / "e75"), "--episode-030", str(tmp_path / "e30"),
            "--reference-075", str(ref75), "--sha256-075", hashlib.sha256(ref75.read_bytes()).hexdigest(),
            "--reference-030", str(ref30), "--sha256-030", hashlib.sha256(ref30.read_bytes()).hexdigest()]


def test_the_plane_comparison_is_exact_a_1e9_difference_is_pending_in_the_report_and_the_judge(good):
    ep75, arr75, ep30, arr30 = good
    plane = 0.1223 + 1e-9
    refs = {0.075: J.reference_from_result(_reference(arr75, 0.075, plane=plane), 0.075),
            0.03: J.reference_from_result(_reference(arr30, 0.03), 0.03)}
    data = _data(ep75, arr75, ep30, arr30, refs=refs)
    assert data["planes"]["0.075"]["same"] is False
    row = {r["item"]: r for r in data["episodes"]["0.075"]["items"]}["3"]
    assert row["status"] == J.INCONCLUSIVE and row["reason"] == J.R_REFERENCE_PLANE_PENDING
    assert data["episodes"]["0.075"]["verdict"] == J.INCONCLUSIVE


def test_the_main_run_prints_each_speeds_expected_steps_from_the_plan(tmp_path, capsys, good):
    code = RP.main(_main_argv(tmp_path, *good))
    out = capsys.readouterr().out
    assert code == 0
    assert RP.plan_steps(0.075) != RP.plan_steps(0.03)
    section75 = out.split("[에피소드 0.075 m/s]")[1].split("[에피소드 0.03 m/s]")[0]
    section30 = out.split("[에피소드 0.03 m/s]")[1]
    assert f"예상 스텝 {RP.plan_steps(0.075)} " in section75
    assert f"예상 스텝 {RP.plan_steps(0.03)} " in section30


def test_the_speeds_are_printed_0075_first_then_0030_and_the_order_is_fixed():
    assert RP.SPEEDS == (0.075, 0.03)


def test_the_report_prints_the_0075_episode_before_the_0030_one(tmp_path, capsys, good):
    RP.main(_main_argv(tmp_path, *good))
    out = capsys.readouterr().out
    assert out.index("[에피소드 0.075 m/s]") < out.index("[에피소드 0.03 m/s]")


def test_a_value_exactly_at_the_threshold_passes_and_is_not_marked_over():
    ep75, arr75 = _episode(0.075, two_arm_gap_step_mm=np.full(N, 10.0))
    ep30, arr30 = _episode(0.03)
    data = _data(ep75, arr75, ep30, arr30)
    assert {r["item"]: r for r in data["episodes"]["0.075"]["items"]}["5a"]["status"] == J.PASS
    lines = RP.format_report(data)
    a5 = [ln for ln in lines if "두 팔 간격 최솟값" in ln and ln.strip().startswith("0.075 m/s:")]
    assert a5 and "여유 0.000" in a5[0] and "!! 넘음 !!" not in a5[0]


def test_a_superset_minimum_below_its_limit_is_printed_as_another_quantity_not_as_over(good):
    ep75, arr75, ep30, arr30 = good
    ep75 = dict(ep75, visual_penetration=dict(ep75["visual_penetration"], particle_min_mm=-1.0))
    lines = RP.format_report(_data(ep75, arr75, ep30, arr30))
    other = [ln for ln in lines if "다른 양" in ln and "모든 부품의 최솟값" in ln]
    assert other and "임계와 비교하지 않음" in other[0]
    assert not any("다른 양" in ln and "!! 넘음 !!" in ln for ln in lines)


def test_a_record_without_its_cut_speed_stops_with_a_message(tmp_path, capsys, good):
    ep75, arr75, ep30, arr30 = good
    ep75 = dict(ep75)
    ep75.pop("v_cut_m_s")
    code = RP.main(_main_argv(tmp_path, ep75, arr75, ep30, arr30))
    assert code == 2 and "v_cut_m_s" in capsys.readouterr().err


def test_the_build_always_writes_the_cut_speed(good):
    ep75, _arr75, ep30, _arr30 = good
    assert ep75["v_cut_m_s"] == pytest.approx(0.075) and ep30["v_cut_m_s"] == pytest.approx(0.03)
