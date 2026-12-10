# SPDX-License-Identifier: Apache-2.0
"""The T2 layout values (scripts/elrobot/twoarm/t2_layout.py) on the pinned kitchen layout of this batch.

The stale T1 values are read here, directly from the JSON, only to compare them with the derived ones; the runner never reads
them. The derivation itself is run on a copy whose stale keys raise when read.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import t2_layout as L  # noqa: E402

needs_layout = pytest.mark.skipif(not L.LAYOUT.exists(), reason="the kitchen layout is not on this machine")


class _Forbidden(dict):
    """A stale-key holder: any read of it fails the test."""

    def __getitem__(self, key):
        raise AssertionError(f"the T2 runner read a stale T1 value: {key!r}")

    def get(self, key, default=None):
        raise AssertionError(f"the T2 runner read a stale T1 value: {key!r}")


@needs_layout
def test_the_real_layout_and_the_two_arm_check_match_their_pins():
    _, got = L.load_pinned_layout()
    assert got == L.LAYOUT_SHA256
    assert L.two_arm_clearance()["sha256"] == L.TWO_ARM_BOTH_SHA256


def test_a_layout_with_another_sha256_stops_the_run(tmp_path):
    f = tmp_path / "layout.json"
    f.write_text("{}")
    with pytest.raises(L.T2LayoutError):
        L.load_pinned_layout(f, sha256="0" * 64)


@needs_layout
def test_the_derived_spec_equals_the_stale_t1_values_of_this_batch_for_the_three_values_it_carries():
    import json
    layout, _ = L.load_pinned_layout()
    spec = L.derive_spec(layout)
    stale = json.loads(json.dumps(layout["spec_values_for_tofu_spec"]))  # the test may read it: the runner does not
    assert spec["placement_centre_xy_m"] == pytest.approx(stale["placement_centre_xy_m"], abs=1e-9)
    assert spec["press_point_xy_offset_from_centre_m"] == pytest.approx(stale["press_point_xy_offset_from_centre_m"], abs=1e-9)
    assert spec["section_width_mm"] == pytest.approx(stale["section_width_mm"], abs=1e-9)
    assert spec["asset_yaw_deg"] == pytest.approx(stale["asset_yaw_deg"], abs=1e-9)
    assert "overpress_m_for_force_N" not in spec


@needs_layout
def test_the_derivation_reads_no_stale_key():
    layout, _ = L.load_pinned_layout()
    guarded = dict(layout)
    for key in ("clearance", "spec_values_for_tofu_spec"):
        guarded[key] = _Forbidden(layout[key])
    spec = L.derive_spec(guarded)  # would raise if any stale key were read
    assert spec["placement_centre_xy_m"] == pytest.approx(layout["tofu"]["centre_world_m"][:2], abs=1e-12)


def test_an_asset_text_without_the_turn_stops_the_derivation():
    layout = {"tofu": {"centre_world_m": [0.0, 0.0, 0.0], "section_width_for_the_rule_mm": 91.8, "asset": "tofu_box.usda"},
              "left_press": {"press_point_world_m": [0.0, 0.0, 0.0]}}
    with pytest.raises(L.T2LayoutError):
        L.derive_spec(layout)


@needs_layout
def test_the_two_arm_clearance_is_the_merged_minimum_of_the_pinned_check():
    rec = L.two_arm_clearance()
    assert rec["two_arm_min_pose_mm"] == rec["two_arm_min_path_mm"] == rec["merged_min_mm"] == pytest.approx(10.924, abs=1e-9)


def test_a_two_arm_check_with_another_sha256_stops_the_run(tmp_path):
    f = tmp_path / "two_arm_both.json"
    f.write_text('{"summary": {"top": {"merged_min_mm": 99.0}}}')
    with pytest.raises(L.T2LayoutError):
        L.two_arm_clearance(f, sha256="0" * 64)


@needs_layout
def test_the_order_rule_states_the_allowed_order_and_its_numbers_are_not_read():
    layout, _ = L.load_pinned_layout()
    assert L.order_rule_allows_press_first(layout) is True
    # a layout whose order_rule does not state the order stops the runner
    assert L.ORDER_ALLOWED in layout["order_rule"]
    with pytest.raises(L.T2LayoutError):
        L.order_rule_allows_press_first({"order_rule": "allowed: anything"})


@needs_layout
def test_the_plan_press_legs_have_the_right_arm_at_zero_and_the_right_arm_moves_after_them():
    rec = L.plan_order_check()
    assert rec["ok"] and rec["variants"] == 194 and rec["press_rows"] > 0


def _plan_file(tmp_path, rows, names):
    import hashlib
    plan = [{"corner": 0, "set": "x", "args": [], "variants": {"top": {"rows": rows, "names": names}}}]
    f = tmp_path / "plan.json"
    f.write_text(json.dumps(plan))
    return f, hashlib.sha256(f.read_bytes()).hexdigest()


def test_the_right_arm_moving_in_a_press_leg_stops_with_that_message(tmp_path):
    rows = [[0.0] * 16 for _ in range(4)]
    rows[1][10] = 0.1  # the right arm moves in the press leg P1 (row 1)
    f, sha = _plan_file(tmp_path, rows, ["S0", "P1", "P1", "R1"])
    with pytest.raises(L.T2LayoutError, match="moves in a press leg"):
        L.plan_order_check(f, sha256=sha)


def test_the_right_arm_moving_before_the_last_press_row_with_the_press_legs_still_stops_with_that_message(tmp_path):
    rows = [[0.0] * 16 for _ in range(4)]
    rows[0][10] = 0.1  # the right arm moves at row 0, an S0 row, before the press leg's last row (row 2)
    f, sha = _plan_file(tmp_path, rows, ["S0", "P1", "P1", "R1"])
    with pytest.raises(L.T2LayoutError, match="before the last press row"):
        L.plan_order_check(f, sha256=sha)


@needs_layout
def test_a_blade_normal_outside_the_yaw_band_stops_the_check():
    layout, _ = L.load_pinned_layout()
    guarded = L.forbid_stale(layout)
    line = guarded["knife"]["cut_lines_world"][0]
    z = line["endpoints_on_board_m"][0][2]
    line["endpoints_on_board_m"] = [[0.0, 0.0, z], [0.0, -1.0, z]]  # the blade normal along x: perpendicular to the long side
    with pytest.raises(L.T2LayoutError, match="differ by up to"):
        L.check_t2(guarded, {"two_arm_min_pose_mm": 10.924, "two_arm_min_path_mm": 10.924})


@needs_layout
def test_empty_right_poses_stop_the_check():
    layout, _ = L.load_pinned_layout()
    guarded = L.forbid_stale(layout)
    guarded["right_poses"] = []
    with pytest.raises(L.T2LayoutError, match="right_poses is empty"):
        L.check_t2(guarded, {"two_arm_min_pose_mm": 10.924, "two_arm_min_path_mm": 10.924})


@needs_layout
def test_the_two_arm_evidence_records_the_press_legs_with_the_source_sha():
    rec = L.two_arm_evidence()
    assert rec["sha256"] == L.TWO_ARM_BOTH_SHA256 and rec["evidence_only"] is True
    assert rec["press_legs_merged_min_mm"]["P1"] == pytest.approx(46.22, abs=1e-9)
    assert set(rec["press_legs_merged_min_mm"]) == {"P1", "P2a", "P2s", "P2b", "P4"}


@needs_layout
def test_every_stale_key_refuses_a_read_in_the_loaded_layout():
    loaded = L.load_t2_layout()
    for path in loaded["forbidden_stale_keys"]:
        parts = path.split(".")
        node = loaded["layout"]
        for part in parts[:-1]:
            node = node[part]
        with pytest.raises(L.StaleKeyRead):
            node[parts[-1]]["any"]  # reading inside the stale value must fail, whatever its type
    assert "clearance" in loaded["forbidden_stale_keys"] and "spec_values_for_tofu_spec" in loaded["forbidden_stale_keys"]


def test_a_stale_list_that_names_a_missing_key_stops_the_load():
    layout = {"t2_candidate": {"stale_t1_keys": ["clearance"]}, "tofu": {}}
    with pytest.raises(L.T2LayoutError):
        L.forbid_stale(layout)


@needs_layout
def test_the_check_refuses_a_two_arm_minimum_under_ten_millimetres():
    layout, _ = L.load_pinned_layout()
    guarded = L.forbid_stale(layout)
    with pytest.raises(L.T2LayoutError):
        L.check_t2(guarded, {"two_arm_min_pose_mm": 9.0, "two_arm_min_path_mm": 11.0})


@needs_layout
def test_the_check_refuses_an_order_rule_without_the_allowed_order():
    layout, _ = L.load_pinned_layout()
    guarded = L.forbid_stale(layout)
    guarded["order_rule"] = "allowed: the right arm presses first"
    with pytest.raises(L.T2LayoutError):
        L.check_t2(guarded, {"two_arm_min_pose_mm": 10.924, "two_arm_min_path_mm": 10.924})


@needs_layout
def test_the_check_refuses_a_tofu_yaw_outside_its_validated_band():
    layout, _ = L.load_pinned_layout()
    guarded = L.forbid_stale(layout)
    guarded["tofu"]["yaw_deg"] = 999.0
    with pytest.raises(L.T2LayoutError):
        L.check_t2(guarded, {"two_arm_min_pose_mm": 10.924, "two_arm_min_path_mm": 10.924})


@needs_layout
def test_the_t2_misalignment_equals_the_t1_value_on_this_layout():
    import tofu_layout as TL
    layout, _ = L.load_pinned_layout()
    guarded = L.forbid_stale(layout)
    band = TL.band_interval(layout["randomisation"]["validated_bands"], "yaw_deg")
    t1 = TL.worst_misalignment_deg(layout, band)  # T1 reads the stale yaw, which is 90.0 here (the test may read it)
    asset = L.derive_spec(guarded)["asset_yaw_deg"]
    t2 = max(L._misalignment_t2(guarded, s, asset) for s in (band[0], 0.0, band[1]))
    assert t2 == pytest.approx(t1, abs=1e-9)


# ---- the plan's rows of one corner (t2_layout.load_plan_rows)

@needs_layout
def test_the_plan_rows_of_corner_0_and_96_have_the_planned_shape_in_both_variants():
    for corner in (0, 96):
        for variant in ("top", "bound"):
            rows, names = L.load_plan_rows(corner, variant)
            assert rows.shape == (158, 16) and len(names) == 158, (corner, variant)
            assert names[0] == "S0" and names[-1] == "L5" and "R3b" in names
            assert names.index("R3b") < names.index("L5")


@needs_layout
def test_the_bound_variant_is_its_own_rows_not_the_top_ones():
    import json as _json
    top, _ = L.load_plan_rows(0, "top")
    bound, _ = L.load_plan_rows(0, "bound")
    raw = _json.loads(L.PLAN_BOTH.read_text())[0]["variants"]["bound"]
    assert np.array_equal(bound, np.asarray(raw["rows"], dtype=float))
    assert not np.array_equal(top, bound)  # the two variants differ in the plan


@needs_layout
def test_the_plan_rows_follow_the_pinned_plan_file():
    import json as _json
    rows, names = L.load_plan_rows(0, "top")
    raw = _json.loads(L.PLAN_BOTH.read_text())[0]["variants"]["top"]
    assert np.array_equal(rows, np.asarray(raw["rows"], dtype=float)) and names == list(raw["names"])


def _plan_file_of(tmp_path, corners=97, rows_shape=(4, 16), names=None):
    import json as _json
    import hashlib as _hl
    rows = [[0.0] * rows_shape[1] for _ in range(rows_shape[0])]
    nm = names if names is not None else ["S0"] * rows_shape[0]
    plan = [{"corner": k, "variants": {"top": {"rows": rows, "names": nm}, "bound": {"rows": rows, "names": nm}}} for k in range(corners)]
    f = tmp_path / "plan.json"
    f.write_text(_json.dumps(plan))
    return f, _hl.sha256(f.read_bytes()).hexdigest()


def test_the_plan_rows_refuse_another_file_and_a_bad_index_or_variant(tmp_path):
    f, sha = _plan_file_of(tmp_path)
    rows, names = L.load_plan_rows(0, "top", plan_path=f, sha256=sha)
    assert rows.shape == (4, 16) and names == ["S0"] * 4
    with pytest.raises(L.T2LayoutError):
        L.load_plan_rows(0, "top", plan_path=f, sha256="0" * 64)
    with pytest.raises(L.T2LayoutError):
        L.load_plan_rows(97, "top", plan_path=f, sha256=sha)
    with pytest.raises(L.T2LayoutError):
        L.load_plan_rows(-1, "top", plan_path=f, sha256=sha)
    with pytest.raises(L.T2LayoutError):
        L.load_plan_rows(0, "middle", plan_path=f, sha256=sha)


def test_the_plan_rows_refuse_the_wrong_corner_count_width_and_name_count(tmp_path):
    f, sha = _plan_file_of(tmp_path, corners=96)
    with pytest.raises(L.T2LayoutError, match="96 corners"):
        L.load_plan_rows(0, "top", plan_path=f, sha256=sha)
    f, sha = _plan_file_of(tmp_path, rows_shape=(4, 15))
    with pytest.raises(L.T2LayoutError, match=r"not \(T, 16\)"):
        L.load_plan_rows(0, "top", plan_path=f, sha256=sha)
    f, sha = _plan_file_of(tmp_path, rows_shape=(4, 16), names=["S0", "S0"])
    with pytest.raises(L.T2LayoutError, match="names"):
        L.load_plan_rows(0, "top", plan_path=f, sha256=sha)
