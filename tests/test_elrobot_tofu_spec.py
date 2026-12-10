# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the tofu episodes' specification (scripts/elrobot/twoarm/tofu_spec.py, coder 2, 2026-11-14). The layout values come
from from_layout(), read from a synthetic layout here, and from the file on disk when TOFU_LAYOUT_JSON is set."""

import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "tofu_spec", Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm" / "tofu_spec.py")
ts = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ts)

OVERPRESS_MSG = "overpress_m is None: the press depth is F_target / K, from K measured in the first episode"
SHA = "c2e367c02d0b82e68bda65048378aa33d01e729d3e5349b50519da97b7ab8913"


def layout(press_offset=(-0.030, -0.0307), centre=(0.025, 0.14816), width=91.8):
    """A synthetic layout with the fields from_layout() reads, as research 1's file has them."""
    return {"tofu": {"centre_world_m": [centre[0], centre[1], -0.045], "yaw_deg": 0.0},
            "spec_values_for_tofu_spec": {"placement_centre_xy_m": list(centre), "asset_yaw_deg": 90.0,
                                          "press_point_xy_offset_from_centre_m": list(press_offset),
                                          "section_width_mm": width}}


def test_the_box_is_the_p3_tofu_and_only_the_press_depth_is_open():
    assert ts.SPEC["size_m"][0] == pytest.approx(0.0963153, rel=1e-6)
    assert ts.check_spec() == [OVERPRESS_MSG]


def test_the_force_range_is_research2s_final_value_with_its_target_and_source():
    p = ts.SPEC["press"]
    assert p["force_range_N"] == [0.2, 0.5]
    assert p["force_target_N"] == pytest.approx(0.35)
    assert "0.88–1.05" in p["force_source"]


def test_the_static_spec_writes_no_layout_value():
    assert not any(key in ts.SPEC for key in ts.DERIVED_KEYS)
    assert "point_xy_offset_from_centre_m" not in ts.SPEC["press"]


def test_from_layout_takes_the_layout_values_and_the_file_hash():
    spec = ts.from_layout(layout(), SHA)
    assert spec["placement"]["centre_xy_m"] == pytest.approx([0.025, 0.14816])
    assert spec["placement"]["asset_yaw_deg"] == pytest.approx(90.0)
    assert spec["press"]["point_xy_offset_from_centre_m"] == pytest.approx([-0.030, -0.0307])
    assert spec["section_width_mm"] == pytest.approx(91.8)
    assert spec["layout_sha256"] == SHA
    assert ts.check_derived(spec) == []


def test_a_moved_layout_moves_the_spec_and_the_static_part_is_unchanged():
    moved = ts.from_layout(layout(press_offset=(-0.028, -0.0307)), SHA)
    assert moved["press"]["point_xy_offset_from_centre_m"] == pytest.approx([-0.028, -0.0307])
    assert ts.SPEC["press"].get("point_xy_offset_from_centre_m") is None  # the static block is not touched


def test_from_layout_does_not_change_the_static_spec():
    before = copy.deepcopy(ts.SPEC)
    ts.from_layout(layout(), SHA)
    assert ts.SPEC == before


def test_a_spec_without_the_layout_is_refused_by_check_derived():
    problems = ts.check_derived(ts.SPEC)
    assert any("placement" in p for p in problems) and any("layout_sha256" in p for p in problems)
    assert any("press point offset" in p for p in problems)


def test_an_episode_draws_its_threshold_from_its_seed_and_the_layout_width():
    spec = ts.from_layout(layout(), SHA)
    e1, e2 = ts.episode_spec(3, spec), ts.episode_spec(3, spec)
    assert e1["force_per_mm_n"] == e2["force_per_mm_n"]
    assert 0.079 <= e1["force_per_mm_n"] <= 0.144
    assert e1["threshold_range_N"][0] == pytest.approx(0.079 * 91.8)
    assert e1["threshold_range_N"][1] == pytest.approx(0.144 * 91.8)


def test_with_a_force_range_target_and_depth_the_spec_passes_the_checks():
    spec = dict(ts.SPEC)
    spec["press"] = dict(ts.SPEC["press"], force_range_N=[2.0, 6.0], force_target_N=3.0, overpress_m=0.0005)
    assert ts.check_spec(spec) == []
    bad = dict(ts.SPEC, mass_kg=0.3)
    assert any("density" in p for p in ts.check_spec(bad))


def test_a_target_outside_the_force_range_is_refused():
    spec = dict(ts.SPEC)
    spec["press"] = dict(ts.SPEC["press"], force_target_N=0.6, overpress_m=0.0005)
    assert any("target" in p for p in ts.check_spec(spec))


def test_a_missing_force_range_is_refused():
    spec = dict(ts.SPEC)
    spec["press"] = dict(ts.SPEC["press"], force_range_N=None, overpress_m=0.0005)
    assert ts.check_spec(spec) == ["the press force range is None"]


def test_the_spec_agrees_with_the_layout_file_when_given():
    path = os.environ.get("TOFU_LAYOUT_JSON")
    if not path:
        pytest.skip("set TOFU_LAYOUT_JSON to read the spec's layout values from the file on disk")
    raw = Path(path).read_bytes()
    spec = ts.from_layout(json.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest())
    assert ts.check_derived(spec) == []
    sv = json.loads(raw.decode("utf-8"))["spec_values_for_tofu_spec"]
    assert spec["press"]["point_xy_offset_from_centre_m"] == pytest.approx(sv["press_point_xy_offset_from_centre_m"])
