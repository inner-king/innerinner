# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the T1 randomisation draws (scripts/elrobot/twoarm/tofu_random.py, coder 2, 2026-11-14; C4, design section 4 and 5.0, and the
code lead's C4a review and the 'definition B' bands of 2026-11-14). Every band is a [lo, hi] interval read from the layout: slice_t_mm (whose
ends must be complete slices, the interpolation's ends), press_d_mm, press_lateral_mm, du_mm, dv_mm and yaw_deg. Over 2000 seeds every draw lies
in the bands of the real layout file (the test code names no band), and the draws reach both ends of each band; a narrower layout narrows the
draws; a band whose end lacks poses, starts between slices, is not an interval, or is missing is refused. The real-layout tests run when the
layout file is on this machine."""

import json, os
import sys
from pathlib import Path

import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import press_checks as pc  # noqa: E402
import tofu_layout  # noqa: E402
import tofu_random as tr  # noqa: E402

LAYOUT_FILE = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu/layout/layout_tofu.json'))
needs_layout = pytest.mark.skipif(not LAYOUT_FILE.exists(), reason="research 1's layout_tofu.json is not on this machine")
N_SEEDS = 2000
STEPS = tofu_layout.POSE_STEPS
INTERVALS = ("slice_t_mm", "press_d_mm", "press_lateral_mm", "du_mm", "dv_mm", "yaw_deg")


def _synthetic_layout(validated, slices=(22, 26, 30), drop=()):
    """A layout with the five poses of each slice, less the (slice, step) pairs in drop, and the given validated bands. The joints are
    placeholders: the draws read only the bands and the complete slices, and this layout is a frame for them."""
    poses = [{"step": s, "slice_thickness_mm": t, "q_right": [0.0] * 7} for t in slices for s in STEPS if (t, s) not in drop]
    return {"right_poses": poses, "randomisation": {"validated_bands": validated}}


WIDE = {"slice_t_mm": [22, 30], "press_d_mm": [15, 20], "press_lateral_mm": [-37, -23], "du_mm": [-7, 7], "dv_mm": [-10, 10],
        "yaw_deg": [-10, 10]}


def _outside(draws, bands):
    """The draws that lie outside the bands (an empty list when every draw is inside)."""
    def inside(d):
        return (bands["slice_t_mm"][0] <= d["slice_mm"] <= bands["slice_t_mm"][1]
                and bands["yaw_deg"][0] <= d["yaw_deg"] <= bands["yaw_deg"][1]
                and bands["du_mm"][0] <= d["place_axis_mm"] <= bands["du_mm"][1]
                and bands["dv_mm"][0] <= d["place_normal_mm"] <= bands["dv_mm"][1]
                and bands["press_d_mm"][0] <= d["press_d_mm"] <= bands["press_d_mm"][1]
                and bands["press_lateral_mm"][0] <= d["press_lateral_mm"] <= bands["press_lateral_mm"][1]
                and pc.FORCE_PER_MM_RANGE[0] <= d["force_per_mm_n"] <= pc.FORCE_PER_MM_RANGE[1])
    return [d for d in draws if not inside(d)]


def _reaches_both_ends(values, lo, hi):
    """Whether the draws come within a fifth of the band's width of both of its ends."""
    band = hi - lo
    return min(values) < lo + 0.2 * band and max(values) > hi - 0.2 * band


@needs_layout
def test_every_draw_over_2000_seeds_lies_in_the_real_layouts_bands():
    lay, _ = tofu_layout.load_layout(LAYOUT_FILE)
    bands = tr.bands_from_layout(lay)
    draws = [tr.draw_episode(s, bands) for s in range(N_SEEDS)]
    assert _outside(draws, bands) == []


@needs_layout
def test_the_real_layouts_draws_reach_both_ends_of_every_band():
    lay, _ = tofu_layout.load_layout(LAYOUT_FILE)
    bands = tr.bands_from_layout(lay)
    draws = [tr.draw_episode(s, bands) for s in range(N_SEEDS)]
    file_bands = lay["randomisation"]["validated_bands"]
    assert bands["slice_t_mm"] == [float(file_bands["slice_t_mm"][0]), float(file_bands["slice_t_mm"][1])]  # the file's slice band
    for key, field in (("slice_t_mm", "slice_mm"), ("yaw_deg", "yaw_deg"), ("du_mm", "place_axis_mm"), ("dv_mm", "place_normal_mm"),
                       ("press_d_mm", "press_d_mm"), ("press_lateral_mm", "press_lateral_mm")):
        lo, hi = bands[key]
        assert _reaches_both_ends([d[field] for d in draws], lo, hi), key


def test_the_slice_is_continuous_between_the_ends():
    bands = tr.bands_from_layout(_synthetic_layout(WIDE))
    draws = [tr.draw_episode(s, bands) for s in range(300)]
    assert any(d["slice_mm"] != int(d["slice_mm"]) for d in draws)  # whole millimetres are not forced
    assert _reaches_both_ends([d["slice_mm"] for d in draws], *bands["slice_t_mm"])


def test_a_band_that_ends_at_other_complete_slices_narrows_the_draws():
    narrow = {**WIDE, "slice_t_mm": [22, 26], "press_d_mm": [16, 17], "press_lateral_mm": [-30, -28], "dv_mm": [-4, 4], "yaw_deg": [-3, 3]}
    bands = tr.bands_from_layout(_synthetic_layout(narrow))
    assert bands["slice_t_mm"] == [22.0, 26.0]
    draws = [tr.draw_episode(s, bands) for s in range(2000)]
    assert _outside(draws, bands) == []
    assert max(d["press_d_mm"] for d in draws) - min(d["press_d_mm"] for d in draws) > 0.5  # the spread of the narrow band (1 mm wide)
    assert max(abs(d["yaw_deg"]) for d in draws) <= 3.0 and max(abs(d["place_normal_mm"]) for d in draws) <= 4.0


def test_the_bands_are_the_layouts_intervals_and_the_json_record_holds_them_as_they_were_used():
    bands = tr.bands_from_layout(_synthetic_layout(WIDE))
    assert bands["press_lateral_mm"] == [-37.0, -23.0] and bands["press_d_mm"] == [15.0, 20.0]
    assert bands["du_mm"] == [-7.0, 7.0] and bands["dv_mm"] == [-10.0, 10.0] and bands["yaw_deg"] == [-10.0, 10.0]
    assert bands["slice_t_mm"] == [22.0, 30.0] and bands["pose_slices_mm"] == [22.0, 26.0, 30.0]
    assert "position_mm" not in bands and "DU_MM" not in vars(tr)  # the old half-widths are gone
    assert json.loads(json.dumps(bands)) == bands


def test_an_asymmetric_interval_is_drawn_inside_itself():
    skew = {**WIDE, "du_mm": [-2.0, 6.0], "dv_mm": [-1.0, 9.0]}
    bands = tr.bands_from_layout(_synthetic_layout(skew))
    draws = [tr.draw_episode(s, bands) for s in range(2000)]
    assert _outside(draws, bands) == []
    assert min(d["place_axis_mm"] for d in draws) < -1.5 and max(d["place_axis_mm"] for d in draws) > 5.5


def test_a_seed_draws_the_same_episode_again_and_different_seeds_differ():
    bands = tr.bands_from_layout(_synthetic_layout(WIDE))
    assert tr.draw_episode(7, bands) == tr.draw_episode(7, bands)
    assert tr.draw_episode(7, bands) != tr.draw_episode(8, bands)


def test_the_force_per_millimetre_is_press_checks_draw_for_the_seed():
    bands = tr.bands_from_layout(_synthetic_layout(WIDE))
    assert tr.draw_episode(3, bands)["force_per_mm_n"] == pc.draw_force_per_mm(3)


def test_a_layout_without_its_validated_bands_is_refused():
    with pytest.raises(tofu_layout.LayoutError, match="validated_bands"):
        tr.bands_from_layout({"right_poses": []})


def test_a_slice_band_whose_end_lacks_one_of_its_five_poses_is_refused():
    layout = _synthetic_layout(WIDE, drop={(30, "h0")})  # the top end misses a pose: it cannot be an interpolation end
    with pytest.raises(tofu_layout.LayoutError):
        tr.bands_from_layout(layout)


def test_a_slice_band_that_starts_between_two_slices_is_refused():
    with pytest.raises(tofu_layout.LayoutError, match="does not end"):
        tr.bands_from_layout(_synthetic_layout({**WIDE, "slice_t_mm": [24, 30]}))


def test_a_band_with_fewer_than_two_complete_slices_inside_it_is_refused():
    with pytest.raises(tofu_layout.LayoutError, match="fewer than two"):
        tr.bands_from_layout(_synthetic_layout({**WIDE, "slice_t_mm": [24, 28]}))


@pytest.mark.parametrize("key", ["press_lateral_mm", "du_mm", "dv_mm", "yaw_deg"])
def test_a_band_that_is_not_an_interval_is_refused(key):
    with pytest.raises(tofu_layout.LayoutError, match=key):
        tr.bands_from_layout(_synthetic_layout({**WIDE, key: [7.0, -7.0]}))  # reversed: lo must be below hi
