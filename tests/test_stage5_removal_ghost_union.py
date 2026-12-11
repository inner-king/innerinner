# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Removal ghosts that straddle several removed regions (removal_ghosts.find_union_ghosts, ghost_union_mode).

The C1 unit checks of the pre-registered criteria document (md5 4a281fcd), fixed before the code:
(a) a mask the union of three regions holds whole, each region under the threshold: a ghost with ``on``, not with ``off``;
(b) the single-region tests (test_stage5_removal_ghosts.py) unchanged; (c) a mask 6 % or more outside the union is not a
ghost; (d) ``record`` finds it but leaves the ghosts and the skip records exactly what ``off`` gives.
"""

import json
import math

import numpy as np
import pytest

from simfoundry.pipeline.removal_ghosts import (
    GHOST_SKIP_REASON,
    RemovedRegion,
    find_ghost_origin,
    find_union_ghosts,
    find_union_origin,
    ghost_record_extra,
    ghosts_for_mode,
    grow_region,
    mask_coverage,
)

PROMPT_ORDER = ["mask", "outline", "bbox"]
THRESHOLD = 0.95  # s5_scene.duplicate_mask_intersect_area_threshold
H, W = 120, 200


def _box(y0, y1, x0, x1):
    mask = np.zeros((H, W), dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask


def _removed(iteration, mask, origin_iter=None, tried=("mask",)):
    return RemovedRegion(iteration=iteration, origin_iter=iteration if origin_iter is None else origin_iter,
                         region=grow_region(mask), prompt_types_tried=list(tried))


def _three_pieces():
    """Three cut pieces side by side, removed one by one at iterations 2, 3, 4, after an unrelated removal at 0."""
    return [_removed(0, _box(0, 15, 0, 15)), _removed(2, _box(40, 80, 30, 70)), _removed(3, _box(40, 80, 70, 110)),
            _removed(4, _box(40, 80, 110, 150))]


def _trace():
    """The leftover the three removals painted: across all three pieces, inside their union."""
    return _box(42, 78, 34, 146)


def _skip_records(ghosts, phrases):
    """The stage-5 skip list as 5_decompose_scene.py builds it for ghosts no prompt type could remove."""
    return [{"phrase": phrases[g.index], "reason": GHOST_SKIP_REASON, "ghost_of_iter": g.origin_iter, "overlap": g.overlap,
             **ghost_record_extra(g)} for g in ghosts]


def test_a_the_union_of_three_regions_holds_a_trace_no_single_region_does():
    regions, trace = _three_pieces(), _trace()
    singles = [mask_coverage(trace, r.region) for r in regions]
    assert max(singles) < THRESHOLD and max(singles) > 0.3, singles
    assert find_ghost_origin(trace, regions, THRESHOLD) is None, "the single-region rule misses it"
    on, union = ghosts_for_mode([trace], regions, PROMPT_ORDER, THRESHOLD, "on")
    assert len(on) == 1 and on[0].union and on[0].overlap == 1.0 and union == on
    assert on[0].union_iters == [2, 3, 4], "the regions holding part of it; iteration 0's does not"
    off, union_off = ghosts_for_mode([trace], regions, PROMPT_ORDER, THRESHOLD, "off")
    assert off == [] and union_off == []


def test_a_the_origin_is_the_region_holding_most_of_it_and_its_prompt_types_are_read():
    regions = [_removed(2, _box(40, 80, 30, 70), tried=("mask",)), _removed(3, _box(40, 80, 70, 130), tried=("mask", "outline"))]
    trace = _box(42, 78, 50, 126)  # 20 columns over piece 2's region, 56 over piece 3's
    origin, overlap, iters, best = find_union_origin(trace, regions, THRESHOLD)
    assert origin == 3 and iters == [2, 3] and overlap == 1.0 and best < THRESHOLD
    ghost = find_union_ghosts([trace], regions, PROMPT_ORDER, THRESHOLD)[0]
    assert ghost.untried_prompt_types == ["bbox"], "piece 3 already had mask and outline"


def test_c_a_mask_six_percent_outside_the_union_is_not_a_ghost():
    regions = _three_pieces()
    union = np.zeros((H, W), bool)
    for r in regions[1:]:
        union |= r.region
    inside = _trace()
    n_out = math.ceil(0.06 * inside.sum() / 0.94)  # 6 % of the whole mask outside the union
    outside = np.zeros((H, W), bool)
    rows, cols = np.nonzero(~union & (np.arange(H)[:, None] >= 90))
    outside[rows[:n_out], cols[:n_out]] = True
    mask = inside | outside
    assert mask_coverage(mask, union) <= 0.94
    assert ghosts_for_mode([mask], regions, PROMPT_ORDER, THRESHOLD, "on") == ([], [])
    just_in = inside.copy()  # control: under 5 % outside is held
    just_in[rows[: int(0.04 * inside.sum())], cols[: int(0.04 * inside.sum())]] = True
    assert ghosts_for_mode([just_in], regions, PROMPT_ORDER, THRESHOLD, "on")[0][0].union


def test_d_record_finds_it_and_changes_nothing_off_gives():
    regions = _three_pieces()
    banana = _box(0, 14, 0, 14)  # a single-region ghost of iteration 0
    real = _box(90, 115, 160, 195)  # outside every region
    masks, phrases = [real, _trace(), banana], ["cup", "carrot", "banana"]
    off, union_off = ghosts_for_mode(masks, regions, PROMPT_ORDER, THRESHOLD, "off")
    rec, union_rec = ghosts_for_mode(masks, regions, PROMPT_ORDER, THRESHOLD, "record")
    assert union_off == [] and [g.index for g in union_rec] == [1]
    assert rec == off and [g.index for g in off] == [2]
    assert json.dumps(_skip_records(rec, phrases)) == json.dumps(_skip_records(off, phrases)), "the skip list byte for byte"
    on, _ = ghosts_for_mode(masks, regions, PROMPT_ORDER, THRESHOLD, "on")
    assert [g.index for g in on] == [1, 2], "on adds it, in mask order"
    on_records = _skip_records(on, phrases)
    assert on_records[0]["union"] is True and on_records[0]["union_iters"] == [2, 3, 4]
    assert "union" not in on_records[1], "a single-region ghost's record keeps its old keys"


def test_a_single_region_ghost_is_never_also_a_union_ghost():
    regions = _three_pieces()
    inside_one = _box(45, 75, 75, 105)  # inside piece 3's region alone
    assert find_ghost_origin(inside_one, regions, THRESHOLD) == (3, 1.0)
    assert find_union_ghosts([inside_one], regions, PROMPT_ORDER, THRESHOLD) == []


def test_regions_not_on_disk_or_of_another_resolution_are_left_out_of_the_union():
    regions = _three_pieces()
    regions[2] = RemovedRegion(iteration=3, origin_iter=3, region=None, prompt_types_tried=["mask"])
    assert find_union_ghosts([_trace()], regions, PROMPT_ORDER, THRESHOLD) == []
    other = [RemovedRegion(iteration=r.iteration, origin_iter=r.origin_iter, region=np.zeros((10, 10), bool),
                           prompt_types_tried=["mask"]) for r in _three_pieces()]
    assert find_union_ghosts([_trace()], other, PROMPT_ORDER, THRESHOLD) == []


def test_an_unknown_mode_is_refused():
    with pytest.raises(ValueError, match="ghost_union_mode"):
        ghosts_for_mode([_trace()], _three_pieces(), PROMPT_ORDER, THRESHOLD, "yes")
