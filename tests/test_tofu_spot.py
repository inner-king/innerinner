# SPDX-License-Identifier: Apache-2.0
"""The base file's tofu_spot (scripts/cutting/tofu_spot.py): read, checked against the scene, and the nominal spot.

A spot is refused when the scene's sha256 is not its own, when the board's centre recomputed from the scene is more than 1 mm from the
recorded one, when the nominal spot is more than 1 mm from check_world, and when it is malformed. A file with no spot reads as None (the
board's centre, as before).
"""

import hashlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts" / "cutting")]

import tofu_spot as S  # noqa: E402

SHA = hashlib.sha256(b"scene").hexdigest()


def _content(origin=(0.30, -0.10), dxy=(0.02, -0.01), check=None, sha=SHA, frame="board_put_on_board"):
    nominal = [origin[0] + dxy[0], origin[1] + dxy[1]]
    return {"pos_m": [0, 0, 0.5], "yaw_rad": 0.0, "q_home0": [0] * 7, "lift_m": 0.03,
            "tofu_spot": {"frame": frame, "xy_m": list(dxy), "board_centre_world_m": list(origin), "rule": "RULE_v7_ko.md x",
                          "check_world": {"scene_json_sha256": sha, "xy_m": check if check is not None else nominal}}}


def test_a_file_without_a_spot_reads_as_none():
    assert S.read_spot({"pos_m": [0, 0, 0]}) is None
    assert S.read_spot(None) is None


def test_a_spot_is_read_with_its_frame_and_values():
    spot = S.read_spot(_content())
    assert spot["frame"] == "board_put_on_board" and spot["xy_m"] == [0.02, -0.01]
    assert spot["scene_json_sha256"] == SHA and spot["check_xy_m"] == pytest.approx([0.32, -0.11])


def test_the_nominal_spot_is_the_origin_plus_dxy_when_the_scene_agrees():
    spot = S.read_spot(_content())
    assert S.check_spot(spot, (0.3004, -0.0996), SHA) == pytest.approx([0.3204, -0.1096], abs=1e-12)


def test_a_scene_with_another_sha_is_refused():
    spot = S.read_spot(_content())
    with pytest.raises(S.SpotError, match="sha256"):
        S.check_spot(spot, (0.30, -0.10), hashlib.sha256(b"other").hexdigest())


def test_an_origin_more_than_1_mm_off_is_refused_and_1_mm_or_less_passes():
    spot = S.read_spot(_content())
    with pytest.raises(S.SpotError, match="centre"):
        S.check_spot(spot, (0.302, -0.10), SHA)
    assert S.check_spot(spot, (0.3009, -0.1), SHA)


def test_a_check_world_more_than_1_mm_from_the_nominal_spot_is_refused():
    spot = S.read_spot(_content(check=[0.33, -0.11]))
    with pytest.raises(S.SpotError, match="nominal"):
        S.check_spot(spot, (0.30, -0.10), SHA)


@pytest.mark.parametrize("bad", [
    {"frame": "scene_origin"},
    {"frame": "board_put_on_board", "xy_m": [0.1, 0.2]},
])
def test_a_malformed_spot_is_refused(bad):
    content = _content()
    content["tofu_spot"] = bad
    with pytest.raises(S.SpotError):
        S.read_spot(content)


def test_a_wrong_frame_is_refused():
    with pytest.raises(S.SpotError, match="frame"):
        S.read_spot(_content(frame="scene_origin"))
