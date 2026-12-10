# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""tofu_yaw: the rule v9b addendum 3 yaw file, tied to its base file and its rule's file by md5, and the turn of put_on_board's across.

The runner turns ``across`` by the file's offset before put_on_board; the rule's tools turned the food's nominal pose about its centre.
For a box laid along across these are the same yaw (the tools' control 1 compared the two builds to 2.2e-16). Here: the file's checks, the
turn, and the refusals of a scene whose psi0 or a food whose built yaw is not the file's.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts" / "cutting")]

import tofu_yaw as TY  # noqa: E402

PSI0 = 73.95557359022389
ACROSS = [math.cos(math.radians(PSI0)), math.sin(math.radians(PSI0))]


@pytest.fixture
def files(tmp_path):
    base = tmp_path / "base.json"
    base.write_text(json.dumps({"pos_m": [0, 0, 0.0853]}))
    rule = tmp_path / "RULE.md"
    rule.write_text("addendum 3\n")
    content = {"robot_base_json": "base.json", "robot_base_md5": TY.md5_of(base), "tofu_nominal_yaw_offset_deg": 25.0,
               "psi0_world_deg": PSI0, "psi_world_deg": PSI0 + 25.0, "rule": "v9b addendum 3", "rule_md5": TY.md5_of(rule)}
    return base, rule, content


def _rz(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    W = np.eye(4)
    W[:2, :2] = [[c, -s], [s, c]]
    return W


def test_a_good_file_reads_with_its_offset_and_md5s(files):
    base, rule, content = files
    y = TY.read_yaw(content, TY.md5_of(base), rule)
    assert y["offset_deg"] == 25.0 and y["psi0_deg"] == PSI0 and y["rule_md5"] == TY.md5_of(rule)


def test_another_base_file_is_refused(files, tmp_path):
    base, rule, content = files
    other = tmp_path / "other.json"
    other.write_text("{}")
    with pytest.raises(TY.YawError, match="base file"):
        TY.read_yaw(content, TY.md5_of(other), rule)


def test_another_rule_file_is_refused(files, tmp_path):
    base, rule, content = files
    other = tmp_path / "RULE2.md"
    other.write_text("addendum 4\n")
    with pytest.raises(TY.YawError, match="rule"):
        TY.read_yaw(content, TY.md5_of(base), other)
    with pytest.raises(TY.YawError, match="cannot be read"):
        TY.read_yaw(content, TY.md5_of(base), tmp_path / "missing.md")


@pytest.mark.parametrize("key, value, match", [("tofu_nominal_yaw_offset_deg", float("nan"), "finite"),
                                               ("tofu_nominal_yaw_offset_deg", 95.0, "beyond"),
                                               ("psi_world_deg", PSI0 + 24.9, "is not psi0"),
                                               ("tofu_nominal_yaw_offset_deg", True, "finite")])
def test_bad_values_are_refused(files, key, value, match):
    base, rule, content = files
    content = {**content, key: value}
    with pytest.raises(TY.YawError, match=match):
        TY.read_yaw(content, TY.md5_of(base), rule)


def test_a_missing_key_is_refused(files):
    base, rule, content = files
    content = {k: v for k, v in content.items() if k != "rule_md5"}
    with pytest.raises(TY.YawError, match="rule_md5"):
        TY.read_yaw(content, TY.md5_of(base), rule)


def test_the_turn_adds_the_offset_to_across():
    for off in (-30.0, 0.0, 25.0, 90.0):
        t = TY.turn(ACROSS, off)
        assert math.hypot(*t) == pytest.approx(1.0, abs=1e-15)
        assert TY.wrap_deg(TY.yaw_deg(t) - PSI0 - off) == pytest.approx(0.0, abs=1e-12)


def test_the_scene_psi0_and_the_built_yaw_are_checked(files):
    base, rule, content = files
    y = TY.read_yaw(content, TY.md5_of(base), rule)
    assert TY.check_psi0(y, ACROSS) == pytest.approx(PSI0)
    with pytest.raises(TY.YawError, match="psi0"):
        TY.check_psi0(y, TY.turn(ACROSS, 0.02))
    assert TY.check_built(y, _rz(PSI0 + 25.0)) == pytest.approx(PSI0 + 25.0)
    with pytest.raises(TY.YawError, match="built yaw"):
        TY.check_built(y, _rz(PSI0))  # the food not turned: the offset was not applied


def test_wrap_keeps_angles_in_the_half_open_turn():
    assert TY.wrap_deg(190.0) == pytest.approx(-170.0)
    assert TY.wrap_deg(-180.0) == pytest.approx(180.0)
    assert TY.wrap_deg(359.99) == pytest.approx(-0.01)
