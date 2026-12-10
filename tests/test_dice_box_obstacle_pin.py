# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""scripts/cutting/dice_box_obstacle.py is the placement rule's own file, byte for byte (coordinator, 11-30).

The rule's tools (placement rule v9b, simfoundry_logs/one_arm_elrobot/tools/dice_box_obstacle.py) import their copy, which is cited and
not edited; the runner imports this one. The md5 is pinned to the tools' file as the rule used it; where the tools' file is on this
machine, the two are also compared directly.
"""

import hashlib, os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "scripts" / "cutting" / "dice_box_obstacle.py"
TOOLS = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/one_arm_elrobot/tools/dice_box_obstacle.py'))
#: the md5 of the tools' dice_box_obstacle.py that placement rule v9b (and addenda 1-3) used
RULE_MD5 = "5d9532fd573a0af6bae572471d4a22e3"


def test_the_runner_copy_is_the_rule_file_by_md5():
    assert hashlib.md5(HERE.read_bytes()).hexdigest() == RULE_MD5


@pytest.mark.skipif(not TOOLS.exists(), reason="the placement tools are not on this machine")
def test_the_runner_copy_is_the_tools_file_byte_for_byte():
    assert HERE.read_bytes() == TOOLS.read_bytes()


def test_a_changed_copy_fails_the_pin(tmp_path):
    p = tmp_path / "dice_box_obstacle.py"
    p.write_bytes(HERE.read_bytes().replace(b"+ 0.005", b"+ 0.006", 1))
    assert hashlib.md5(p.read_bytes()).hexdigest() != RULE_MD5
