# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""main() with placement rule v9b addendum 3's base file and yaw file, on the CPU (onearm_generator_harness, to the environment).

With the yaw file the food is laid along across turned by +25 deg: its built yaw is the file's psi (98.956 deg), and the base file's
q_home0 (home 15 of the rule) reaches the nominal home0 that this food, the tofu spot and the cap give (check_home0 passes). Without the
yaw file the same base file's q_home0 misses home0 and the run is refused. The yaw file is refused for another base file, for a rule file
that is not the one it names, without its rule file, and outside the dice.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts" / "cutting"), str(ROOT / "tests")]

import elrobot_zcap_control as Z  # noqa: E402

PLACEMENT = Z.PLACEMENT
BASE = PLACEMENT / "v9b3_robot_base_20261130_220854.json"
RULE = PLACEMENT / "RULE_v9b_ko.md"
YAW = PLACEMENT / "v9b3_tofu_nominal_yaw_20261130_220854_r1.json"
ADD3 = PLACEMENT / "RULE_v9b_addendum3_ko.md"
PSI = 98.95557359022389

pytestmark = pytest.mark.skipif(not all(p.exists() for p in (BASE, RULE, YAW, ADD3, Z.SCENE, Z.PHOTO)),
                                reason="the v9b3 base file, its yaw file, the rules or the boardfit scene is not here")


def run(tmp, yaw_file=YAW, yaw_rule=ADD3, mode="dice", base=BASE):
    from onearm_generator_harness import run_to_environment

    import elrobot_onearm as EO
    import tofu_yaw as TY

    seen = {}
    real_built, real_check = TY.check_built, EO.check_home0

    def built_spy(yaw, W0):
        seen["W0_built"] = np.array(W0, dtype=float)
        return real_built(yaw, W0)

    def check_spy(b, home0, **k):
        seen["home0"] = np.array(home0, dtype=float)
        seen["home_check"] = real_check(b, home0, **k)
        return seen["home_check"]

    a = Z.argv(tmp / "out", base_json=base, rule=RULE, mode=mode)
    if yaw_file is not None:
        a += ["--tofu-yaw-file", str(yaw_file)]
    if yaw_rule is not None:
        a += ["--tofu-yaw-rule", str(yaw_rule)]
    cap = run_to_environment(Z.GEN, a, name="gen_tofu_yaw", solver_factory=Z.Block,
                             patches=((TY, "check_built", built_spy), (EO, "check_home0", check_spy)))
    cap["seen"] = seen
    return cap


def _refused(tmp, capsys, **kw):
    with pytest.raises(SystemExit) as exc:
        run(tmp, **kw)
    out = capsys.readouterr()
    return out.err + "\n" + str(exc.value.code)


def test_the_yaw_file_turns_the_food_and_the_rules_q_home0_reaches_home0(tmp_path):
    cap = run(tmp_path)
    W0 = cap["seen"]["W0_built"]
    assert np.degrees(np.arctan2(W0[1, 0], W0[0, 0])) == pytest.approx(PSI, abs=1e-9)
    assert "home_check" in cap["seen"]  # check_home0 returned: the base file's q_home0 answers this home0


def test_without_the_yaw_file_the_same_base_file_is_refused(tmp_path, capsys):
    text = _refused(tmp_path, capsys, yaw_file=None, yaw_rule=None)
    assert "refused" in text and "misses the nominal home0" in text


def test_a_yaw_file_of_another_base_file_is_refused(tmp_path, capsys):
    other = tmp_path / "yaw.json"
    other.write_text(json.dumps({**json.loads(YAW.read_text()), "robot_base_md5": "0" * 32}))
    assert "base file" in _refused(tmp_path, capsys, yaw_file=other)


def test_the_yaw_files_rule_is_checked_by_md5(tmp_path, capsys):
    other = tmp_path / "RULE_other.md"
    other.write_text("not addendum 3\n")
    assert "rule" in _refused(tmp_path, capsys, yaw_rule=other)
    assert "--tofu-yaw-rule" in _refused(tmp_path, capsys, yaw_rule=None)


def test_the_yaw_file_is_the_dices(tmp_path, capsys):
    assert "--mode dice" in _refused(tmp_path, capsys, mode="expert")
