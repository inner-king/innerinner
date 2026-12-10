# SPDX-License-Identifier: Apache-2.0
"""The one-arm generator registers its robot before it builds the environment (the smoke's "Invalid robot type received! ... got: ElRobot").

simfoundry.robots registers ElRobot when it is imported, and OmniGibson looks the config's robot type up when the environment is built. The
two-arm runners import the package before their environment (episode_t2.py, episode_tofu.py); the one-arm generator did not. What is checked,
without Isaac Sim:

- statically: main() imports simfoundry.robots once, in the ElRobot's branch, between og.launch and og.Environment (not on the Franka path);
- on the stub: the stub environment refuses a robot type that no import registered, with OmniGibson's message, and accepts the generator's
  config because the generator's own import registered ElRobot. The mutant without the import is refused by that same error.

The registry is the harness's REGISTRY, filled only by the imports (onearm_generator_harness._RegisteringFinder).
"""

import ast

import pytest

from onearm_generator_harness import REGISTRY
from onearm_stub_env import GEN, run_to_coupler
from test_onearm_elrobot_generator import _argv
from test_onearm_scene_drive import base_file  # noqa: F401 - the base file of the candidate

IMPORT_LINE = ("        import simfoundry.robots  # noqa: F401 - registers ElRobot with OmniGibson: og.Environment looks the robot's type up "
               "(after og.launch)\n")


def _argv_one_episode(out, base):
    a = _argv(out, "--robot", "elrobot", "--robot-base-json", str(base))
    a[a.index("--seeds") + 2] = "1"
    return a


def _generator_without_the_import(tmp_path):
    src = GEN.read_text(encoding="utf-8")
    assert src.count(IMPORT_LINE) == 1, "the import line is not unique in the generator"
    d = tmp_path / "mutant"
    d.mkdir(parents=True, exist_ok=True)
    p = d / "tofu_policy_episodes.py"
    p.write_text(src.replace(IMPORT_LINE, ""), encoding="utf-8")
    return p


def test_main_imports_the_robots_package_once_in_the_elrobot_branch_between_the_launch_and_the_environment():
    tree = ast.parse(GEN.read_text(encoding="utf-8"))
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    imports = [n for n in ast.walk(main) if isinstance(n, ast.Import) and any(a.name == "simfoundry.robots" for a in n.names)]
    assert len(imports) == 1, "main() must import simfoundry.robots exactly once"
    imp = imports[0]
    launch = [n for n in ast.walk(main) if isinstance(n, ast.Call) and ast.unparse(n.func) == "og.launch"]
    env = [n for n in ast.walk(main) if isinstance(n, ast.Call) and ast.unparse(n.func) == "og.Environment"]
    assert len(launch) == 1 and len(env) == 1, "main() has one og.launch and one og.Environment"
    assert launch[0].lineno < imp.lineno < env[0].lineno, "the import is not between og.launch and og.Environment"
    branches = [n for n in ast.walk(main) if isinstance(n, ast.If) and ast.unparse(n.test) == "EO is not None"]

    def in_the_body(branch):  # the ElRobot's branch, not its else (the Franka path): the import's line is inside the body
        end = branch.orelse[0].lineno if branch.orelse else branch.end_lineno + 1
        return branch.body[0].lineno <= imp.lineno < end

    assert any(in_the_body(b) for b in branches), "the import is not in the ElRobot's branch (if EO is not None): the Franka path must not"


def test_the_stub_accepts_the_elrobot_config_because_the_generators_import_registered_its_robot(tmp_path, base_file):
    cap = run_to_coupler(_argv_one_episode(tmp_path / "out", base_file), name="gen_registration_control")
    assert cap["coupling"] is not None, "the good run does not reach the coupler"
    assert "ElRobot" in REGISTRY["robots"] and "PrimitiveObject" in REGISTRY["objects"], REGISTRY


def test_the_mutant_without_the_import_is_refused_by_the_stub_with_the_same_error(tmp_path, base_file):
    mutant = _generator_without_the_import(tmp_path)
    with pytest.raises(AssertionError, match=r"Invalid robot type received! .*got: ElRobot"):
        run_to_coupler(_argv_one_episode(tmp_path / "out", base_file), generator_path=mutant, name="gen_registration_mutant")
    assert "ElRobot" not in REGISTRY["robots"], "the mutant's run registered ElRobot without importing it"
