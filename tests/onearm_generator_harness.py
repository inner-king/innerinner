# SPDX-License-Identifier: Apache-2.0
"""Runs a one-arm generator's main() on CPU up to the environment it would build, and captures what it hands the simulator.

Why: the one-arm generator boots Isaac Sim and needs the GPU for its solver, and the GPU run does not reproduce bit for bit (research 3's
NOTES 10-27). The identity check therefore compares the simulator's inputs, not the output: the arguments as parsed, the config passed to
og.Environment, the knife's USD path, the robot's placement, and the draw of each seed. Everything before the environment is the generator's own
code. Only the simulator is stubbed: the OmniGibson modules (the Environment raises _Stop after recording its configs), the solver (a fake with
the attributes cook_stroke and the placement read), and the USD writers (pxr is not installed outside Kit).
"""

import argparse
import importlib.abc
import importlib.util
import sys
import types
from pathlib import Path


#: dice.draw for the tests' ElRobot base files: the generator's own defaults, so their draws are the ones from before the base file
#: had to carry them (elrobot_draw.py)
OLD_DRAW = {"shift_m": 0.02, "yaw_deg": 20.0, "start_jitter_m": 0.02, "tilt_deg": [20.0, 40.0], "descend_m_s": [0.05, 0.10]}
#: the whole dice block the tests' ElRobot base files carry: the draw ranges above and the two cutting directions the placement rule's
#: tools checked ((0, -90), the only pair they confirmed on the kitchen scene); a base that is not a trial base must name both
BASE_DICE = {"draw": OLD_DRAW, "first_deg": 0, "second_deg": -90}


class Stop(Exception):
    """Raised by the fake Environment: the generator has built everything the simulator is given."""


#: The names whose import registers a type, as the real modules do: simfoundry.robots registers ElRobot (its class is Registerable), and
#: omnigibson.objects registers the object classes, PrimitiveObject among them. REGISTRY holds what the imports registered in the current run.
#: Nothing else writes it: a generator that does not import simfoundry.robots has no ElRobot here, so the stub environment refuses its config
#: as OmniGibson does.
REGISTERS_ON_IMPORT = {"simfoundry.robots": ("robots", "ElRobot"), "omnigibson.objects": ("objects", "PrimitiveObject")}
REGISTRY = {"robots": set(), "objects": set()}


class _RegisteringFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Imports the REGISTERS_ON_IMPORT names with an empty module, whose only effect is the registration (the real modules' is the class)."""

    def find_spec(self, fullname, path, target=None):
        if fullname in REGISTERS_ON_IMPORT:
            return importlib.util.spec_from_loader(fullname, self)
        return None

    def create_module(self, spec):
        return None  # the default empty module

    def exec_module(self, module):
        kind, name = REGISTERS_ON_IMPORT[module.__name__]
        REGISTRY[kind].add(name)


class FakeSolver:
    """The solver's attributes the generator reads before the environment (cook_stroke, the board plane, the knife geometry)."""

    def __init__(self, material, block_size, knife, config, device="cuda:0", inside=None):
        import numpy as np

        self.knife_geometry = knife
        size = np.asarray(block_size, dtype=float)
        self.block_min = np.array([0.0, 0.0, 0.0])
        self.block_max = size.copy()
        self.board_z = 0.0
        self.dt = 1.0 / 120.0
        # the particle sum the setup record writes: the CUDA solver's particles are not made here, so the stub's sum is zero
        self.particle_mass = 0.0
        self.n_particles = 0


def _modules(captured, environment=None):
    og = types.ModuleType("omnigibson")
    og.__path__ = []  # a package, so an import of a submodule reaches the import system (and _RegisteringFinder), not an error about the parent
    og.launch = lambda **kw: captured.setdefault("launch", kw)

    if environment is None:  # the default: the environment is never built, the run stops at og.Environment

        class Environment:
            def __init__(self, configs):
                captured["configs"] = configs
                raise Stop()
    else:  # a stub environment: ``environment(configs)`` is what og.Environment returns, and the run goes on

        class Environment:
            def __new__(cls, configs):
                captured["configs"] = configs
                return environment(configs)

    og.Environment = Environment
    macros = types.ModuleType("omnigibson.macros")
    macros.gm = types.SimpleNamespace(ENABLE_OBJECT_STATES=True)
    controllers = types.ModuleType("omnigibson.controllers")
    controllers.IsGraspingState = types.SimpleNamespace(TRUE="grasp-true")
    asset_utils = types.ModuleType("omnigibson.utils.asset_utils")
    asset_utils.get_dataset_path = lambda name: f"/fake/datasets/{name}"
    utils = types.ModuleType("omnigibson.utils")
    og_utils = types.ModuleType("simfoundry.utils.og_utils")
    og_utils.apply_teleop_omnigibson_macros = lambda **kw: None
    return {"omnigibson": og, "omnigibson.macros": macros, "omnigibson.controllers": controllers, "omnigibson.utils": utils,
            "omnigibson.utils.asset_utils": asset_utils, "simfoundry.utils.og_utils": og_utils}


def _box_hull():
    """Eight corners of a 0.6 x 0.5 x 0.02 m box, its top at 0.02 m: the stand-in for a board's collider hull."""
    import itertools

    import numpy as np

    return np.array([[x, y, z] for x, y, z in itertools.product((-0.3, 0.3), (-0.25, 0.25), (0.0, 0.02))], dtype=float)


def load_generator(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_to_environment(generator_path, argv, *, name="gen_under_test", environment=None, patches=(), solver_factory=None,
                       board_hulls=None):
    """Runs main() of the generator at ``generator_path`` with ``argv`` (without the program name) up to og.Environment.

    Returns a dict: ``configs`` (the config dict the environment is built from), ``launch`` (og.launch's keyword arguments), ``args`` (the
    parsed namespace), ``knife_usd`` (edit_scene's knife path), ``robot_pos`` and ``robot_yaw`` (edit_scene's placement), ``draw`` (the draw of
    each seed of the run, by seed), and ``edit_changes`` (edit_scene's returned changes, when it ran).
    """
    captured = {}
    stubs = _modules(captured, environment)
    saved = {k: sys.modules.get(k) for k in stubs}
    sys.modules.update(stubs)
    # a real module imported earlier in this process would not run its registration again: the run imports the names afresh
    saved_registering = {k: sys.modules.pop(k, None) for k in REGISTERS_ON_IMPORT}
    for kind in REGISTRY:
        REGISTRY[kind].clear()
    finder = _RegisteringFinder()
    sys.meta_path.insert(0, finder)
    try:
        sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'scripts' / 'cutting')]
        import simfoundry.cutting.mpm as MPM
        import simfoundry.cutting.og_cosim as OGC
        import tofu_og_cut  # the T module the generator imports by its bare name

        saved_mpm = MPM.MPMCuttingSim
        saved_write = OGC.write_knife_usd
        saved_hulls = OGC.collider_hulls
        saved_edit = tofu_og_cut.edit_scene
        saved_parse = argparse.ArgumentParser.parse_args
        captured["solver_knives"] = []

        def make_solver(material, block_size, knife, config, device="cuda:0", inside=None):
            captured["solver_knives"].append(knife)  # the knife geometry the solver is built with (T2_KNIFE for the ElRobot)
            if solver_factory is not None:  # a caller's solver (the positive control's good values)
                return solver_factory(material, block_size, knife, config, device, inside)
            return FakeSolver(material, block_size, knife, config, device, inside)

        MPM.MPMCuttingSim = make_solver
        saved_patches = [(obj, attr, getattr(obj, attr)) for obj, attr, _ in patches]
        for obj, attr, value in patches:  # the caller's stubs of the simulator-facing names (restored below)
            setattr(obj, attr, value)
        OGC.write_knife_usd = lambda path: str(path)  # the franka's knife file, named and not written (pxr is not here)
        # a board's colliders, in the board's frame (a box; the USD is not read here) unless the caller gives its own
        OGC.collider_hulls = (lambda path: [_box_hull()]) if board_hulls is None else board_hulls
        captured["edit_calls"] = []

        def edit_spy(*a, **kw):
            captured["edit_calls"].append({"knife_usd": kw.get("knife_usd"), "robot_pos": [float(v) for v in kw["robot_pos"]],
                                           "robot_yaw": float(kw["robot_yaw"])})
            out = saved_edit(*a, **kw)
            captured["edit_changes"] = out
            return out

        def parse_spy(self, args=None, namespace=None):
            ns = saved_parse(self, args, namespace)
            captured["args"] = ns
            return ns

        tofu_og_cut.edit_scene = edit_spy
        argparse.ArgumentParser.parse_args = parse_spy
        gen = load_generator(generator_path, name)
        sys.argv = [str(generator_path)] + list(argv)
        try:
            gen.main()
        except Stop:
            pass
        finally:
            MPM.MPMCuttingSim = saved_mpm
            for obj, attr, value in saved_patches:
                setattr(obj, attr, value)
            OGC.write_knife_usd = saved_write
            OGC.collider_hulls = saved_hulls
            tofu_og_cut.edit_scene = saved_edit
            argparse.ArgumentParser.parse_args = saved_parse
        captured["draw"] = {}
        ns = captured["args"]
        for seed in range(ns.seeds[0], ns.seeds[0] + ns.seeds[1]):
            captured["draw"][seed] = gen.draw(seed, ns)
        captured["setup_args"] = gen.setup_args(ns)
        captured["generator_module"] = gen
    finally:
        sys.meta_path.remove(finder)
        for k, v in saved_registering.items():
            sys.modules.pop(k, None)
            if v is not None:
                sys.modules[k] = v
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    return captured


def without_knife(argv):
    """The arguments of a run without ``--knife KEY``, ``--floor-plane-visible N`` and ``--skybox MODE``: for a generator of a commit before the
    knives were keyed and before the floor plane and the sky were stated (it has none of the options; every base these tests compare with is
    that old)."""
    argv = list(argv)
    for option in ("--knife", "--floor-plane-visible", "--skybox"):
        if option in argv:
            i = argv.index(option)
            del argv[i:i + 2]
    return argv


def configs_without_floor(configs, argv):
    """``configs`` with the scene's floor flag taken out when ``argv`` states --floor-plane-visible. The base has no flag: it draws the floor
    as the visual spec says, and that one difference is the flag's own (test_elrobot_floor_plane). Everything else is compared as it is."""
    if "--floor-plane-visible" not in argv:
        return configs

    def strip(node):
        if isinstance(node, dict):
            return {k: strip(v) for k, v in node.items() if k != "floor_plane_visible"}
        if isinstance(node, list):
            return [strip(v) for v in node]
        return node

    return strip(configs)


def drop_knife(record):
    """A setup-arguments dict or an episode dict without its ``knife``: what a generator before the knives were keyed wrote."""
    return {k: v for k, v in record.items() if k != "knife"}


def drop_floor_if_flagged(record, argv):
    """``record`` without its ``floor_plane_visible`` and ``skybox`` when ``argv`` states --floor-plane-visible (an ElRobot run): the base has
    neither record. A Franka run's record is compared as it is: it must not have the keys at all (test_elrobot_floor_plane, test_elrobot_skybox)."""
    if "--floor-plane-visible" not in argv:
        return record
    return {k: v for k, v in record.items() if k not in ("floor_plane_visible", "skybox")}
