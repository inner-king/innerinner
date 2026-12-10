# SPDX-License-Identifier: Apache-2.0
"""Dry run of the T2 runner with a stub OmniGibson: the draft's main() runs with the real pinned inputs until its first simulator call.

Usage: python dry_run_stub.py <usd_no_knife> <knife_usd> <layout_json> <out_dir> <name>
(the same five arguments the runner takes; V_CUT_M_S and the other environment variables are the runner's own).

What it does: installs a stub `omnigibson` package in sys.modules, runs episode_t2.py (its module-level code, then main()) without the runner's
__main__ wrapper, and expects the stub's og.Environment to raise SimulatorReached, the first simulator call of the run. Exit 0 only then; it prints
the line of the draft that reached the simulator and the block that line is in. Any other exception, or main() returning without reaching the
simulator, is a failure: exit 1 with the traceback.

The stub is strict on purpose: each OmniGibson module the draft or the simfoundry modules import is registered by hand, and any other attribute or
module raises (AttributeError, ModuleNotFoundError). No MagicMock: a stub that accepts everything would hide the bugs this run is for. Nothing here
boots a simulator, and nothing is written to the output folder.
"""

import importlib.machinery
import logging
import runpy
import sys
import traceback
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
COPY = HERE / "episode_t2.py"


class SimulatorReached(Exception):
    """The first simulator call of the run (og.Environment). The stub raises it; the driver treats it as success."""


class _Strict(types.ModuleType):
    """A stub module: an attribute that was not registered on it raises, rather than returning something."""

    def __getattr__(self, name):
        raise AttributeError(f"dry-run stub: {self.__name__}.{name} is not part of the stub (a real OmniGibson use the stub does not cover)")


class WarpLoadedEarly(RuntimeError):
    """'warp' is in sys.modules at a gate: the run bound the pip warp before Kit started, so Kit's own warp is shadowed (the slot 1 failure)."""


def _gate_warp(point):
    """Fails when 'warp' is already imported at this point. Two gates use it: the first import of OmniGibson, and the first simulator call.

    Why both: the import of OmniGibson is where the Kit starts to be prepared, and the simulator call is where the run would boot it. A solver
    module imported before either one (the draft's module level, or the start guard) fails at the first gate; the second catches a warp that
    arrived by some other route between them.
    """
    if "warp" in sys.modules:
        raise WarpLoadedEarly(f"dry-run stub: 'warp' is in sys.modules at {point}: the pip warp was bound before Kit's own warp "
                              f"(a solver module was imported before the simulator)")


class _Environment:
    """og.Environment: the first simulator call. The gate runs first; then the sentinel is raised, where a dry run stops."""

    def __init__(self, *args, **kwargs):
        _gate_warp("the first simulator call (og.Environment)")
        raise SimulatorReached("og.Environment(...) is the first simulator call")


class _Gm:
    """omnigibson.macros.gm: the settings the runner sets before the scene loads (plain attributes; no other setting exists here)."""

    ENABLE_TRANSITION_RULES = False


_GM = _Gm()


class _Primitive:
    """omnigibson.objects.primitive_object.PrimitiveObject: a class the runner names (its instances are built after the simulator call)."""


class _USD:
    """omnigibson.objects.usd_object.USDObject: a class the runner and the rule module name (its instances are built after the simulator call)."""


def _named_class(name):
    """A class the simulator's modules name at import time (a base class, a rule's parent): never built on the path to the first call."""
    return type(name, (object,), {})


def _create_module_logger(module_name):
    """omnigibson.utils.ui_utils.create_module_logger, called at import time by simfoundry.cutting.rule: the standard logger, nothing else."""
    return logging.getLogger(module_name)


def _module(name, **attrs):
    mod = _Strict(name)
    mod.__dict__.update(attrs)
    return mod


class _OmniLoader:
    """Builds the stub 'omnigibson' package when the draft first imports it, after the warp gate has passed."""

    def create_module(self, spec):
        return _module("omnigibson", Environment=_Environment, macros=_module("omnigibson.macros", gm=_GM))

    def exec_module(self, module):
        return None


class _OmniFinder:
    """meta_path finder for the top-level 'omnigibson' only: the gate runs at the import of OmniGibson, not when the stub is installed."""

    def find_spec(self, name, path=None, target=None):
        if name != "omnigibson":
            return None
        _gate_warp("the import of omnigibson")
        return importlib.machinery.ModuleSpec(name, _OmniLoader())


def install_stub():
    """Registers the stub OmniGibson modules. The top-level package comes through _OmniFinder (so its import is gated); the submodules are
    in sys.modules. Submodules have no __path__, so any unregistered import of them fails."""
    registry = {
        "omnigibson.lazy": _module("omnigibson.lazy"),
        "omnigibson.robots": _module("omnigibson.robots"),
        "omnigibson.robots.manipulation_robot": _module("omnigibson.robots.manipulation_robot",
                                                       ManipulationRobot=_named_class("ManipulationRobot")),
        "omnigibson.transition_rules": _module("omnigibson.transition_rules",
                                               BaseTransitionRule=_named_class("BaseTransitionRule"),
                                               ObjectCandidateFilter=_named_class("ObjectCandidateFilter"),
                                               RuleCondition=_named_class("RuleCondition"),
                                               TransitionResults=_named_class("TransitionResults")),
        "omnigibson.utils": _module("omnigibson.utils"),
        "omnigibson.utils.python_utils": _module("omnigibson.utils.python_utils", classproperty=property),
        "omnigibson.utils.ui_utils": _module("omnigibson.utils.ui_utils", create_module_logger=_create_module_logger),
        "omnigibson.macros": _module("omnigibson.macros", gm=_GM),
        "omnigibson.objects": _module("omnigibson.objects"),
        "omnigibson.objects.primitive_object": _module("omnigibson.objects.primitive_object", PrimitiveObject=_Primitive),
        "omnigibson.objects.usd_object": _module("omnigibson.objects.usd_object", USDObject=_USD),
    }
    for name, mod in registry.items():
        sys.modules[name] = mod
    sys.meta_path.insert(0, _OmniFinder())


def _reached_line(exc):
    """The draft's line where the simulator call was made, from the traceback's innermost frame of the draft."""
    frames = [f for f in traceback.extract_tb(exc.__traceback__) if Path(f.filename).resolve() == COPY]
    if not frames:
        return None, None
    return frames[-1].lineno, frames[-1].line


def _block_of(line):
    """The name of the marked block that contains the line (the innermost begin marker that is still open there), or None outside every block."""
    stack = []
    begin, end = "# --- 두부 전용 begin: ", "# --- 두부 전용 end: "
    for i, text in enumerate(COPY.read_text(encoding="utf-8").split("\n"), 1):
        if i == line:
            break
        s = text.strip()
        if s.startswith(begin):
            stack.append(s[len(begin):].rstrip(" -"))
        elif s.startswith(end) and stack:
            stack.pop()
    return stack[-1] if stack else None


def main(argv):
    if len(argv) != 6:
        print("usage: dry_run_stub.py <usd_no_knife> <knife_usd> <layout_json> <out_dir> <name>", file=sys.stderr)
        return 2
    install_stub()
    sys.argv = [str(COPY), *argv[1:]]
    module = runpy.run_path(str(COPY), run_name="episode_t2_dry_run_stub")  # module-level code only; no __main__ wrapper, no os._exit
    try:
        module["main"]()
    except SimulatorReached as exc:
        line, text = _reached_line(exc)
        block = _block_of(line) if line else None
        print(f"dry-run stub: reached the first simulator call at episode_t2.py line {line} in block {block!r}: {text}", flush=True)
        return 0
    except BaseException:
        traceback.print_exc()
        print("dry-run stub: FAILED before the first simulator call", flush=True)
        return 1
    print("dry-run stub: main() returned without reaching the simulator", flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
