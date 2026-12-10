# SPDX-License-Identifier: Apache-2.0
"""The run's progress markers (scripts/elrobot/twoarm/episode_t2.py): one print per phase boundary, in the order the run reaches them.

A marker is a bare print of a string that starts with "t2-phase:", flushed, and nothing else: it changes no value and no call. Its job is to show,
above a failing line, how far the run got. The order is checked from the draft's syntax tree, so a marker moved past the step it names fails here.
"""

import ast
from pathlib import Path

COPY = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm" / "episode_t2.py"
PHASES = [
    "start guard passed",            # the pins are read and the solver files' provenance is checked, before the import
    "omnigibson imported",           # after the OmniGibson import and the cutting rule's configuration
    "environment created",           # after make_env (the first simulator call)
    "cameras created",               # the camera handles, after the environment
    "robots placed",                 # after the robots are placed on their bases
    "start settle done",             # after the start settle, before the O coupling block
    "coupler started",               # the step coupler subscribes (start), before the first physics step
    "tick loop starting",            # the first tick, before the loop
    "tick loop ended",               # after the loop, with its step count
    "finish done",                   # after the episode record is written
]


def _marker_text(node):
    """The marker's text when the node is a bare print of a "t2-phase:" string (plain or f-string), else None."""
    if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)):
        return None
    call = node.value
    if not (isinstance(call.func, ast.Name) and call.func.id == "print" and call.args):
        return None
    first = call.args[0]
    if isinstance(first, ast.Constant) and isinstance(first.value, str) and first.value.startswith("t2-phase: "):
        text = first.value
    elif isinstance(first, ast.JoinedStr) and isinstance(first.values[0], ast.Constant) and str(first.values[0].value).startswith("t2-phase: "):
        text = str(first.values[0].value)
    else:
        return None
    assert any(k.arg == "flush" and isinstance(k.value, ast.Constant) and k.value.value is True for k in call.keywords), \
        f"the marker {text!r} must print with flush=True"
    return text


def _markers():
    found = []
    for node in ast.walk(ast.parse(COPY.read_text(encoding="utf-8"))):
        text = _marker_text(node)
        if text is not None:
            found.append((node.lineno, text))
    return sorted(found)


def test_each_phase_has_exactly_one_marker_and_they_are_in_the_order_the_run_reaches_them():
    markers = _markers()
    texts = [t[len("t2-phase: "):] for _line, t in markers]
    for phase in PHASES:
        assert sum(1 for t in texts if t.startswith(phase)) == 1, f"phase {phase!r}: {texts}"
    assert len(markers) == len(PHASES), texts
    assert [next(p for p in PHASES if t.startswith(p)) for t in texts] == PHASES, texts


def test_a_marker_is_only_a_print_and_changes_nothing_else():
    """A marker is an expression statement of print(...) on its own line: no assignment and no other call result is used."""
    tree = ast.parse(COPY.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if _marker_text(node) is not None:
            assert isinstance(node, ast.Expr)
            assert len(node.value.args) == 1, "a marker prints one string"
