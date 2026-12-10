# SPDX-License-Identifier: Apache-2.0
"""The loop's per-step joints, the coupling's blow-up and the solver's warnings, from the finish into the record (coder 1's schema).

Why: the knife's drift could not be recomputed from the file (no per-step joints), a blown coupling was not written (its first blow and its
reasons never reached the record), and the solver's warnings were lost. The finish gives them to the run as RunState's optional fields (coder 1's
schema: written only when given); the draft writes the blow-up and the warnings to the notes in its finally, so a raise writes them too.
Each property has a mutant that must be caught.

The record-level rules of those keys (presence, shapes, refusals) are coder 1's (tests/test_elrobot_t2_record_optional.py); these tests check
that the finish hands them over.
"""

import ast
import json
import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
DRAFT = TWOARM / "episode_t2.py"
sys.path.insert(0, str(TWOARM))

import t2_finish as FT  # noqa: E402
import t2_record as R  # noqa: E402
import test_elrobot_t2_finish as T  # noqa: E402  (the finish's fakes and inputs)

BLOWN = {"step": 5, "solver_t": 0.15, "reason": "x"}
JOINTS = np.array([0.0] * 7 + [0.0] + [0.1, -0.2, 0.3, -0.1, 0.05, 0.2, -0.15] + [0.25])


def _finished(tmp_path, loop, blown=None, reasons=(), warnings=()):
    coupling = T.FakeCoupling()
    coupling.blown_first = blown
    coupling.blown_reasons = list(reasons)
    solver = T.FakeSolver()
    solver.warnings = list(warnings)
    paths = FT.finish(T.inputs(loop, coupling=coupling, solver=solver), tmp_path)
    ep = json.loads(paths["episode_json"].read_text(encoding="utf-8"))
    with np.load(paths["episode_npz"]) as z:
        arrays = {name: z[name] for name in z.files}
    return ep, arrays


def test_the_finish_hands_the_joints_the_blow_up_and_the_warnings_to_the_record(tmp_path):
    loop = T.run_loop()
    for step in loop.steps:
        step.q16 = JOINTS.copy()
    ep, arrays = _finished(tmp_path / "blown", loop, blown=BLOWN, reasons=["x"], warnings=["mpm: y"])
    assert arrays["q16_step"].shape == (len(loop.steps), 16)
    np.testing.assert_array_equal(arrays["q16_step"][0], JOINTS)
    assert ep["coupling_blown_first"] == BLOWN
    assert ep["blown_reasons"] == ["x"]
    assert ep["sim_blown"] is True  # a blown coupling is a blown episode: item 2 reads it
    assert R.facts_from_record(ep)["sim_blown"] is True
    assert ep["solver_warnings"] == ["mpm: y"]


def test_a_clean_run_has_no_blow_up_key_and_no_joints_when_no_step_had_them(tmp_path):
    ep, arrays = _finished(tmp_path / "clean", T.run_loop(), warnings=[])
    assert "coupling_blown_first" not in ep and "blown_reasons" not in ep
    assert ep["sim_blown"] is False
    assert ep["solver_warnings"] == []  # an empty list is a run with no warning
    assert "q16_step" not in arrays


def test_a_finish_that_drops_the_extras_is_caught(tmp_path, monkeypatch):
    loop = T.run_loop()
    for step in loop.steps:
        step.q16 = JOINTS.copy()
    monkeypatch.setattr(FT, "_loop_extra_facts", lambda inp: {})  # the mutant: the finish hands nothing over
    ep, arrays = _finished(tmp_path / "dropped", loop, blown=BLOWN, reasons=["x"], warnings=["mpm: y"])
    with pytest.raises(AssertionError):  # the presence checks of the test above, applied to the mutant, are red
        assert ep.get("coupling_blown_first") == BLOWN
    assert "q16_step" not in arrays


def _tick_try(main):
    return next(n for n in main.body if isinstance(n, ast.Try)
                and any(isinstance(c, ast.Call) and ast.unparse(c.func) == "t2_episode_loop.run_episode_loop" for c in ast.walk(n)))


def notes_after_loop_violations(src):
    """The ways the draft fails to write the blow-up and the warnings in the finally of the tick loop; an empty list passes. Pure."""
    main = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "main")
    try_ = _tick_try(main)
    merges = [c for stmt in try_.finalbody for c in ast.walk(stmt)
              if isinstance(c, ast.Call) and ast.unparse(c.func) == "t2_early_notes.merge"]
    keys = set()
    for call in merges:  # merge(run_dir, updates, marker, ...): the updates dict is the second argument
        for arg in call.args:
            if isinstance(arg, ast.Dict):
                keys |= {k.value for k in arg.keys if isinstance(k, ast.Constant)}
    out = []
    for key in ("coupling_blown_first", "solver_warnings"):
        if key not in keys:
            out.append(f"the finally of the tick loop does not write {key!r} to the notes")
    if not any(any(kw.arg == "guard_only" for kw in call.keywords) for call in merges):
        out.append("the notes write in the finally is not guard-only (CAMERA_GUARD_ONLY)")
    return out


def test_the_draft_writes_the_blow_up_and_the_warnings_in_the_finally_of_the_tick_loop():
    assert notes_after_loop_violations(DRAFT.read_text(encoding="utf-8")) == []


_MERGE = ('        t2_early_notes.merge(OUT, {"coupling_blown_first": coupling.blown_first, "solver_warnings": list(solver.warnings)},\n'
          '                             "coupling and solver after the loop", guard_only=CAMERA_GUARD_ONLY)\n')


def test_a_draft_that_omits_the_blow_up_from_the_notes_is_caught():
    src = DRAFT.read_text(encoding="utf-8")
    assert src.count(_MERGE) == 1
    mutated = src.replace(_MERGE, _MERGE.replace('"coupling_blown_first": coupling.blown_first, ', ""))
    assert any("coupling_blown_first" in v for v in notes_after_loop_violations(mutated))


def test_a_draft_that_writes_the_notes_outside_the_finally_is_caught():
    src = DRAFT.read_text(encoding="utf-8")
    assert src.count(_MERGE) == 1
    mutated = src.replace(_MERGE, "")
    assert any("does not write" in v for v in notes_after_loop_violations(mutated))
