# SPDX-License-Identifier: Apache-2.0
"""The step coupler's lifecycle and the record-only lines in the draft (scripts/elrobot/twoarm/episode_t2.py main()), read from its syntax tree.

Why: the slot 2 run died at its first physics step: the coupler was never started, so its post-step callback was never subscribed and nothing was
recorded (StepRecordError, t2_physics_step.py 85). The knife body was also passed as an object, not its prim path. These checks pin the fixes:
start() before the tick loop, stop() in a finally around the loop, the knife body as its prim path, the first-tick note, the start facts and the
early fixed_bodies write. Each property has a mutant of the draft that must fail.
"""

import ast
import sys
from pathlib import Path

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
DRAFT = TWOARM / "episode_t2.py"
sys.path.insert(0, str(TWOARM))


def _main(tree):
    return next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")


def _has_call(node, name):
    return any(isinstance(n, ast.Call) and ast.unparse(n.func) == name for n in ast.walk(node))


def lifecycle_violations(src):
    """The ways the draft's coupler lifecycle, its knife body and its record-only lines fail their rules; an empty list passes. Pure."""
    out = []
    main = _main(ast.parse(src))
    body = main.body
    starts = [i for i, s in enumerate(body) if _has_call(s, "coupler.start")]
    if len(starts) != 1:
        out.append(f"coupler.start() must be called once at the top level of main() (found {len(starts)} statements)")
    loops = [i for i, s in enumerate(body) if _has_call(s, "t2_episode_loop.run_episode_loop")]
    if len(loops) != 1:
        out.append(f"the tick loop must be one statement at the top level of main() (found {len(loops)})")
        return out
    loop = body[loops[0]]
    if not isinstance(loop, ast.Try) or not _has_call(loop, "t2_episode_loop.run_episode_loop"):
        out.append("the tick loop's call is not in a try block at the top level of main()")
    elif not any(_has_call(s, "coupler.stop") for s in loop.finalbody):
        out.append("coupler.stop() is not in the finally of the tick loop's try (the stop must follow the normal end and a raise)")
    if starts and starts[0] >= loops[0]:
        out.append("coupler.start() comes after the tick loop (the first physics step would run without the subscription)")
    if starts and starts[0] + 1 < len(body):
        marker = ast.unparse(body[starts[0] + 1])
        if "coupler started" not in marker:
            out.append("the subscription marker (t2-phase: coupler started) does not follow coupler.start()")
    # the knife body is its prim path (a str): the coupler's stored str(knife_body) must be the path
    builds = [n for n in ast.walk(main) if isinstance(n, ast.Call) and ast.unparse(n.func).endswith("build_run_solver")]
    if len(builds) != 1 or len(builds[0].args) < 2 or not ast.unparse(builds[0].args[1]).endswith(".prim_path"):
        out.append("build_run_solver's knife body is not a prim path (the second argument must end with .prim_path)")
    # the first-tick note wraps the readings port, after its assignment and before the ports are made
    notes = [n for n in ast.walk(main) if isinstance(n, ast.Call) and ast.unparse(n.func) == "t2_run_readings.first_tick_note"]
    if len(notes) != 1:
        out.append(f"expected one first_tick_note wrapper of the readings port, found {len(notes)}")
    # the knife-start facts are read where the knife joins the wrist, and two G1 items read them
    facts = [n for n in ast.walk(main) if isinstance(n, ast.Call) and ast.unparse(n.func) == "t2_knife_start.read_at_start"]
    if len(facts) != 1:
        out.append(f"expected one knife-start read (t2_knife_start.read_at_start), found {len(facts)}")
    g1_starts = [n for n in ast.walk(main) if isinstance(n, ast.Call) and ast.unparse(n.func) == "t2_run_readings.g1_record"]
    keys = set()
    for call in g1_starts:
        for elt in getattr(call.args[1] if len(call.args) > 1 else None, "elts", []):
            if isinstance(elt, ast.Tuple) and isinstance(elt.elts[0], ast.Constant):
                keys.add(elt.elts[0].value)
    for k in ("knife_start_joint_error_deg", "knife_start_fk_residual_mm"):
        if k not in keys:
            out.append(f"the G1 items do not include {k!r}")
    # the fixed bodies are written as soon as they are planned (the early notes)
    fixed = [n for n in ast.walk(main) if isinstance(n, ast.Call) and ast.unparse(n.func) == "t2_early_notes.merge"
             and any(isinstance(a, ast.Dict) and any(isinstance(k, ast.Constant) and k.value == "fixed_bodies" for k in a.keys) for a in n.args)]
    if len(fixed) != 1:
        out.append(f"the fixed bodies are not written early (expected one merge of 'fixed_bodies', found {len(fixed)})")
    return out


def test_the_draft_starts_the_coupler_before_the_loop_and_stops_it_in_a_finally_with_the_wiring():
    assert lifecycle_violations(DRAFT.read_text(encoding="utf-8")) == []


def _mutant(old, new):
    src = DRAFT.read_text(encoding="utf-8")
    assert src.count(old) == 1, (src.count(old), old[:70])
    return src.replace(old, new)


def test_a_draft_without_the_start_fails():
    mutated = _mutant("    coupler.start()\n", "")
    assert any("coupler.start() must be called once" in v for v in lifecycle_violations(mutated))


def test_a_start_after_the_loop_fails():
    src = DRAFT.read_text(encoding="utf-8")
    line = "    coupler.start()\n"
    assert src.count(line) == 1
    moved = src.replace(line, "").replace("    gpu_wall_s = wall_clock.perf_counter() - wall_t0\n", line + "    gpu_wall_s = wall_clock.perf_counter() - wall_t0\n")
    assert any("after the tick loop" in v for v in lifecycle_violations(moved))


def test_a_stop_outside_the_finally_fails():
    src = DRAFT.read_text(encoding="utf-8")
    # the whole try statement, not only its header and stop: the finally also carries the blow-up note (a later line), so the mutant must
    # take that line out too, or it no longer parses and the check fails for the wrong reason
    start = src.index("    try:\n        ticks_result = t2_episode_loop.run_episode_loop(")
    old = src[start:src.index("    gpu_wall_s = wall_clock.perf_counter() - wall_t0\n", start)]
    assert src.count(old) == 1
    mutated = src.replace(old, "    ticks_result = t2_episode_loop.run_episode_loop(PHASES, rows, ports, press, start_target=cur[\"target\"])\n"
                               "    coupler.stop()\n")
    assert any("finally" in v or "try block" in v for v in lifecycle_violations(mutated))


def test_a_knife_body_that_is_an_object_fails():
    mutated = _mutant("build_run_solver(plan_kitchen, knife.root_link.prim_path, DEVICE,", "build_run_solver(plan_kitchen, knife.root_link, DEVICE,")
    assert any("prim path" in v for v in lifecycle_violations(mutated))


def test_a_first_tick_note_that_is_not_wrapped_fails():
    mutated = _mutant("    step_readings = t2_run_readings.first_tick_note(step_readings, coupler, t2_episode_loop.STEPS_PER_TICK)  # one line after the first tick\n",
                      "")
    assert any("first_tick_note" in v for v in lifecycle_violations(mutated))


def test_a_missing_knife_start_g1_item_fails():
    mutated = _mutant('        ("knife_start_fk_residual_mm", lambda: t2_knife_start.fk_residual_mm(',
                      '        ("knife_start_fk_residual_mm_unused", lambda: t2_knife_start.fk_residual_mm(')
    assert any("'knife_start_fk_residual_mm'" in v for v in lifecycle_violations(mutated))


def test_a_fixed_bodies_written_late_fails():
    src = DRAFT.read_text(encoding="utf-8")
    early = '    t2_early_notes.merge(OUT, {"fixed_bodies": FIXED_PLAN}, "fixed_bodies", guard_only=CAMERA_GUARD_ONLY)  # written as soon as it is planned\n'
    assert src.count(early) == 1
    mutated = src.replace(early, "")
    assert any("fixed bodies are not written early" in v for v in lifecycle_violations(mutated))
