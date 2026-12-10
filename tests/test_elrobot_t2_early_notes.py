# SPDX-License-Identifier: Apache-2.0
"""The early run notes (scripts/elrobot/twoarm/t2_early_notes.py and their call sites in episode_t2.py main()).

Why: the G1 items and each kept-prop pose record reach run_notes.json as soon as they are read, so a run that stops later keeps them. The checks:
the merge keeps the file's other keys (the provenance written before), writes nothing in a guard-only run or without a folder, names a failed write
and goes on, and starts again on a corrupt file; and in the draft, each kept-prop record is merged right after its check, the start G1 group is
merged before the tick loop and the after-loop group after it, and every merge says whether the run is guard-only.
"""

import ast
import json
import sys
from pathlib import Path

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
DRAFT = TWOARM / "episode_t2.py"
sys.path.insert(0, str(TWOARM))
import t2_early_notes as N  # noqa: E402

LABELS = ["after the first physics step", "before the camera guard", "after the start settle"]


def _main(tree):
    return [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main"][0]


def _calls(node, name):
    return sorted((n for n in ast.walk(node) if isinstance(n, ast.Call) and ast.unparse(n.func) == name), key=lambda c: c.lineno)


def early_notes_violations(src):
    """The ways the draft's early notes fail their placement rules; an empty list passes. Pure: the source is read, not run."""
    out = []
    main = _main(ast.parse(src))
    merges = _calls(main, "t2_early_notes.merge")
    checks = _calls(main, "t2_scene_apply.check_kept_poses")
    if len(checks) != len(LABELS):
        out.append(f"expected {len(LABELS)} kept-prop checks, found {len(checks)}")
    for c in checks:
        label = c.args[2].value if len(c.args) > 2 and isinstance(c.args[2], ast.Constant) else None
        matching = [m for m in merges if len(m.args) >= 3 and isinstance(m.args[2], ast.Constant) and label and label in m.args[2].value
                    and "kept_poses" in ast.unparse(m.args[1])]
        if not matching:
            out.append(f"no early merge of the kept-prop record for {label!r}")
        elif min(m.lineno for m in matching) < c.lineno:
            out.append(f"the early merge for {label!r} comes before its check")
    start = [m for m in merges if len(m.args) >= 3 and isinstance(m.args[2], ast.Constant) and m.args[2].value == "g1 start items"]
    gpu = [m for m in merges if len(m.args) >= 3 and isinstance(m.args[2], ast.Constant) and m.args[2].value == "g1 after the tick loop"]
    loop = _calls(main, "t2_episode_loop.run_episode_loop")
    if len(start) != 1 or len(gpu) != 1:
        out.append(f"expected one start G1 merge and one after-loop G1 merge, found {len(start)} and {len(gpu)}")
    elif not loop:
        out.append("the tick loop call is not in main()")
    else:
        if not start[0].lineno < loop[0].lineno:
            out.append("the start G1 merge is not before the tick loop")
        if not gpu[0].lineno > loop[0].lineno:
            out.append("the after-loop G1 merge is not after the tick loop")
    if len(_calls(main, "t2_run_readings.g1_record")) != 2:
        out.append("the G1 items are read in two groups (start and after the loop), in main()")
    for m in merges:
        if not any(k.arg == "guard_only" for k in m.keywords):
            out.append(f"the merge at line {m.lineno} does not say whether the run is guard-only")
    if not any(isinstance(n, ast.Import) and any(a.name == "t2_early_notes" for a in n.names) for n in ast.walk(main)):
        out.append("main() does not import t2_early_notes")
    return out


def test_the_draft_writes_each_early_note_in_its_place():
    assert early_notes_violations(DRAFT.read_text(encoding="utf-8")) == []


def test_a_kept_prop_merge_moved_before_its_check_fails():
    src = DRAFT.read_text(encoding="utf-8")
    merge_line = '    t2_early_notes.merge(OUT, {"kept_poses": KEPT_POSE_RECORD}, "kept_poses before the camera guard", guard_only=CAMERA_GUARD_ONLY)\n'
    assert src.count(merge_line) == 1
    check_line = '    KEPT_POSE_RECORD["before the camera guard"] = t2_scene_apply.check_kept_poses(scene, FIXED_PLAN, "before the camera guard")\n'
    assert src.count(check_line) == 1
    mutated = src.replace(merge_line, "").replace(check_line, merge_line + check_line)
    assert any("before its check" in v for v in early_notes_violations(mutated))


def test_a_start_g1_merge_after_the_tick_loop_fails():
    src = DRAFT.read_text(encoding="utf-8")
    start = '    t2_early_notes.merge(OUT, {"g1": g1, "g1_errors": g1_errors}, "g1 start items", guard_only=CAMERA_GUARD_ONLY)'
    lines = src.split("\n")
    idx = [i for i, ln in enumerate(lines) if ln == start]
    assert len(idx) == 1
    line = lines.pop(idx[0])
    # the mutant moves the start group's write after the loop's try block (at the top level of main, after the loop's finally)
    i_after = next(i for i, ln in enumerate(lines) if ln == "    gpu_wall_s = wall_clock.perf_counter() - wall_t0")
    lines.insert(i_after, line)
    assert any("not before the tick loop" in v for v in early_notes_violations("\n".join(lines)))


def test_a_merge_without_the_guard_only_flag_fails():
    src = DRAFT.read_text(encoding="utf-8")
    mutated = src.replace('"kept_poses after the start settle", guard_only=CAMERA_GUARD_ONLY)', '"kept_poses after the start settle")')
    assert mutated != src
    assert any("guard-only" in v for v in early_notes_violations(mutated))


def test_the_merge_keeps_the_other_keys_and_writes_the_marker(tmp_path, capsys):
    (tmp_path / "run_notes.json").write_text(json.dumps({"provenance": {"x": 1}}), encoding="utf-8")
    assert N.merge(tmp_path, {"g1": {"a": 1.5}, "g1_errors": {}}, "g1 start items") is True
    body = json.loads((tmp_path / "run_notes.json").read_text(encoding="utf-8"))
    assert body == {"provenance": {"x": 1}, "g1": {"a": 1.5}, "g1_errors": {}}
    assert "t2-notes: g1 start items written" in capsys.readouterr().out
    assert not (tmp_path / "run_notes.json.tmp").exists()


def test_a_guard_only_run_or_no_folder_writes_nothing(tmp_path):
    assert N.merge(tmp_path, {"g1": {}}, "g1", guard_only=True) is False
    assert N.merge(None, {"g1": {}}, "g1") is False
    assert not (tmp_path / "run_notes.json").exists()


def test_a_failed_write_is_named_and_the_run_goes_on(tmp_path, capsys):
    blocker = tmp_path / "blocker"
    blocker.write_text("a file where the folder should be", encoding="utf-8")
    assert N.merge(blocker, {"g1": {}}, "g1 start items") is False
    assert "t2-notes: g1 start items not written" in capsys.readouterr().out


def test_a_corrupt_file_starts_again_and_says_so(tmp_path, capsys):
    (tmp_path / "run_notes.json").write_text("{not json", encoding="utf-8")
    assert N.merge(tmp_path, {"kept_poses": {}}, "kept_poses after the start settle") is True
    assert json.loads((tmp_path / "run_notes.json").read_text(encoding="utf-8")) == {"kept_poses": {}}
    assert "the notes start again" in capsys.readouterr().out
