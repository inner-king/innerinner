# SPDX-License-Identifier: Apache-2.0
"""The provenance is written as soon as the solver files are confirmed, and again at the end (scripts/elrobot/twoarm/episode_t2.py,
t2_start_guard.write_provenance_record).

Why: a run that stops after the imports (the knife's refusal, a crash in the robots' placement) used to leave no record of the solver files it
loaded. The early write is the statement right after confirm_after_kit; a guard-only run replaces its file at the end with the same writer.
"""

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TWOARM = ROOT / "scripts" / "elrobot" / "twoarm"
COPY = TWOARM / "episode_t2.py"
sys.path.insert(0, str(TWOARM))
import t2_start_guard as G  # noqa: E402


def _main():
    mains = [n for n in ast.parse(COPY.read_text(encoding="utf-8")).body if isinstance(n, ast.FunctionDef) and n.name == "main"]
    assert len(mains) == 1
    return mains[0]


def test_the_early_write_is_the_statement_right_after_the_confirmation_and_names_the_same_folders():
    main = _main()
    idx = [i for i, s in enumerate(main.body) if isinstance(s, ast.Expr) and isinstance(s.value, ast.Call)
           and ast.unparse(s.value.func) == "t2_start_guard.confirm_after_kit"]
    assert len(idx) == 1
    nxt = main.body[idx[0] + 1]
    assert isinstance(nxt, ast.Expr) and ast.unparse(nxt.value.func) == "t2_start_guard.write_provenance_record"
    assert [ast.unparse(a) for a in nxt.value.args[:4]] == ["CAMERA_GUARD_ONLY", "OUT_DIR", "OUT", "NAME"]


def test_the_guard_only_run_replaces_its_record_at_the_end_with_the_same_writer_and_has_no_second_path():
    source = COPY.read_text(encoding="utf-8")
    assert "prov_json" not in source, "the guard-only record has one writer (write_provenance_record), not a second path"
    calls = [n for n in ast.walk(_main()) if isinstance(n, ast.Call) and ast.unparse(n.func) == "t2_start_guard.write_provenance_record"]
    assert [ast.unparse(c.args[0]) for c in calls] == ["CAMERA_GUARD_ONLY", "True"], "one early write, one guard-only replacement"


def test_a_guard_only_record_is_written_to_the_output_folder_under_its_name(tmp_path):
    record = {"simfoundry": {"solver": {"simfoundry/cutting/mpm.py": {"loaded": "x"}}}}
    out_dir = tmp_path / "t2_v1"
    assert G.write_provenance_record(True, out_dir, out_dir / "NAME", "NAME", record) is True
    assert json.loads((out_dir / "provenance_NAME.json").read_text(encoding="utf-8")) == record


def test_a_full_run_writes_its_record_under_provenance_in_its_run_notes(tmp_path):
    record = {"simfoundry": {"solver": {}}}
    run_dir = tmp_path / "t2_v1" / "NAME"
    assert G.write_provenance_record(False, tmp_path / "t2_v1", run_dir, "NAME", record) is True
    assert json.loads((run_dir / "run_notes.json").read_text(encoding="utf-8")) == {"provenance": record}


def test_a_failed_write_is_printed_with_its_path_and_the_run_goes_on(tmp_path, capsys):
    blocker = tmp_path / "blocker"
    blocker.write_text("a file where the folder should be", encoding="utf-8")
    assert G.write_provenance_record(True, blocker, blocker, "NAME", {"a": 1}) is False
    out = capsys.readouterr().out
    assert "NAME provenance not written to" in out and str(blocker) in out
