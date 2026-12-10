# SPDX-License-Identifier: Apache-2.0
"""The start provenance of a T2 run (scripts/elrobot/twoarm: t2_start_guard, episode_t2.py): the solver files the run loads are under the worktree
and have the pinned md5, checked before OmniGibson is imported, and the record keeps them.

The pins are the md5s of the solver files at the commit that carries them. When one of those files changes, its pin is updated on purpose, in the
same commit: the first test below is what says so. The copy is read from its syntax tree: the guard call sits after the simfoundry import and
before the omnigibson import, and the notes carry the provenance key.
"""

import ast, os
import hashlib
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TWOARM = ROOT / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import t2_start_guard as G  # noqa: E402

COPY = TWOARM / "episode_t2.py"


def _record(root, **changes):
    """A provenance record with every pinned solver file under ``root`` and its pinned md5 (``changes`` edit one file's entry)."""
    solver = {rel: {"module": rel[:-3].replace("/", "."), "file": str(root / rel), "md5": pin} for rel, pin in G.SOLVER_PINS.items()}
    for rel, edit in changes.items():
        solver[rel] = {**solver[rel], **edit}
    return {"worktree": str(root), "package": str(root / "simfoundry" / "__init__.py"), "solver": solver}


def test_the_pinned_solver_files_of_this_tree_have_the_pinned_md5():
    for rel, pin in G.SOLVER_PINS.items():
        md5 = hashlib.md5((ROOT / rel).read_bytes()).hexdigest()
        assert md5 == pin, (f"{rel}: md5 {md5} in this tree, pinned {pin}. A solver file changed: that changes the physics, so its pin in "
                            "SOLVER_PINS is updated on purpose, in the same commit")


def test_the_run_loads_each_solver_file_from_this_worktree_and_the_check_passes():
    prov = G.provenance(ROOT)
    assert set(prov["solver"]) == set(G.SOLVER_PINS)
    for rel, entry in prov["solver"].items():
        assert Path(entry["file"]).resolve().is_relative_to(ROOT.resolve()), (rel, entry["file"])
        assert entry["md5"] == G.SOLVER_PINS[rel]
    assert G.check(prov, G.SOLVER_PINS, ROOT) is None


def test_a_solver_file_loaded_from_outside_the_worktree_is_refused_by_name_and_path():
    outside = "/tmp/old_clone/simfoundry/cutting/mpm.py"  # scrub-induced: any path outside the worktree (it was the old clone's, an absolute path)
    with pytest.raises(SystemExit) as exc:
        G.check(_record(ROOT, **{"simfoundry/cutting/mpm.py": {"file": outside}}), G.SOLVER_PINS, ROOT)
    message = str(exc.value.code)
    assert message.startswith("refused:") and "simfoundry/cutting/mpm.py" in message and outside in message and "not under the worktree" in message


def test_a_solver_file_with_another_md5_is_refused_with_both_values():
    rel = "simfoundry/cutting/two_tool_cosim.py"
    with pytest.raises(SystemExit) as exc:
        G.check(_record(ROOT, **{rel: {"md5": "0" * 32}}), G.SOLVER_PINS, ROOT)
    message = str(exc.value.code)
    assert rel in message and "0" * 32 in message and G.SOLVER_PINS[rel] in message


def test_a_pinned_file_missing_from_the_record_is_refused():
    record = _record(ROOT)
    del record["solver"]["simfoundry/cutting/og_two_tool_cosim.py"]
    with pytest.raises(SystemExit, match="not in the run's provenance record"):
        G.check(record, G.SOLVER_PINS, ROOT)


def test_a_solver_module_that_does_not_import_is_refused_by_name_with_the_error():
    """The default env's old clone has no simfoundry/cutting: the record says so for that file, and the check refuses it by name."""
    record = _record(ROOT, **{"simfoundry/cutting/mpm.py": {"file": None, "md5": None, "error": "ModuleNotFoundError: No module named 'simfoundry.cutting'"}})
    with pytest.raises(SystemExit) as exc:
        G.check(record, G.SOLVER_PINS, ROOT)
    message = str(exc.value.code)
    assert "simfoundry/cutting/mpm.py does not import" in message and "ModuleNotFoundError" in message


def test_a_package_loaded_from_outside_the_worktree_is_refused():
    record = _record(ROOT)
    record["package"] = "/tmp/old_clone/simfoundry/__init__.py"  # scrub-induced: any path outside the worktree
    with pytest.raises(SystemExit, match="simfoundry package is loaded from"):
        G.check(record, G.SOLVER_PINS, ROOT)


def test_omnigibson_is_recorded_not_refused_and_a_missing_head_gives_the_reason(tmp_path):
    assert G.omnigibson_record(None) == {"file": None, "deps_head": None, "reason": "omnigibson is not imported"}
    fake = type("M", (), {})()  # a module without __file__
    assert G.omnigibson_record(fake)["reason"] == "omnigibson has no __file__"
    folder = tmp_path / "pkg"
    folder.mkdir()
    (folder / "__init__.py").write_text("", encoding="utf-8")
    rec = G.omnigibson_record(type("M", (), {"__file__": str(folder / "__init__.py")})())
    assert rec["file"] == str((folder / "__init__.py").resolve()) and rec["deps_head"] is None and rec["reason"]  # not a git repository


def _copy_tree():
    return ast.parse(COPY.read_text(encoding="utf-8"))


def test_the_copy_checks_the_provenance_after_the_simfoundry_import_and_before_the_omnigibson_import():
    tree = _copy_tree()
    checks = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "check"
              and isinstance(n.func.value, ast.Name) and n.func.value.id == "t2_start_guard"]
    assert len(checks) == 1
    call = checks[0]
    assert [ast.unparse(a) for a in call.args] == ["PROVENANCE", "t2_start_guard.SOLVER_PINS", "WORKTREE"]
    simfoundry = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Import) and any(a.name == "simfoundry" for a in n.names)]
    omnigibson = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Import) and any(a.name == "omnigibson" for a in n.names)]
    assert simfoundry and min(simfoundry) < call.lineno < min(omnigibson)  # refused before OmniGibson boots


def test_the_copy_keeps_the_provenance_in_the_run_notes():
    tree = _copy_tree()
    notes = [n.value for n in ast.walk(tree) if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "notes" for t in n.targets)]
    assert len(notes) == 1 and isinstance(notes[0], ast.Dict)
    keys = {k.value: v for k, v in zip(notes[0].keys, notes[0].values) if isinstance(k, ast.Constant)}
    assert "provenance" in keys
    assert ast.unparse(keys["provenance"]).startswith("t2_start_guard.run_record(PROVENANCE, WORKTREE, WRIST_MOUNT_PATH, WRIST_MOUNT_SHA256, os.environ, ")


def _stand_ins(monkeypatch, files):
    """Stand-in modules for the four solver names, each with its __file__: the real files are never imported here (their import binds warp)."""
    for rel in G.SOLVER_PINS:
        name = rel[:-3].replace("/", ".")
        mod = types.ModuleType(name)
        mod.__file__ = str(files.get(rel, ROOT / rel))
        monkeypatch.setitem(sys.modules, name, mod)


def test_after_kit_each_solver_module_is_the_file_the_pre_kit_record_names_and_the_record_keeps_it(monkeypatch):
    _stand_ins(monkeypatch, {})
    prov = G.confirm_after_kit(_record(ROOT))
    for rel, entry in prov["solver"].items():
        assert entry["loaded"] == entry["file"] == str((ROOT / rel).resolve()), rel


def test_after_kit_a_solver_module_loaded_from_another_file_is_refused_by_name_and_both_paths(monkeypatch, tmp_path):
    other = tmp_path / "elsewhere" / "mpm.py"
    other.parent.mkdir()
    other.write_text("", encoding="utf-8")
    _stand_ins(monkeypatch, {"simfoundry/cutting/mpm.py": other})
    with pytest.raises(SystemExit) as exc:
        G.confirm_after_kit(_record(ROOT))
    message = str(exc.value.code)
    assert message.startswith("refused: simfoundry.cutting.mpm is loaded from "), message
    assert str(other.resolve()) in message and str((ROOT / "simfoundry/cutting/mpm.py").resolve()) in message
    assert "after Kit started" in message


def test_after_kit_a_solver_module_without_a_pre_kit_file_is_refused(monkeypatch):
    _stand_ins(monkeypatch, {})
    record = _record(ROOT, **{"simfoundry/cutting/two_tool_cosim.py": {"file": None, "md5": None,
                                                                       "error": "ModuleNotFoundError: No module named 'simfoundry.cutting'"}})
    with pytest.raises(SystemExit, match="has no pre-Kit record"):
        G.confirm_after_kit(record)
