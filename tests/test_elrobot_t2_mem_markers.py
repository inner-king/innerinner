# SPDX-License-Identifier: Apache-2.0
"""The memory markers (scripts/elrobot/twoarm/t2_mem.py): the RSS read from /proc/self/status and the marker line, on CPU.

The markers are printed as ``t2-mem: <block name> rss_mb=<integer>``; a read that fails prints -1 and the run goes on. The phase markers
(``t2-phase:``) and their test are separate and unchanged.
"""

import io
import sys
from pathlib import Path

import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import t2_mem as M  # noqa: E402


def test_the_rss_of_this_process_is_a_positive_whole_number_of_mb():
    value = M.rss_mb()
    assert isinstance(value, int) and value > 0, value


def test_the_rss_is_the_vmrss_line_in_kb_divided_by_1024_and_rounded_down(tmp_path):
    status = tmp_path / "status"
    status.write_text("Name:\tpython\nVmPeak:\t  999999 kB\nVmRSS:\t   2097151 kB\nThreads:\t1\n", encoding="utf-8")
    assert M.rss_mb(str(status)) == 2047  # 2097151 // 1024


def test_a_status_file_with_no_vmrss_line_gives_minus_one(tmp_path):
    status = tmp_path / "status"
    status.write_text("Name:\tpython\nVmPeak:\t  999999 kB\n", encoding="utf-8")
    assert M.rss_mb(str(status)) == -1


def test_an_unreadable_status_gives_minus_one_and_does_not_raise(tmp_path):
    assert M.rss_mb(str(tmp_path / "missing_status")) == -1


def test_a_marker_line_has_the_name_and_an_integer_and_is_printed_flushed(tmp_path):
    status = tmp_path / "status"
    status.write_text("VmRSS:\t   4194304 kB\n", encoding="utf-8")
    out = io.StringIO()
    value = M.mark("robots placed", path=str(status), out=out)
    assert value == 4096
    assert out.getvalue() == "t2-mem: robots placed rss_mb=4096\n"


def test_a_marker_on_a_failed_read_prints_minus_one_and_returns_it(tmp_path):
    out = io.StringIO()
    assert M.mark("tick loop", path=str(tmp_path / "missing"), out=out) == -1
    assert out.getvalue() == "t2-mem: tick loop rss_mb=-1\n"


@pytest.mark.parametrize("name", ["gripper", "robots placed"])
def test_the_marker_prefix_is_not_the_phase_prefix(name):
    """The phase markers' test counts only ``t2-phase:`` lines: a memory marker must never be one of them."""
    out = io.StringIO()
    M.mark(name, path=str(Path(__file__)), out=out)
    assert out.getvalue().startswith("t2-mem: ") and not out.getvalue().startswith("t2-phase:")


DRAFT = TWOARM / "episode_t2.py"

#: The memory markers of the draft, in the order the run reaches them (the names are the marker's first argument, f-string fields in braces).
EXPECTED_MARKERS = [
    "robots placed",
    "after scene refresh",
    "after knife contacts",
    "after left kp, gear, IK",
    "after park check",
    "after park physics (30 steps)",
    "after front camera search",
    "after plan read",
    "after wrist mounts",
    "after left gear start",
    "read_surfaces before",
    "read_surfaces after tris={t2_mem.triangles(guard_soups)}",
    "check_variant {guard_key} before steps={len(guard_poses)}",
    "check_variant {guard_key} after",
    "guard json written",
    "before shutdown (guard only)",
    "start settle done",
    "tick loop starting",
    "tick loop ended",
    "finish done",
    "before shutdown (normal end)",
]


def _marker_name(node):
    import ast
    if isinstance(node, ast.Constant):
        return node.value
    return "".join(v.value if isinstance(v, ast.Constant) else "{" + ast.unparse(v.value) + "}" for v in node.values)


def _mark_calls():
    import ast
    tree = ast.parse(DRAFT.read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and isinstance(n.func.value, ast.Name) and n.func.value.id == "t2_mem" and n.func.attr == "mark"]
    return sorted(calls, key=lambda c: c.lineno)


def test_the_draft_has_the_memory_markers_in_the_order_the_run_reaches_them():
    calls = _mark_calls()
    assert [_marker_name(c.args[0]) for c in calls] == EXPECTED_MARKERS


def test_each_marker_is_a_bare_statement_with_one_argument_and_the_module_is_imported_in_main():
    import ast
    tree = ast.parse(DRAFT.read_text(encoding="utf-8"))
    main = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main"][0]
    imports = [n for n in ast.walk(main) if isinstance(n, ast.Import) and any(a.name == "t2_mem" for a in n.names)]
    assert len(imports) == 1, "the draft imports t2_mem once, inside main"
    statements = {id(s.value) for s in ast.walk(tree) if isinstance(s, ast.Expr)}
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and isinstance(n.func.value, ast.Name) and n.func.value.id == "t2_mem" and n.func.attr == "mark"]
    assert calls, "the draft has memory markers"
    for c in calls:
        assert id(c) in statements and len(c.args) == 1 and not c.keywords, f"line {c.lineno}: a marker is one statement with one argument"
