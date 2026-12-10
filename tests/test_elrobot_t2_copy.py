# SPDX-License-Identifier: Apache-2.0
"""The T2 copy checker (scripts/elrobot/twoarm/check_t2_copy.py), on a synthetic copy built from the real T1 copy and the real table.

The synthetic copy: C blocks byte for byte; B blocks changed by one line; M blocks a call of their first symbol; I and D blocks absent; the
lines outside the blocks as T1 has them. On the real table that copy has 71 C + B blocks, so the check's only failure is the cap of 60; the
tests lift the cap where they check other rules.
"""

import sys
from pathlib import Path

import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import check_t2_copy as CK  # noqa: E402

needs = pytest.mark.skipif(not (CK.T1_COPY.exists() and CK.TABLE.exists()), reason="the T1 copy or the table is not here")


def _t1_and_rows():
    t1_lines = CK.T1_COPY.read_text(encoding="utf-8").splitlines()
    rows, _sha = CK.parse_table(CK.TABLE.read_text(encoding="utf-8"))
    return t1_lines, rows


def _synthetic(t1_lines, rows, change_m=None, change_c=None, add=None, outside_edit=None):
    """A T2 copy from the table: C spans verbatim; B spans changed by one line; M spans a call of their first symbol (at the span's own
    indentation); O-B lines edited; I and D spans absent; every other T1 line as it is."""
    spans = CK.table_spans(CK.TABLE.read_text(encoding="utf-8"))
    verdict = {n: (v, b) for _no, n, v, b in rows}
    owner = {}
    for name, (s_, e_) in spans.items():
        for k in range(s_, e_ + 1):
            owner[k] = name
    out, i = [], 1
    while i <= len(t1_lines):
        name = owner.get(i)
        if name is None:
            line = t1_lines[i - 1]
            out.append(line if not (outside_edit and outside_edit[0] == i) else outside_edit[1])
            i += 1
            continue
        s_, e_ = spans[name]
        v, basis = verdict[name]
        if v == "C":
            out += [CK.BEGIN + name + " ---"] + [l for l in t1_lines[s_ - 1:e_] if not (l.strip().startswith(CK.BEGIN) or l.strip().startswith(CK.END))] + [CK.END + name + " ---"]
            if change_c and change_c == name:
                out[-2] = out[-2] + " "
        elif v == "B":
            if name.startswith("O "):
                first = t1_lines[s_ - 1]
                changed = first.replace("cuc, ", "", 1)
                body = [changed] if changed != first else [first, "    # the T2 change: one line"]  # a B block with no 'cuc, ' still changes by a line
                out += [CK.BEGIN + name + " ---"] + body + [CK.END + name + " ---"]
            else:
                body = [l for l in t1_lines[s_ - 1:e_] if not (l.strip().startswith(CK.BEGIN) or l.strip().startswith(CK.END))]
                out += [CK.BEGIN + name + " ---"] + body + ["    # the T2 change: one line", CK.END + name + " ---"]
        elif v == "M":
            sym = CK.parse_symbols(basis)[0].partition(".")[2]
            first = next(l for l in t1_lines[s_ - 1:e_] if l.strip() and not l.strip().startswith("#") and not l.strip().startswith("# ---"))
            indent = first[: len(first) - len(first.lstrip())]
            code = [f"{indent}_call = {sym}  # the module call"]
            if change_m and change_m[0] == name:
                code = change_m[1]
            out += [CK.BEGIN + name + " ---"] + code + [CK.END + name + " ---"]
        i = e_ + 1
    if add:
        out += add
    return out


def _check(t1, t2, rows):
    return CK.check(t1, t2, rows, CK.table_spans(CK.TABLE.read_text(encoding="utf-8")))


def _not_boundary(failures):
    """The failures that are not the statement rule or the parse (each has its own test); the synthetic copy keeps every B block, so it does not parse."""
    return [f for f in failures if "cuts a statement" not in f and "does not parse" not in f]


def _counts_of(rows):
    return {v: sum(1 for _n, _nm, vv, _b in rows if vv == v) for v in "CBMID"}


@needs
def test_the_real_table_counts_and_the_synthetic_copy_fails_only_the_cap():
    t1, rows = _t1_and_rows()
    assert _counts_of(rows) == {"C": 18, "B": 31, "M": 13, "I": 1, "D": 62}  # the six record blocks of the T1 copy are D; 91 (the record call) is M; 118 (the ports) and 119 (the tick loop) are B since the first-tick note and the start/stop lines (over the M limit of 15); 148 (the knife start facts, an outside edit) is B
    failures, diffs, counts = _check(t1, _synthetic(t1, rows), rows)
    assert _not_boundary(failures) == []  # 49 C + B blocks: under the cap of 60
    assert sorted({f.split("'")[1] for f in failures if "cuts a statement" in f}) == []  # no statement cut by a non-C block on the table
    assert counts["copy"] == 49 and counts["M"] == 13
    # every B block has a diff in the report, and only B blocks do (checked against the rows: 27 of each, no M row, no demotion)
    assert {k for k in diffs if k != "__demoted__"} == {n for _no, n, v, _b in rows if v == "B"}
    assert len([k for k in diffs if k != "__demoted__"]) == counts["B"] == 31


@needs
def test_with_the_cap_lifted_the_synthetic_copy_passes(monkeypatch):
    monkeypatch.setattr(CK, "COPY_CAP", 100)
    t1, rows = _t1_and_rows()
    failures, _diffs, _counts = _check(t1, _synthetic(t1, rows), rows)
    assert _not_boundary(failures) == []


@needs
def test_an_m_body_with_no_reference_to_its_symbol_counts_as_b(monkeypatch):
    monkeypatch.setattr(CK, "COPY_CAP", 100)
    t1, rows = _t1_and_rows()
    m_name = next(n for _no, n, v, _b in rows if v == "M")
    t2 = _synthetic(t1, rows, change_m=(m_name, ["    _call = 1  # no call"]))
    failures, _d, counts = _check(t1, t2, rows)
    assert _not_boundary(failures) == [] and counts["M"] == 12 and counts["B"] == 32  # the demoted M counts as B on top of the 31 B rows


@needs
def test_an_m_body_longer_than_fifteen_code_lines_counts_as_b(monkeypatch):
    monkeypatch.setattr(CK, "COPY_CAP", 100)
    t1, rows = _t1_and_rows()
    m_name, m_basis = next((n, b) for _no, n, v, b in rows if v == "M")
    sym = CK.parse_symbols(m_basis)[0].partition(".")[2]
    long_body = [f"    _call = {sym}  # the module call"] + [f"    x{k} = {k}" for k in range(15)]  # 16 code lines
    failures, _d, counts = _check(t1, _synthetic(t1, rows, change_m=(m_name, long_body)), rows)
    assert _not_boundary(failures) == [] and counts["M"] == 12


@needs
def test_comments_and_blank_lines_do_not_count_toward_the_limit(monkeypatch):
    monkeypatch.setattr(CK, "COPY_CAP", 100)
    t1, rows = _t1_and_rows()
    m_name, m_basis = next((n, b) for _no, n, v, b in rows if v == "M")
    sym = CK.parse_symbols(m_basis)[0].partition(".")[2]
    body = [f"    _call = {sym}  # the module call"] + [f"    # note {k}" for k in range(20)] + [""] * 5 + [f"    x{k} = {k}" for k in range(14)]
    failures, _d, counts = _check(t1, _synthetic(t1, rows, change_m=(m_name, body)), rows)
    assert _not_boundary(failures) == [] and counts["M"] == 13  # 15 code lines: at the limit


@needs
def test_a_changed_c_block_fails(monkeypatch):
    monkeypatch.setattr(CK, "COPY_CAP", 100)
    t1, rows = _t1_and_rows()
    c_name = next(n for _no, n, v, _b in rows if v == "C")
    failures, _d, _c = _check(t1, _synthetic(t1, rows, change_c=c_name), rows)
    assert any("(C)" in f and "differs" in f for f in failures)


@needs
def test_a_d_block_left_in_fails(monkeypatch):
    monkeypatch.setattr(CK, "COPY_CAP", 100)
    t1, rows = _t1_and_rows()
    d_name = next(n for _no, n, v, _b in rows if v == "D")
    t1_lines = t1
    i = next(k for k, l in enumerate(t1_lines) if l.strip() == f"{CK.BEGIN}{d_name} ---")
    j = next(k for k in range(i, len(t1_lines)) if t1_lines[k].strip() == f"{CK.END}{d_name} ---")
    failures, _d, _c = _check(t1, _synthetic(t1, rows, add=t1_lines[i:j + 1]), rows)
    assert any("(D)" in f and "still in the copy" in f for f in failures)


@needs
def test_a_changed_line_outside_the_blocks_fails(monkeypatch):
    monkeypatch.setattr(CK, "COPY_CAP", 100)
    t1, rows = _t1_and_rows()
    outside = next(k for k, l in enumerate(t1) if not l.strip().startswith(CK.BEGIN) and l.strip() and not l.strip().startswith("#")
                   and not any(b for b in []))
    failures, _d, _c = _check(t1, _synthetic(t1, rows, outside_edit=(outside, t1[outside] + "  # changed")), rows)
    assert any("outside the blocks differ" in f for f in failures)


@needs
def test_a_symbol_the_module_does_not_define_is_refused(monkeypatch):
    monkeypatch.setattr(CK, "COPY_CAP", 100)
    t1, rows = _t1_and_rows()
    bad = [(no, n, v, b.replace("t2_layout.load_t2_layout", "t2_layout.no_such_function")) if n == next(
        m for _no, m, vv, _b in rows if vv == "M" and "t2_layout" in _b) else (no, n, v, b) for no, n, v, b in rows]
    failures, _d, _c = _check(t1, _synthetic(t1, rows), bad)
    assert any("no_such_function" in f and "does not exist" in f for f in failures)


def test_a_function_defined_inside_another_is_not_a_top_level_symbol(tmp_path):
    f = tmp_path / "m.py"
    f.write_text("def outer():\n    def inner():\n        pass\n    return inner\n\nX = 1\n")
    names = CK.top_level_names(f)
    assert "outer" in names and "X" in names and "inner" not in names


@needs
def test_the_copy_cap_fails_below_its_count_and_passes_at_it(monkeypatch):
    t1, rows = _t1_and_rows()
    monkeypatch.setattr(CK, "COPY_CAP", 49)  # the copy holds 49 C + B blocks now (the scene is one module call, row 114; the record is one, row 91)
    failures, _d, _c = _check(t1, _synthetic(t1, rows), rows)
    assert not any("cap" in f for f in failures)
    monkeypatch.setattr(CK, "COPY_CAP", 48)
    failures, _d, _c = _check(t1, _synthetic(t1, rows), rows)
    assert any("49 C + B" in f for f in failures)


@needs
def test_a_t1_file_other_than_the_table_was_written_against_stops_the_check(tmp_path):
    t1, rows = _t1_and_rows()
    t2 = tmp_path / "episode_t2.py"
    t2.write_text("\n".join(_synthetic(t1, rows)) + "\n")
    other = tmp_path / "episode_tofu.py"
    other.write_text("# a different T1\n")
    with pytest.raises(CK.CopyCheckError, match="written against"):
        CK.run(t2, t1_path=other, table_path=CK.TABLE)


def test_a_table_without_a_sha_stops_the_check():
    with pytest.raises(CK.CopyCheckError):
        CK.parse_table("| 1 | 1-2 | x | C | y |\n")


DRAFT = CK.TWOARM / "episode_t2.py" if hasattr(CK, "TWOARM") else Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm" / "episode_t2.py"


@needs
def test_the_draft_copy_passes_every_structural_check_at_49_blocks_under_the_cap():
    """The copy (episode_t2.py) passes the checker: 49 C + B blocks, under the cap of 60, and block 91 is one call to t2_finish (M). What the
    checker does not read is the names the call uses that nothing defines yet (run_setup, run_slice_mm): the F821 approximation reads those."""
    if not DRAFT.exists():
        pytest.skip("the draft copy is not here")
    failures, diffs, counts = CK.run(DRAFT)
    assert failures == [], failures
    assert counts["copy"] == 49 and counts["B"] == 31 and counts["C"] == 18


def test_the_draft_copy_parses():
    import ast
    if not DRAFT.exists():
        pytest.skip("the draft copy is not here")
    ast.parse(DRAFT.read_text(encoding="utf-8"))


@needs
def test_the_statement_rule_flags_nothing_on_the_table_after_the_span_fixes():
    lines = CK.T1_COPY.read_text(encoding="utf-8").splitlines()
    spans = CK.table_spans(CK.TABLE.read_text(encoding="utf-8"))
    rows, _ = CK.parse_table(CK.TABLE.read_text(encoding="utf-8"))
    verdicts = {n: v for _no, n, v, _b in rows}
    assert CK.boundary_violations(lines, spans, verdicts) == []  # the wrist dicts and the kp blocks now end on whole statements


@needs
def test_pulling_a_boundary_back_one_line_is_flagged_for_blocks_24_and_91():
    lines = CK.T1_COPY.read_text(encoding="utf-8").splitlines()
    spans = CK.table_spans(CK.TABLE.read_text(encoding="utf-8"))
    pulled = dict(spans, **{"tofu box object": (spans["tofu box object"][0], spans["tofu box object"][1] - 1)})
    assert "tofu box object" in {n for n, _w, _r in CK.boundary_violations(lines, pulled)}
    pulled = dict(spans, **{"episode record": (spans["episode record"][0], spans["episode record"][1] - 1)})
    assert "episode record" in {n for n, _w, _r in CK.boundary_violations(lines, pulled)}


# ---- the C exemption: a C block that cuts a statement is harmless only when the statement's other lines are C or outside lines

@needs
def test_a_c_block_cutting_a_statement_passes_when_its_neighbour_is_outside():
    t1 = CK.T1_COPY.read_text(encoding="utf-8").splitlines()
    rows, _ = CK.parse_table(CK.TABLE.read_text(encoding="utf-8"))
    spans = CK.table_spans(CK.TABLE.read_text(encoding="utf-8"))
    spans = dict(spans, **{"right kp target": (1404, 1406)})  # the statement runs to 1407: a line outside every block
    body = CK.t1_blocks(t1, spans)
    assert CK.c_adjacency_failures(t1, spans, rows, body, {"right kp target": body["right kp target"]}) == []


@needs
def test_a_c_block_cutting_a_statement_fails_when_its_neighbour_is_d_or_m():
    t1 = CK.T1_COPY.read_text(encoding="utf-8").splitlines()
    rows, _ = CK.parse_table(CK.TABLE.read_text(encoding="utf-8"))
    spans = dict(CK.table_spans(CK.TABLE.read_text(encoding="utf-8")), **{"right kp target": (1404, 1406), "neighbour": (1407, 1407)})
    body = CK.t1_blocks(t1, spans)
    for verdict in ("D", "M"):
        rows2 = rows + [(999, "neighbour", verdict, "test")]
        fails = CK.c_adjacency_failures(t1, spans, rows2, body, {"right kp target": body["right kp target"]})
        assert any("right kp target" in f and "neighbour" in f for f in fails), verdict


@needs
def test_a_c_block_cutting_a_statement_fails_for_a_changed_b_neighbour_and_passes_for_an_unchanged_one():
    t1 = CK.T1_COPY.read_text(encoding="utf-8").splitlines()
    rows, _ = CK.parse_table(CK.TABLE.read_text(encoding="utf-8"))
    spans = dict(CK.table_spans(CK.TABLE.read_text(encoding="utf-8")), **{"right kp target": (1404, 1406), "neighbour": (1407, 1407)})
    body = CK.t1_blocks(t1, spans)
    rows2 = rows + [(999, "neighbour", "B", "test")]
    changed = CK.c_adjacency_failures(t1, spans, rows2, body, {"right kp target": body["right kp target"], "neighbour": ["changed"]})
    assert any("changed line" in f and "neighbour" in f for f in changed)
    unchanged = CK.c_adjacency_failures(t1, spans, rows2, body, {"right kp target": body["right kp target"], "neighbour": body["neighbour"]})
    assert unchanged == []



@needs
def test_the_jaw_touch_function_is_wholly_inside_its_block_so_no_return_is_left_outside():
    """Block 66 (tofu box contact, D) covers the whole of T1's jaw_touch_cuc, including its return at T1 line 1593. The draft once kept that return
    after capture's return (an unreachable line that used a name no block defined), because the block stopped one line short."""
    start, end = CK.table_spans(CK.TABLE.read_text(encoding="utf-8"))["tofu box contact"]
    assert start <= 1587 and end >= 1593, (start, end)
    if not DRAFT.exists():
        pytest.skip("the draft copy is not here")
    assert "        return np.array(out)" not in DRAFT.read_text(encoding="utf-8").split("\n")  # the orphan is gone from the copy


@needs
def test_the_copy_passes_the_per_step_readings_port_to_make_ports():
    """The copy's ports carry the per-step readings (arm contacts 5b and 5c, knife contacts 5d, the blade's low point): built by the factory from the
    arms' links, the knife's root link, the knife pose, the physics step and the background names of the scene, and passed as step_readings. The
    run's readings then reach the record through the loop's result (block 91's loop=ticks_result)."""
    text = DRAFT.read_text(encoding="utf-8")
    assert "t2_run_readings.make_step_readings(" in text
    assert "left_links=left.links, right_links=right.links, knife_link=knife.root_link" in text
    assert 'phys_dt_s=time_base_rec["physics_dt_s"]' in text and "background_names=t2_run_readings.background_names_of(t2_scene_apply.edited_scene(layout_pinned[0])[0])" in text
    assert "step_readings=step_readings)" in text


@needs
def test_the_copy_moves_the_rig_frame_to_the_kitchen_where_the_sim_is_kitchen():
    """The copy's rig-frame values (the press point, the board centre, the plan's left tool, the kinematic arm poses, the blade low's plane) meet the
    simulator's kitchen frame only after rig.point or the shift; each use keeps its conversion (text checks: a mutant that drops one fails)."""
    text = DRAFT.read_text(encoding="utf-8")
    assert "frame_points = np.vstack([rig.point(frame_points[:5]), frame_points[5:]])" in text
    assert "board_centre_k = rig.point(BOARD_CENTRE)" in text
    assert "rig.point(tofu_plan.left_tool(kin_robot, q_press_plan)[0])" in text
    assert "shift_k[:3, 3] = rig.t" in text and "shift_k @ K" in text
    assert "board_top_z=t2_runtime.BOARD_TOP_P3_KITCHEN_M" in text
    assert "knife_blade.lowest_above_board_mm(KNIFE_BLADE_KFRAME, mat(p, q), t2_runtime.BOARD_TOP_P3_KITCHEN_M)" in text
    assert "board_physx_top=lambda: board_top_start_mm" in text
