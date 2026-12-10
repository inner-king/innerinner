# SPDX-License-Identifier: Apache-2.0
"""The scope check of the T2 copy (scripts/elrobot/twoarm/check_t2_scopes.py), pure AST: a name read before its binding in the same scope,
a name bound nowhere, and the list of names bound only in a branch (for a reviewer, not a verdict).

The planted cases are the crashes the GPU draft had that pyflakes does not see; the others pin the policy (nested functions and lambdas are
read when they run, class bodies are not visible to the functions in them, module globals are defined, a name bound on both branches of
one statement is defined). The real T2 copy must have no scope problem: coder 2's fix for the four crash sites it had (lines 711, 1412, 1432,
1551) is on the head. The T1 copy is the clean contrast."""

import sys
from pathlib import Path

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import check_t2_scopes as S  # noqa: E402


def _src(*lines):
    return "\n".join(lines) + "\n"


def _found(source):
    return [(p.line, p.name, p.kind) for p in S.check_source(source).problems]


def test_a_function_import_that_hides_the_module_name_read_before_it_is_a_problem():
    src = _src("import numpy as np", "def f():", "    x = np.zeros(3)", "    import numpy as np", "    return x, np")
    assert _found(src) == [(3, "np", "import_shadows_module_name")]


def test_a_read_before_a_later_assignment_in_the_same_function_is_a_problem():
    src = _src("def f():", "    y = z + 1", "    z = 2", "    return y, z")
    assert _found(src) == [(2, "z", "used_before_binding")]


def test_a_name_bound_nowhere_is_a_defined_nowhere_problem():
    assert _found(_src("def f():", "    return missing_name")) == [(2, "missing_name", "defined_nowhere")]


def test_a_read_of_a_name_the_enclosing_function_binds_later_is_not_a_problem_in_a_nested_function():
    src = _src("def outer():", "    def inner():", "        return later", "    later = 1", "    return inner()")
    assert _found(src) == []


def test_a_nested_function_reading_a_name_bound_nowhere_is_reported():
    src = _src("def outer():", "    def inner():", "        return nowhere", "    return inner()")
    assert _found(src) == [(3, "nowhere", "defined_nowhere")]


def test_a_name_read_in_the_statement_that_binds_it_is_a_problem_when_it_is_unbound():
    assert _found(_src("def f():", "    total = total + 1", "    return total")) == [(2, "total", "used_before_binding")]


def test_an_augmented_assignment_reads_its_target_before_it_binds():
    assert _found(_src("def f():", "    n += 1", "    n = 0", "    return n")) == [(2, "n", "used_before_binding")]


def test_a_module_level_call_before_its_def_is_a_problem():
    assert _found(_src("run()", "def run():", "    pass")) == [(1, "run", "used_before_binding")]


def test_a_comprehension_target_is_its_own_and_is_not_a_read_of_the_enclosing_scope():
    assert _found(_src("def f():", "    return [i for i in range(3)]")) == []


def test_a_comprehension_first_iterable_is_read_in_the_enclosing_scope_when_it_runs():
    src = _src("def f():", "    r = [x for x in ys]", "    ys = [1]", "    return r")
    assert _found(src) == [(2, "ys", "used_before_binding")]


def test_a_default_argument_of_a_nested_def_is_read_in_the_enclosing_scope_when_the_def_runs():
    src = _src("def outer():", "    def inner(x=later):", "        return x", "    later = 1", "    return inner")
    assert _found(src) == [(2, "later", "used_before_binding")]


def test_a_read_after_a_binding_on_the_same_line_is_not_a_problem():
    assert _found(_src("def f():", "    x = 1; return x")) == []


def test_module_globals_are_defined_in_every_module():
    assert _found(_src("def f():", "    return __file__, __name__")) == []


def test_a_name_declared_global_and_bound_by_one_function_is_defined_for_another():
    src = _src("def set_it():", "    global G", "    G = 1", "def use():", "    return G")
    assert _found(src) == []


def test_a_lambda_reading_a_name_bound_nowhere_is_reported_and_one_reading_its_argument_is_not():
    result = S.check_source(_src("f = lambda: nowhere_name", "g = lambda y: y + 1"))
    assert [(p.line, p.name, p.kind) for p in result.problems] == [(1, "nowhere_name", "defined_nowhere")]


def test_a_class_attribute_is_not_visible_to_a_method_of_its_class():
    src = _src("class C:", "    K = 1", "    def m(self):", "        return K")
    assert _found(src) == [(4, "K", "defined_nowhere")]


def test_a_star_import_makes_the_unknown_names_of_its_module_unchecked_and_says_so():
    result = S.check_source(_src("from os.path import *", "def f():", "    return anything_unknown"))
    assert result.problems == [] and result.star_import_scopes == ["<module>"] and result.skipped_star_reads == 1


def test_a_walrus_binds_in_the_enclosing_scope():
    assert _found(_src("def f(xs):", "    if (n := len(xs)):", "        pass", "    return n")) == []


def test_a_match_capture_bound_before_the_read_is_not_a_problem():
    src = _src("def f(v):", "    match v:", "        case [a]:", "            pass", "    return a")
    assert _found(src) == []


# -- the branch-only list (a reviewer's list, not a verdict) ----------------------------------------------------------------


def test_a_name_bound_only_in_an_if_branch_and_read_is_listed_and_is_not_a_problem():
    result = S.check_source(_src("def f(a):", "    if a:", "        w = 1", "    return w"))
    assert result.problems == []
    assert [(b.scope, b.name) for b in result.branch_only] == [("f", "w")]


def test_a_name_bound_on_both_branches_of_one_if_is_defined_on_every_path_and_is_not_listed():
    src = _src("def f(a):", "    if a:", "        w = 1", "    else:", "        w = 2", "    return w")
    result = S.check_source(src)
    assert result.problems == [] and result.branch_only == []


def test_a_try_import_and_its_except_fallback_binding_the_same_name_are_not_listed():
    src = _src("try:", "    import json as J", "except ImportError:", "    J = None", "print(J)")
    result = S.check_source(src)
    assert result.problems == [] and result.branch_only == []


def test_a_name_bound_only_in_a_for_body_and_read_after_the_loop_is_listed_and_is_not_a_problem():
    # a loop body may run zero times, so after the loop the name may be unbound: a reviewer's item (the crash is UnboundLocalError)
    result = S.check_source(_src("def f(a):", "    for i in a:", "        x = i", "    print(x)"))
    assert result.problems == []
    assert [(b.scope, b.name, b.used_lines) for b in result.branch_only] == [("f", "x", (4,))]


def test_a_name_bound_in_a_while_body_and_read_after_the_loop_is_listed():
    result = S.check_source(_src("def f(n):", "    while n:", "        w = n", "        n -= 1", "    return w"))
    assert [(b.name, b.used_lines) for b in result.branch_only] == [("w", (5,))]


def test_a_match_capture_read_after_the_match_is_listed():
    src = _src("def f(v):", "    match v:", "        case [a]:", "            pass", "    return a")
    result = S.check_source(src)
    assert result.problems == [] and [(b.name, b.used_lines) for b in result.branch_only] == [("a", (5,))]


def test_a_name_bound_by_a_for_body_and_defined_on_both_branches_of_the_next_if_is_not_listed():
    src = _src("def f(a):", "    for i in a:", "        pass", "    if a:", "        y = 1", "    else:", "        y = 2", "    return y")
    result = S.check_source(src)
    assert result.problems == [] and result.branch_only == []


def test_a_branch_only_name_read_only_from_a_nested_function_is_listed_with_that_read():
    src = _src("def outer(a):", "    if a:", "        w = 1", "    def inner():", "        return w", "    return inner")
    result = S.check_source(src)
    assert [(b.scope, b.name, b.used_lines) for b in result.branch_only] == [("outer", "w", (5,))]


# -- the copies ------------------------------------------------------------------------------------------------------


def test_a_global_declared_name_read_before_its_assignment_in_a_function_is_not_a_local_read():
    src = _src("X = 0", "def f():", "    global X", "    print(X)", "    X = 1")
    assert _found(src) == []


def test_a_module_level_global_declaration_leaves_the_module_name_defined_for_its_own_reads():
    # the module binds X through its own global statement; the read after the binding is fine (it used to be a defined-nowhere false problem)
    assert _found(_src("global X", "X = 0", "print(X)")) == []


def test_the_same_read_without_the_global_declaration_is_still_a_read_before_binding():
    src = _src("X = 0", "def f():", "    print(X)", "    X = 1")
    assert _found(src) == [(3, "X", "used_before_binding")]


def test_a_read_in_the_rhs_of_a_self_referencing_rebinding_of_a_module_name_is_a_read_before_binding():
    # the coder 2's BOARD_CENTRE = rig.point(BOARD_CENTRE) case: the assignment makes the name local to main
    src = _src("BOARD_CENTRE = (0.0, 0.0)", "def main(rig):", "    BOARD_CENTRE = rig.point(BOARD_CENTRE)", "    return BOARD_CENTRE")
    assert _found(src) == [(3, "BOARD_CENTRE", "used_before_binding")]


# -- the branch-only policy: exclusions, and the reads that are covered -----------------------------------------------------


def test_an_except_name_read_in_its_handler_is_not_a_branch_only_name():
    src = _src("def f():", "    try:", "        pass", "    except ValueError as e:", "        print(e)", "    return 1")
    result = S.check_source(src)
    assert result.problems == [] and result.branch_only == []


def test_a_try_whose_handler_raises_binds_its_body_on_every_path_after_it():
    src = _src("def f():", "    try:", "        w = int('1')", "    except ValueError:", "        raise SystemExit(1)", "    return w")
    assert S.check_source(src).branch_only == []


def test_a_try_whose_handler_falls_through_still_lists_its_body_binding():
    src = _src("def f():", "    try:", "        w = int('1')", "    except ValueError:", "        pass", "    return w")
    assert [(b.scope, b.name) for b in S.check_source(src).branch_only] == [("f", "w")]


def test_a_read_in_a_nested_block_after_the_binding_in_the_same_block_is_covered():
    src = _src("def f(a):", "    if a:", "        w = 1", "        if a:", "            print(w)", "    return 0")
    assert S.check_source(src).branch_only == []


def test_a_read_after_another_if_is_not_covered_by_a_binding_in_the_first_if():
    src = _src("def f(a):", "    if a:", "        w = 1", "    if a:", "        print(w)")
    assert [(b.name, b.used_lines) for b in S.check_source(src).branch_only] == [("w", (5,))]


def test_a_for_target_read_in_the_loop_body_is_covered_and_one_after_the_loop_is_not():
    src = _src("def f(xs, a):", "    if a:", "        for g in xs:", "            print(g)", "    return g")
    assert [(b.name, b.used_lines) for b in S.check_source(src).branch_only] == [("g", (5,))]


# -- a constant true while: the body runs at least once, and the loop is left by a break ----------------------------------------


def test_a_binding_before_the_first_break_of_a_while_true_holds_after_the_loop():
    src = _src("def f(xs):", "    while True:", "        r = len(xs)", "        if r:", "            break", "    return r")
    result = S.check_source(src)
    assert result.problems == [] and result.branch_only == []


def test_the_settle_shape_a_binding_before_the_breaking_if_holds_after_the_loop():
    src = _src("def f(xs):", "    n = 0", "    while True:", "        for _ in xs:", "            n += 1", "        conv = len(xs) > n",
               "        if conv or n > 3:", "            break", "    if not conv:", "        return None", "    return conv")
    result = S.check_source(src)
    assert result.problems == [] and result.branch_only == []


def test_a_binding_after_a_break_of_a_while_true_is_still_listed():
    src = _src("def f(xs):", "    while True:", "        if xs:", "            break", "        r = len(xs)", "    return r")
    assert [(b.name, b.used_lines) for b in S.check_source(src).branch_only] == [("r", (6,))]


def test_a_break_of_a_nested_loop_does_not_end_the_while_true_loop():
    src = _src("def f(xs):", "    while True:", "        for x in xs:", "            break", "        r = 1", "        break", "    return r")
    result = S.check_source(src)
    assert result.problems == [] and result.branch_only == []


def test_the_t1_copy_has_no_scope_problem():
    result = S.check_file(TWOARM / "episode_tofu.py")
    assert result.problems == [], [(p.line, p.name, p.kind) for p in result.problems]


def test_the_real_t2_copy_has_no_scope_problem():
    result = S.check_file(TWOARM / "episode_t2.py")
    assert result.problems == [], [(p.line, p.name, p.kind) for p in result.problems]
