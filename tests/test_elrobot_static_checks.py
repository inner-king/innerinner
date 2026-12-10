# SPDX-License-Identifier: Apache-2.0
"""Static checks of the two-arm runner and the local modules it uses (coder 2, 2026-11-14; the code lead's review_codelead_1114 checks,
brought into the repo). The runner runs only on the simulator, which CI does not run, so an error in a call or a name is not caught by any
CPU test (1553a68 found two calls with a missing argument that way). Two checks run on every file:

(1) Undefined names (undefined_names.py's logic): a name read in a function must be stored in that function or an enclosing one, at module
    level, or be a builtin. It catches a name whose definition a change removed while a later line still reads it.
(2) Call signatures (call_signatures.py's logic, extended): a call module.func(...) into a local module binds to the function's
    inspect.signature, and a call of a module-level function of the same file binds to its definition. A missing argument, too many
    positional arguments and an unknown keyword are reported; calls with *args or **kwargs expansion are skipped.

Each check has positive controls: a small source with a planted error must be reported, and the clean counterpart must not be, so a check
that finds nothing cannot pass silently.
"""

import ast
import builtins
import importlib
import importlib.util
import inspect
import sys
from pathlib import Path

import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
# the runner and the local modules it imports (directly or through a module it imports): the names and calls a runner run reaches
RUNNER_FILES = ["episode_tofu.py", "tofu_plan.py", "press_poses.py", "press_control.py", "press_checks.py", "tofu_poses.py", "tofu_layout.py",
                "tofu_spec.py", "tofu_random.py", "tofu_dart.py", "knife_blade.py", "knife_mount.py", "knife_feedforward.py",
                "drive_settings.py", "effort_model.py", "time_base.py", "wrist_mount.py", "plan_gap.py", "dart_plan.py", "dart_stream.py",
                "arm_ik.py", "arm_poses.py", "elrobot_kin.py", "pair_clearance.py", "press_gates.py", "tofu_record.py", "press_contact.py",
                "exact_clearance.py", "convex_distance.py"]
DUNDERS = {"__file__", "__name__", "__doc__"}  # module names the runner reads that are not bound by a statement


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (1) undefined names: the code lead's scope-aware logic, on a source string
# ---------------------------------------------------------------------------------------------------------------------------------------------
class _Scope:
    def __init__(self, node, parent):
        self.node, self.parent, self.stores, self.loads = node, parent, set(), []  # loads: (name, lineno)


def _collect_scopes(tree):
    scopes = []

    def visit(node, scope):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                scope.stores.add(getattr(child, "name", None))
                new = _Scope(child, scope)
                scopes.append(new)
                args = child.args
                for a in args.posonlyargs + args.args + args.kwonlyargs + ([args.vararg] if args.vararg else []) + (
                        [args.kwarg] if args.kwarg else []):
                    new.stores.add(a.arg)
                for d in args.defaults + args.kw_defaults:
                    if d is not None:
                        visit_expr(d, scope)
                body = child.body if isinstance(child.body, list) else [child.body]
                for b in body:
                    visit_stmt_or_expr(b, new)
            elif isinstance(child, ast.ClassDef):
                scope.stores.add(child.name)
                new = _Scope(child, scope)
                scopes.append(new)
                for b in child.body:
                    visit_stmt_or_expr(b, new)
            else:
                handle(child, scope)
                visit(child, scope)

    def visit_expr(e, scope):
        handle(e, scope)
        visit(e, scope)

    def visit_stmt_or_expr(n, scope):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            visit(ast.Module(body=[n], type_ignores=[]), scope)
        else:
            handle(n, scope)
            visit(n, scope)

    def handle(n, scope):
        if isinstance(n, ast.Name):
            if isinstance(n.ctx, ast.Load):
                scope.loads.append((n.id, n.lineno))
            else:
                scope.stores.add(n.id)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                scope.stores.add((a.asname or a.name).split(".")[0])
        elif isinstance(n, ast.ExceptHandler) and n.name:
            scope.stores.add(n.name)
        elif isinstance(n, (ast.Global, ast.Nonlocal)):
            scope.stores.update(n.names)
        elif isinstance(n, ast.NamedExpr):
            scope.stores.add(n.target.id)
        elif isinstance(n, ast.comprehension):
            for t in ast.walk(n.target):
                if isinstance(t, ast.Name):
                    scope.stores.add(t.id)

    root = _Scope(tree, None)
    scopes.append(root)
    visit(tree, root)
    return scopes


def undefined_names(source):
    """(lineno, name) of every name the source reads in a scope that does not define it (sorted, without repeats)."""
    bad = []
    for sc in _collect_scopes(ast.parse(source)):
        visible = set(dir(builtins)) | DUNDERS
        s = sc
        while s is not None:
            visible |= s.stores
            s = s.parent
        for name, line in sc.loads:
            if name not in visible:
                bad.append((line, name))
    return sorted(set(bad))


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (2) call signatures: local modules (imported) and the file's own module-level functions, bound to their inspect.signature
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _signature_of_def(node):
    """The inspect.Signature of a def, from its AST (parameter kinds and which parameters have a default)."""
    a = node.args
    params = []
    positional = a.posonlyargs + a.args
    first_default = len(positional) - len(a.defaults)
    for i, arg in enumerate(positional):
        kind = inspect.Parameter.POSITIONAL_ONLY if i < len(a.posonlyargs) else inspect.Parameter.POSITIONAL_OR_KEYWORD
        params.append(inspect.Parameter(arg.arg, kind, default=inspect.Parameter.empty if i < first_default else None))
    if a.vararg:
        params.append(inspect.Parameter(a.vararg.arg, inspect.Parameter.VAR_POSITIONAL))
    for arg, default in zip(a.kwonlyargs, a.kw_defaults):
        params.append(inspect.Parameter(arg.arg, inspect.Parameter.KEYWORD_ONLY, default=inspect.Parameter.empty if default is None else None))
    if a.kwarg:
        params.append(inspect.Parameter(a.kwarg.arg, inspect.Parameter.VAR_KEYWORD))
    return inspect.Signature(params)


def _bind(sig, call):
    """None when the call binds to the signature, else the TypeError's message."""
    try:
        sig.bind(*([None] * len(call.args)), **{k.arg: None for k in call.keywords})
        return None
    except TypeError as err:
        return str(err)


def _module_from_twoarm(name):
    """The local module as this tree defines it. Another test may put a module of the same name in sys.modules from another tree (the
    review's oracle loads the code lead's worktree first), so a copy from elsewhere is replaced by this tree's file, loaded by path."""
    cached = sys.modules.get(name)
    if cached is not None and Path(getattr(cached, "__file__", "") or "").resolve().parent == TWOARM.resolve():
        return cached
    spec = importlib.util.spec_from_file_location(f"_static_check_{name}", TWOARM / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def call_problems(source, filename="<source>"):
    """(problems, checked): every call into a local module or a module-level def of the source that does not bind, and the number of calls
    that were bound. A problem is (lineno, text)."""
    tree = ast.parse(source, filename)
    local = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                name = a.name.split(".")[0]
                if (TWOARM / f"{name}.py").exists():
                    local[a.asname or name] = name
    problems, checked = [], 0
    modules = {}
    for alias, name in local.items():
        try:
            modules[alias] = _module_from_twoarm(name)
        except Exception as err:  # noqa: BLE001 - an import the check cannot make is a failure, reported as one
            problems.append((0, f"could not import {name}: {type(err).__name__}: {err}"))
    # the file's own module-level functions, when no other binding of their name exists in the file
    defs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    stored = {}
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            names.append(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.append(node.name)
        elif isinstance(node, ast.arg):
            names.append(node.arg)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.extend((a.asname or a.name).split(".")[0] for a in node.names)
        for n in names:
            stored[n] = stored.get(n, 0) + 1
    for name in list(defs):
        if stored.get(name, 0) != 1:  # the module-level def only: a name bound anywhere else is not checked
            defs.pop(name)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if any(isinstance(a, ast.Starred) for a in node.args) or any(k.arg is None for k in node.keywords):
            continue
        func = node.func
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id in modules:
            module, fname = modules[func.value.id], func.attr
            if not hasattr(module, fname):
                problems.append((node.lineno, f"{func.value.id}.{fname} does not exist"))
                continue
            fn = getattr(module, fname)
            if not callable(fn):
                continue
            try:
                sig = inspect.signature(fn)
            except (TypeError, ValueError):
                continue
            label = f"{func.value.id}.{fname}(...)"
        elif isinstance(func, ast.Name) and func.id in defs:
            try:
                sig = _signature_of_def(defs[func.id])
            except ValueError as err:
                problems.append((node.lineno, f"{func.id}: no signature ({err})"))
                continue
            label = f"{func.id}(...)"
        else:
            continue
        err = _bind(sig, node)
        if err is None:
            checked += 1
        else:
            problems.append((node.lineno, f"{label}: {err}"))
    return problems, checked


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the positive controls: a planted error is reported, and the clean counterpart is not
# ---------------------------------------------------------------------------------------------------------------------------------------------
PLANTED_NAME = '''
def f():
    return missing_name_x

def g():
    value = 1
    def h():
        return value + also_missing
    return h

module_value = 2

def k():
    return module_value + builtins_are_fine(len, int)

def builtins_are_fine(a, b):
    return a
'''

CLEAN_NAME = '''
def outer(a):
    b = a + 1
    def inner():
        return a + b + CONSTANT
    return inner

CONSTANT = 3
'''


def test_the_undefined_name_check_reports_a_planted_error():
    found = undefined_names(PLANTED_NAME)
    assert [name for _, name in found] == ["missing_name_x", "also_missing"], found


def test_the_undefined_name_check_does_not_report_a_clean_source():
    assert undefined_names(CLEAN_NAME) == []


@pytest.mark.parametrize("filename", RUNNER_FILES)
def test_the_runner_and_its_modules_read_no_undefined_name(filename):
    source = (TWOARM / filename).read_text(encoding="utf-8")
    assert undefined_names(source) == [], filename


PLANTED_CALL = '''
import tofu_plan
import press_poses

def build(robot, poses, approach, stems, q_hold, gear):
    rows = tofu_plan.timeline_rows(robot, poses, approach, stems, q_hold, gear)
    return rows

def helper(a, b, c=1):
    return a + b + c

def use():
    return helper(1), helper(1, 2, 3, 4), press_poses.no_such_function(1)
'''

CLEAN_CALL = '''
import tofu_plan

def build(robot, poses, approach, stems, q_hold, gear, legs):
    return tofu_plan.timeline_rows(robot, poses, approach, stems, q_hold, gear, legs)

def helper(a, b, c=1):
    return a + b + c

def use():
    return helper(1, 2), helper(1, 2, c=3)
'''


def test_the_call_check_reports_a_planted_wrong_call():
    problems, checked = call_problems(PLANTED_CALL, "planted")
    text = "\n".join(message for _, message in problems)
    assert "tofu_plan.timeline_rows(...): missing a required argument: 'legs'" in text, text
    assert "press_poses.no_such_function does not exist" in text, text
    assert "helper(...)" in text and "too many positional" in text, text  # helper(1, 2, 3, 4): one too many
    assert "helper(...)" in text and "missing a required argument" in text, text  # helper(1): missing b


def test_the_call_check_does_not_report_a_clean_source_and_binds_its_calls():
    problems, checked = call_problems(CLEAN_CALL, "clean")
    assert problems == [], problems
    assert checked == 3, checked  # timeline_rows once, helper twice


@pytest.mark.parametrize("filename", ["episode_tofu.py", "tofu_plan.py", "press_poses.py"])
def test_the_runner_and_its_plan_bind_every_call_into_the_local_modules(filename):
    source = (TWOARM / filename).read_text(encoding="utf-8")
    problems, checked = call_problems(source, filename)
    assert problems == [], (filename, problems)
    assert checked >= 10, (filename, checked)  # the check reached the calls; a check that bound none would pass silently


def test_the_call_check_reaches_the_runners_calls_into_the_plan():
    """The runner's calls into tofu_plan are the ones 1553a68 broke: they must be among the bound calls."""
    source = (TWOARM / "episode_tofu.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    into_plan = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                 and isinstance(n.func.value, ast.Name) and n.func.value.id == "tofu_plan"]
    assert len(into_plan) >= 4, len(into_plan)  # the runner calls tofu_plan for the plan, the rows and the press's end
    problems, _ = call_problems(source, "episode_tofu.py")
    assert not any("tofu_plan.timeline_rows" in message for _, message in problems)


def test_the_runner_repeats_over_the_post_press_codes_from_the_plan():
    """A literal list of the post-press codes went stale when the lift became one phase: every successful press then raised a KeyError on code
    10 before R1. The runner reads the plan's constant, and the literal does not come back."""
    source = (TWOARM / "episode_tofu.py").read_text(encoding="utf-8")
    assert "for c in tofu_plan.POST_PRESS_CODES:" in source
    assert "(5, 6, 7, 8, 9, 10, 11)" not in source


def test_the_runner_decides_a_contact_by_its_positive_impulse_only():
    """A box report with zero impulse is not a contact: the first crash check stopped on one, 1.9 mm above the top face, with zero force. The
    runner's contact flags come from press_contact.step_contacts, and the old rule (any box report counts) does not come back."""
    source = (TWOARM / "episode_tofu.py").read_text(encoding="utf-8")
    assert "press_contact.step_contacts(" in source
    assert 'any("tofu_box" in str(c.body0)' not in source
    assert '"contact": bool(hits)' not in source
