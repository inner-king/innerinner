# SPDX-License-Identifier: Apache-2.0
"""The keys the draft reads from the layout loaders' results exist in the real data (an auxiliary gate, after the stub dry run).

The draft (episode_t2.py) reads several keys from the T2 layout's loader results. This test finds, by AST, every name the draft binds from a
loader (t2_layout.load_t2_layout, t2_layout.load_pinned_layout, t2_kitchen.kitchen_plan), every alias bound by a plain subscript chain of
one, and every subscript with constant keys on such a name or directly on a loader call. It then evaluates the draft's own expression for
each name with the runner's functions, and walks each constant key chain on the value. A key the value does not have fails the test, with the
line; a name that is bound from a loader but is not in the table below fails as "reader unknown" (a new loader result must be entered here,
not left out silently).

Table (name -> how the draft binds it; the value is the draft's expression, evaluated):

    name           bound at  expression (its loader)                               the loader's result
    T2_LAYOUT      448       t2_layout.load_t2_layout()                             a dict: the guarded layout is under "layout"
    LAYOUT_PIN     517       t2_layout.load_pinned_layout()                         a pair (layout, sha256); [0] is the layout dict
    layout_pinned  634       t2_layout.load_pinned_layout()                         a pair (layout, sha256)
    lay            665       t2_layout.load_t2_layout()                             a dict: the layout's keys are under "layout"
    layout_sha256  666       lay["layout_sha256"]                                   a string (the pinned file's sha256)
    slice_poses    687       t2_layout.load_t2_layout()["right_poses"]              the five right poses (under "layout" in the loader)
    plan_kitchen   1410      t2_kitchen.kitchen_plan(layout_pinned[0])              the kitchen plan (needs the cart and scene files)

The direct subscripts on a loader call (layout_pose at 683, slice_poses at 687) are checked the same way. The simulator's readings
(scene_reading, conv, guard_result, obs) are not loader results and are not checked here: they exist only after the simulator's calls.

Found on the draft before coder 2's batch 9f79ad1 (the reason this gate was strict-xfail until the fix landed): slice_poses and layout_pose
read "right_poses" at the top of the loader's dict (687, 683; the key is under "layout"), and the press point at 965-966 read lay["left_press"]
(under "layout" too). The draft now reads them under "layout", and the gate is an ordinary test.
"""

import ast
import builtins
import sys
from pathlib import Path

import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import t2_kitchen as K  # noqa: E402
import t2_layout as L  # noqa: E402

DRAFT = TWOARM / "episode_t2.py"
LOADER_ATTRS = {"load_t2_layout", "load_pinned_layout", "kitchen_plan"}
#: The names the draft binds from a loader (or from a plain subscript chain of one): the table the docstring prints. A name not here fails.
TABLE = {"T2_LAYOUT", "LAYOUT_PIN", "layout_pinned", "lay", "layout_sha256", "slice_poses", "plan_kitchen"}


def _attr(node):
    return getattr(node, "attr", "") if isinstance(node, ast.Attribute) else getattr(node, "id", "")


def _chain_root(node):
    """The innermost value of a subscript chain, and the constant keys from the root outward (up to the first non-constant one)."""
    slices = []
    while isinstance(node, ast.Subscript):
        slices.append(node.slice)
        node = node.value
    keys = []
    for s in reversed(slices):
        if isinstance(s, ast.Constant) and isinstance(s.value, (str, int)) and not isinstance(s.value, bool):
            keys.append(s.value)
        else:
            break
    return node, keys


def _is_loader_result(value, tracked):
    if isinstance(value, ast.Call) and _attr(value.func) in LOADER_ATTRS:
        return True
    if isinstance(value, ast.Subscript):
        root, _ = _chain_root(value)
        if isinstance(root, ast.Call) and _attr(root.func) in LOADER_ATTRS:
            return True
        if isinstance(root, ast.Name) and root.id in tracked:
            return True
    return False


def _tracked_assignments(tree):
    """{name: [(line, value)]} for every name bound from a loader result, found to a fixed point (a loader name's alias is tracked too)."""
    assigns = [(n.targets[0].id, n.lineno, n.value) for n in ast.walk(tree)
               if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)]
    assigns.sort(key=lambda a: a[1])
    tracked = {}
    changed = True
    while changed:
        changed = False
        for name, line, value in assigns:
            if name not in tracked and _is_loader_result(value, set(tracked)):
                tracked[name] = []
                changed = True
    for name, line, value in assigns:
        if name in tracked:
            tracked[name].append((line, value))
    return tracked


def _evaluate(expr, env_names, cache, tracked, errors):
    """The value of a draft expression, with the runner's modules and the values of the tracked names it uses."""
    env = {"t2_layout": L, "t2_kitchen": K, "__builtins__": builtins}
    for n in {x.id for x in ast.walk(expr) if isinstance(x, ast.Name)} & set(tracked):
        env[n] = _name_value(n, tracked, cache, errors)
    return eval(compile(ast.Expression(body=expr), "<draft>", "eval"), env)  # the draft's own expression, on the runner's functions


def _name_value(name, tracked, cache, errors):
    if name not in cache:
        line, expr = tracked[name][0]
        try:
            cache[name] = _evaluate(expr, None, cache, tracked, errors)
        except Exception as exc:  # the draft's own expression raised: named with its line
            errors.append(f"line {line}: {name} = {ast.unparse(expr)[:100]}: {type(exc).__name__}: {str(exc)[:80]}")
            cache[name] = _UNAVAILABLE
    return cache[name]


class _Unavailable:
    pass


_UNAVAILABLE = _Unavailable()


def _walk_keys(value, keys):
    """The first constant key the value does not have, as (index, key, why), or None when the chain is there."""
    for i, key in enumerate(keys):
        if isinstance(value, dict):
            if key not in value:
                return i, key, f"keys are {sorted(map(str, value))[:12]}"
            value = value[key]
        elif isinstance(value, (list, tuple)) and isinstance(key, int):
            if not -len(value) <= key < len(value):
                return i, key, f"length {len(value)}"
            value = value[key]
        else:
            return i, key, f"a {type(value).__name__} has no key {key!r}"
    return None


def check_draft(path=DRAFT):
    """(failures, unknown): the chain failures as strings (line, text, reason), and the tracked names the table does not list."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    tracked = _tracked_assignments(tree)
    unknown = sorted(name for name in tracked if name not in TABLE)
    errors, cache, failures = [], {}, []
    for name in sorted(tracked):
        if name not in TABLE:
            continue
        _name_value(name, tracked, cache, errors)
    failures.extend(errors)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Subscript):
            continue
        root, keys = _chain_root(node)
        if not keys:
            continue
        if isinstance(root, ast.Name) and root.id in tracked and root.id in TABLE:
            value = cache.get(root.id)
            if value is _UNAVAILABLE:
                continue  # its own assignment already failed above
            text = f"{root.id}{''.join(f'[{k!r}]' for k in keys)}"
        elif isinstance(root, ast.Call) and _attr(root.func) in LOADER_ATTRS:
            value = _evaluate(root, None, cache, tracked, errors)
            text = ast.unparse(root) + "".join(f"[{k!r}]" for k in keys)
        else:
            continue
        bad = _walk_keys(value, keys)
        if bad is not None:
            i, key, why = bad
            failures.append(f"line {node.lineno}: {text}: key {key!r} missing ({why})")
    return sorted(set(failures)), unknown


@pytest.fixture(scope="module")
def draft_check():
    if not DRAFT.is_file():
        pytest.skip("the draft is not in the repository")
    try:
        K.kitchen_plan(L.load_pinned_layout()[0])
    except Exception as exc:  # the kitchen files are the pinned inputs; a machine without them skips the gate
        pytest.skip(f"the kitchen inputs are not on this machine: {type(exc).__name__}: {exc}")
    return check_draft()


def test_every_name_the_draft_binds_from_a_loader_is_in_the_table(draft_check):
    _failures, unknown = draft_check
    assert not unknown, f"reader unknown: {unknown} are bound from a loader result and are not in the table of this test"


def test_every_constant_key_the_draft_reads_from_a_loader_result_exists_in_the_real_data(draft_check):
    failures, _unknown = draft_check
    assert not failures, "\n".join(failures)
