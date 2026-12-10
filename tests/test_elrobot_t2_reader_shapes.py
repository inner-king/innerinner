# SPDX-License-Identifier: Apache-2.0
"""The constant keys the draft reads from values its repo functions produce exist in the shapes those functions return (a gate, pure AST).

The draft (episode_t2.py) reads constant keys from values that come from the repo's own functions: the scene reading
(t2_scene_apply.place_robots), the timing record, the solver records, the settle check, the camera guard, the knife mount, the gains,
the edge fields of the cutting rule, and the draft's own helpers. This gate checks those readings. The loader results (TABLE and
LOADER_ATTRS of test_elrobot_t2_loader_keys.py) are that gate's and are skipped here.

What the gate does, for each subscript chain the draft reads with a constant string key (scene_reading["base_offsets"]["right"]):
  1. It finds the shape of the root value by reading the code, never by running it. A name's shape is what is bound to it in the
     nearest scope that binds it (its own function, then the function it is nested in, then the module), with the subscript stores and
     .update() calls that write into that binding added to it (a store keyed by the variable of a for over a literal tuple writes each
     of those keys). A store into a nested mapping, or an update with an unknown mapping, opens the root: a key it does not have is then
     unknown, not a failure. A dict comprehension over a literal tuple has those keys; one over a runtime value takes any key.
  2. A call to a repo function takes the shape of the function's return statements, followed through the module the draft imports
     (any module under the repository: twoarm/ or simfoundry/), depth-limited; a cycle gives up. A module-level constant of a repo
     module (t2_asset_guard.ROBOT_PINS) takes its own binding's shape. read_guarded(record_errors, label, lambda: CALL) is CALL's shape.
     dict(...) and dict literals are closed mappings; ** merges an unknown mapping into an open one.
  3. The chain is walked on that shape. A string key a closed mapping does not have is a FAILURE, with its line. A value the code does
     not determine (a simulator object, a loop or parameter name, a numeric value, a list, a tuple unpacking, a call outside the repo)
     is UNKNOWN, with its reason, and is not a failure. A chain on None is a failure.
A chain of integer indexes only (an array or a list) is an index read, not a key read, and is not checked.

The gate errs in one direction only. A name's shape is the union of its bindings, so a key present in one branch passes for another.
A mapping that takes any key passes every key, so a chain through one is UNKNOWN, not checked. A FAILURE is therefore certain; a pass
means no key is missing in any binding the code makes. UNKNOWN is the honest answer where the code gives no shape: DOCUMENTED_UNKNOWN holds those names with
their reasons, and a name that becomes unknown, or stops being unknown, must be entered there again. The T1 copy's C blocks are not told
apart, and none is excluded: the block checker (check_t2_copy.py) keeps a C block's text equal to T1's, but not the repo functions the
line reads, and T2's work changed some of those (settle_check, the solver records). The gate costs about two seconds.

Planted defects (in the draft's text; the file is not changed): a letter of a scene reading's key ("base_offset" for "base_offsets"),
a key the gap reading does not have ("measured" for gap_run's keys; gap_run is only passed on in the draft, so the planted read is
its only key read), and a letter of the tuple-unpacked settle check's key ("residual_degs") are FAILURES on their own lines; the real
draft has none.
"""

import ast
import sys
from pathlib import Path

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
REPO = TWOARM.parents[2]
sys.path.insert(0, str(TWOARM))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_elrobot_t2_loader_keys import LOADER_ATTRS, TABLE  # noqa: E402

DRAFT = TWOARM / "episode_t2.py"
DEPTH = 80
NUMERIC_ROOTS = {"np", "numpy", "math", "scipy", "Rot", "float", "int", "len", "abs", "min", "max", "sum", "list", "tuple", "str",
                 "bool", "sorted", "range", "enumerate", "zip"}
LOADER = "a loader result (the loader gate reads it)"
NONE, OPAQUE, TUPLE = "none", "opaque", "tuple"

#: The names whose shape the code cannot give, with the reason (checked by the tests below; the real draft has no failure). A name that
#: becomes unknown, or stops being unknown, must be entered here again.
DOCUMENTED_UNKNOWN = {
    "g": "the comprehension variable over geom_steps, a list (lists are not modelled)",
    "obs": "a method of a simulator camera (cams[n].get_obs), not a repo function",
    "rec": "the comprehension variable over ticks_result.records, an attribute of a runner result (not modelled)",
    "robot.links": "an attribute of the simulator's robot object",
    "right.links": "an attribute of the simulator's arm object",
    "robots": "a dict comprehension over env.robots at run time: its keys are the robots' names, which the code does not give",
    "run": "the loop variable over the cutting rule's monitor state (cut_rule.monitor._runs), an object's attribute",
}


class Shape:
    """What a value is, as far as the code says: a mapping (kind None: keys; wild for any other key; open when unknown keys may come
    in), NONE (None), or OPAQUE with the reason."""

    def __init__(self, kind=None, keys=None, wild=None, open_=False, why="", items=None):
        self.kind = kind
        self.keys = {} if keys is None else keys
        self.wild = wild
        self.open = open_
        self.why = why
        self.items = items or []


NONE_SHAPE = Shape(NONE)


def _opaque(why):
    return Shape(OPAQUE, why=why)


def _copy(shape):
    return Shape(keys=dict(shape.keys), wild=shape.wild, open_=shape.open)


def union(a, b):
    """The shape of a value that is a or b: a None value adds nothing, an opaque one absorbs the rest."""
    if a is None:
        return b
    if b is None or b.kind == NONE:
        return a
    if a.kind == NONE:
        return b
    if a.kind == OPAQUE:
        return a
    if b.kind == OPAQUE:
        return b
    if a.kind == TUPLE or b.kind == TUPLE:
        if a.kind == TUPLE and b.kind == TUPLE and len(a.items) == len(b.items):
            return Shape(TUPLE, items=[union(x, y) for x, y in zip(a.items, b.items)])
        return _opaque("a tuple and another value, or tuples of different lengths")
    keys = dict(a.keys)
    for k, v in b.keys.items():
        keys[k] = union(keys.get(k), v)
    return Shape(keys=keys, wild=union(a.wild, b.wild), open_=a.open or b.open)


def _const_key(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (str, int)) and not isinstance(node.value, bool):
        return node.value
    return None


def _literal_comprehension_keys(node):
    """The keys of {n: ... for n in (<constant names>)}, or None when the keys are not a literal list (a runtime iterable, a filter)."""
    if len(node.generators) != 1 or node.generators[0].ifs or node.generators[0].is_async:
        return None
    gen = node.generators[0]
    if not isinstance(gen.iter, (ast.Tuple, ast.List)) or not isinstance(gen.target, ast.Name):
        return None
    if not (isinstance(node.key, ast.Name) and node.key.id == gen.target.id):
        return None
    keys = [_const_key(e) for e in gen.iter.elts]
    return None if any(k is None for k in keys) else keys


def _add(shape, key_node, value):
    key = _const_key(key_node)
    if key is None:
        shape.wild = union(shape.wild, value)
    else:
        shape.keys[key] = union(shape.keys.get(key), value)


def _own_nodes(stmts):
    """The nodes of a body: nested definitions are other scopes and are left out (their returns and bindings are theirs)."""
    stack = list(stmts)
    while stack:
        node = stack.pop()
        yield node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        stack.extend(ast.iter_child_nodes(node))


def _all_args(args):
    out = list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs)
    return out + [a for a in (args.vararg, args.kwarg) if a is not None]


def _target_names(target):
    """The names a target binds (a Name, or the names of a tuple or list target); a subscript or attribute binds none."""
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        return [n for elt in target.elts for n in _target_names(elt)]
    if isinstance(target, ast.Starred):
        return _target_names(target.value)
    return []


def _root_name(node):
    while isinstance(node, (ast.Subscript, ast.Attribute)):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def _facts_of(nodes):
    """{name: {"values": [expr or reason]}} for the names one scope binds (a subscript store is not a binding)."""
    facts = {}

    def bind(names, value):
        for name in names:
            facts.setdefault(name, {"values": []})["values"].append(value)

    for node in nodes:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    bind([target.id], node.value)
                elif isinstance(target, ast.Tuple) and not any(isinstance(e, (ast.Starred, ast.Tuple, ast.List)) for e in target.elts):
                    for index, elt in enumerate(target.elts):
                        if isinstance(elt, ast.Name):
                            bind([elt.id], ("item", index, len(target.elts), node.value))
                else:
                    bind(_target_names(target), "an unpacked value")
        elif isinstance(node, ast.AnnAssign) and node.value is not None and isinstance(node.target, ast.Name):
            bind([node.target.id], node.value)
        elif isinstance(node, ast.AugAssign):
            bind(_target_names(node.target), "an augmented assignment")
        elif isinstance(node, ast.NamedExpr):
            bind(_target_names(node.target), node.value)
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
            bind(_target_names(node.target), "a loop name")
        elif isinstance(node, ast.withitem) and node.optional_vars is not None:
            bind(_target_names(node.optional_vars), "a with name")
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bind([node.name], "an except name")
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            bind([(alias.asname or alias.name).split(".")[0] for alias in node.names], "an import")
    return facts


class _Module:
    """A file: its imports, its top-level functions, each scope's bindings (computed when first needed), the nesting of its
    functions, and the subscript stores and updates made to each name anywhere in it."""

    def __init__(self, tree):
        self.tree = tree
        self.modules, self.members, self.top, self.scopes = {}, {}, {}, {}
        self.mutations, self.opens, self._binding = {}, {}, {}
        self._facts, self._scope_of, self._parent = {}, {}, {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.modules[alias.asname or alias.name.split(".")[0]] = alias.name
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                for alias in node.names:
                    self.members[alias.asname or alias.name] = (node.module, alias.name)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.top[node.name] = node
        for fn in ast.walk(tree):
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.scopes[id(fn)] = fn
                for inner in _own_nodes(fn.body):
                    self._scope_of[id(inner)] = fn
                    if isinstance(inner, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        self._parent[id(inner)] = fn
        self._literal_loops = {}
        for node in ast.walk(tree):
            if isinstance(node, (ast.For, ast.AsyncFor)) and isinstance(node.target, ast.Name) and isinstance(node.iter, (ast.Tuple, ast.List)):
                keys = [_const_key(e) for e in node.iter.elts]
                if keys and all(k is not None for k in keys):
                    scope_key = id(self._scope_of.get(id(node))) if self._scope_of.get(id(node)) is not None else 0
                    self._literal_loops.setdefault((scope_key, node.target.id), []).extend(keys)
        for node in ast.walk(tree):
            self._note_mutation(node)

    def _note_mutation(self, node):
        scope = self._scope_of.get(id(node))
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            if node.value is None:
                return
            value = "an augmented assignment" if isinstance(node, ast.AugAssign) else node.value
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Subscript):
                    if isinstance(target.value, ast.Name):
                        for key in self._store_keys(target.slice, scope):
                            self.mutations.setdefault(target.value.id, []).append((key, value, scope))
                    elif _root_name(target):
                        self._open_at(scope,_root_name(target))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "update":
            base = node.func.value
            if not isinstance(base, ast.Name):
                if _root_name(base):
                    self._open_at(scope,_root_name(base))
                return
            for arg in node.args:
                if isinstance(arg, ast.Dict):
                    for k, v in zip(arg.keys, arg.values):
                        if k is None:
                            self._open_at(scope,base.id)
                        else:
                            self.mutations.setdefault(base.id, []).append((k, v, scope))
                else:
                    self._open_at(scope,base.id)
            for kw in node.keywords:
                if kw.arg is None:
                    self._open_at(scope,base.id)
                else:
                    self.mutations.setdefault(base.id, []).append((ast.Constant(kw.arg), kw.value, scope))

    def scope_of(self, node):
        return self._scope_of.get(id(node))

    def _store_keys(self, key_node, scope):
        """The key nodes a store writes: the key itself, or each item of the literal loop the key is the variable of (for side in ...)."""
        if isinstance(key_node, ast.Name):
            literal = self._literal_loops.get((id(scope) if scope is not None else 0, key_node.id))
            if literal:
                return [ast.Constant(k) for k in literal]
        return [key_node]

    def _open_at(self, scope, name):
        self.opens.setdefault(name, []).append(scope)

    def binding_scope(self, name, scope):
        """The scope whose binding of name a store made in scope writes into: the nearest scope that binds it (None: the module)."""
        key = (name, id(scope) if scope is not None else 0)
        if key not in self._binding:
            found = None
            for sc in self.chain(scope):
                if sc is None or name in self.facts(sc):
                    found = sc
                    break
            self._binding[key] = found
        return self._binding[key]

    def stores_for(self, name, scope):
        """The subscript stores and updates to name that write into its binding at scope."""
        return [(k, v, s) for k, v, s in self.mutations.get(name, []) if self.binding_scope(name, s) is scope]

    def opened_for(self, name, scope):
        """Whether a store into a nested mapping, or an update the gate cannot read, opens name's binding at scope."""
        return any(self.binding_scope(name, s) is scope for s in self.opens.get(name, []))

    def chain(self, scope):
        """The scopes a name is looked up in, from scope outward (the enclosing functions), then the module (None)."""
        out = []
        while scope is not None:
            out.append(scope)
            scope = self._parent.get(id(scope))
        return out + [None]

    def facts(self, scope):
        key = id(scope) if scope is not None else 0
        if key not in self._facts:
            body = scope.body if scope is not None else self.tree.body
            facts = _facts_of(_own_nodes(body))
            if scope is not None:
                for arg in _all_args(scope.args):
                    facts.setdefault(arg.arg, {"values": []})["values"].append("a parameter")
            self._facts[key] = facts
        return self._facts[key]


def _module_path(dotted):
    for root in (TWOARM, REPO):
        path = root / (dotted.replace(".", "/") + ".py")
        if path.is_file():
            return path
    return None


class Resolver:
    def __init__(self, draft_tree):
        self.draft = _Module(draft_tree)
        self._repo = {}
        self._returns = {}
        self._active = set()

    def repo(self, dotted):
        if dotted not in self._repo:
            path = _module_path(dotted)
            self._repo[dotted] = _Module(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))) if path else None
        return self._repo[dotted]

    def _module_name(self, mod, alias):
        """The dotted name of the repo module an alias of this file stands for, or None."""
        if alias in mod.modules:
            return mod.modules[alias]
        if alias in mod.members:
            pkg, member = mod.members[alias]
            if _module_path(f"{pkg}.{member}") is not None:
                return f"{pkg}.{member}"
        return None

    def _top_of(self, dotted, name):
        module = self.repo(dotted)
        if module is None or name not in module.top:
            return None
        return module, module.top[name]

    def callee(self, func, mod, scope):
        """(module, function node) of a repo function the call names, or None (a method, a simulator call, a name outside the repo)."""
        if isinstance(func, ast.Name):
            for sc in mod.chain(scope)[:-1]:
                nested = next((n for n in _own_nodes(sc.body)
                               if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == func.id), None)
                if nested is not None:
                    return mod, nested
            if func.id in mod.top:
                return mod, mod.top[func.id]
            if func.id in mod.members:
                return self._top_of(*mod.members[func.id])
            return None
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            dotted = self._module_name(mod, func.value.id)
            if dotted is not None:
                return self._top_of(dotted, func.attr)
        return None

    def return_shape(self, fn, mod, depth):
        if id(fn) in self._returns:
            return self._returns[id(fn)]
        if depth > DEPTH:
            return _opaque("too deep")
        self._returns[id(fn)] = _opaque("a recursive call")
        if any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in _own_nodes(fn.body)):
            result = _opaque("a generator")
        else:
            shape = None
            for node in _own_nodes(fn.body):
                if isinstance(node, ast.Return):
                    shape = union(shape, NONE_SHAPE if node.value is None else self.expr(node.value, mod, fn, depth + 1))
            result = shape if shape is not None else NONE_SHAPE
        self._returns[id(fn)] = result
        return result

    def expr(self, node, mod, scope, depth):
        """The shape of an expression evaluated in scope (a function node, or None for the module)."""
        if depth > DEPTH:
            return _opaque("too deep")
        d = depth + 1
        if isinstance(node, ast.Constant):
            return NONE_SHAPE if node.value is None else _opaque("a literal value")
        if isinstance(node, ast.Dict):
            keys, wild, open_ = {}, None, False
            for k, v in zip(node.keys, node.values):
                sub = self.expr(v, mod, scope, d)
                if k is None:  # ** merges the mapping's keys in
                    if sub.kind is None:
                        for kk, vv in sub.keys.items():
                            keys[kk] = union(keys.get(kk), vv)
                        wild = union(wild, sub.wild)
                        open_ = open_ or sub.open
                    else:
                        open_ = True
                elif _const_key(k) is None:
                    wild = union(wild, sub)
                else:
                    keys[_const_key(k)] = union(keys.get(_const_key(k)), sub)
            return Shape(keys=keys, wild=wild, open_=open_)
        if isinstance(node, ast.DictComp):
            value = self.expr(node.value, mod, scope, d)
            names = _literal_comprehension_keys(node)
            return Shape(keys={k: value for k in names}) if names is not None else Shape(keys={}, wild=value)
        if isinstance(node, ast.IfExp):
            return union(self.expr(node.body, mod, scope, d), self.expr(node.orelse, mod, scope, d))
        if isinstance(node, ast.BoolOp):
            shape = None
            for v in node.values:
                shape = union(shape, self.expr(v, mod, scope, d))
            return shape if shape is not None else _opaque("a boolean value")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            return union(self.expr(node.left, mod, scope, d), self.expr(node.right, mod, scope, d))
        if isinstance(node, ast.Tuple):
            if any(isinstance(e, ast.Starred) for e in node.elts):
                return _opaque("a tuple with a star (not modelled)")
            return Shape(TUPLE, items=[self.expr(e, mod, scope, d) for e in node.elts])
        if isinstance(node, ast.Subscript):
            base = self.expr(node.value, mod, scope, d)
            if base.kind == NONE:
                return NONE_SHAPE
            if base.kind == OPAQUE:
                return base
            if base.kind == TUPLE:
                index = _const_key(node.slice)
                if isinstance(index, int) and -len(base.items) <= index < len(base.items):
                    return base.items[index]
                return _opaque("a tuple index (not modelled)")
            key = _const_key(node.slice)
            if key is None:
                return _opaque("a subscript with a non-constant key")
            if key in base.keys:
                return base.keys[key]
            if base.wild is not None:
                return base.wild
            return _opaque(f"key {key!r} may be in an open mapping" if base.open else f"key {key!r} is not in a closed mapping")
        if isinstance(node, ast.Name):
            return self.name_shape(node.id, mod, scope, d)
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name):
                dotted = self._module_name(mod, node.value.id)
                if dotted is not None:
                    module = self.repo(dotted)
                    if module is not None and node.attr in module.facts(None):
                        return self.entry_shape(module.facts(None)[node.attr], node.attr, module, None, d)
            return _opaque(f"attribute .{node.attr} of an object (not modelled)")
        if isinstance(node, ast.Call):
            return self.call(node, mod, scope, d)
        if isinstance(node, (ast.List, ast.Set, ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            return _opaque("a list or a comprehension (not modelled)")
        if isinstance(node, (ast.Compare, ast.UnaryOp, ast.BinOp)):
            return _opaque("a numeric or boolean value")
        return _opaque(f"{type(node).__name__} (not modelled)")

    def call(self, node, mod, scope, depth):
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
        if name in LOADER_ATTRS:
            return _opaque(LOADER)
        if isinstance(func, ast.Name) and func.id == "dict":
            keys, open_ = {}, False
            if node.args:
                base = self.expr(node.args[0], mod, scope, depth)
                if base.kind is None and base.wild is None:
                    keys, open_ = dict(base.keys), base.open
                else:
                    open_ = True
            for kw in node.keywords:
                if kw.arg is None:
                    open_ = True
                else:
                    keys[kw.arg] = self.expr(kw.value, mod, scope, depth)
            return Shape(keys=keys, open_=open_)
        if name == "read_guarded" and len(node.args) == 3 and isinstance(node.args[2], ast.Lambda):
            return self.expr(node.args[2].body, mod, scope, depth)
        root = func
        while isinstance(root, (ast.Attribute, ast.Call, ast.Subscript)):
            root = root.func if isinstance(root, ast.Call) else root.value
        if isinstance(root, ast.Name) and root.id in NUMERIC_ROOTS:
            return _opaque("a numeric or array value (the gate gives it no keys)")
        if name == "get" and isinstance(func, ast.Attribute) and node.args and _const_key(node.args[0]) is not None:
            base = self.expr(func.value, mod, scope, depth)
            if base.kind in (NONE, OPAQUE):
                return base
            key = _const_key(node.args[0])
            if key in base.keys:
                return base.keys[key]
            if base.wild is not None:
                return base.wild
            if base.open:
                return _opaque(f"key {key!r} may be in an open mapping")
            return self.expr(node.args[1], mod, scope, depth) if len(node.args) == 2 else NONE_SHAPE
        if name == "copy" and isinstance(func, ast.Attribute) and not node.args:
            return self.expr(func.value, mod, scope, depth)
        target = self.callee(func, mod, scope)
        if target is None:
            return _opaque(f"call to {ast.unparse(func)[:60]} (not a repo function)")
        callee_mod, callee_fn = target
        return self.return_shape(callee_fn, callee_mod, depth)

    def entry_shape(self, entry, name, mod, scope, depth):
        """The shape of one name's binding: the union of the values bound to it, then the stores and updates made to the name."""
        guard = (id(mod), id(scope) if scope is not None else 0, name)
        if guard in self._active:
            return _opaque(f"{name} refers to itself")
        self._active.add(guard)
        try:
            shape = None
            for value in entry["values"]:
                shape = union(shape, self._value_shape(value, mod, scope, depth))
            if shape is None:
                shape = Shape(keys={})
            stores = mod.stores_for(name, scope)
            is_open = mod.opened_for(name, scope)
            if not stores and not is_open:
                return shape
            if shape.kind == OPAQUE:
                return shape
            if shape.kind == NONE:
                shape = Shape(keys={})
            shape = _copy(shape)
            for key_node, value, store_scope in stores:
                sub = _opaque(value) if isinstance(value, str) else self.expr(value, mod, store_scope, depth + 1)
                _add(shape, key_node, sub)
            if is_open:
                shape.open = True
            return shape
        finally:
            self._active.discard(guard)

    def _value_shape(self, value, mod, scope, depth):
        """The shape of one binding's value: a reason, an expression, or one position of an unpacked tuple."""
        if isinstance(value, str):
            return _opaque(value)
        if isinstance(value, tuple):
            _, index, count, source = value
            whole = self.expr(source, mod, scope, depth + 1)
            if whole.kind == TUPLE and len(whole.items) == count:
                return whole.items[index]
            return _opaque("an unpacked value (the value is not a tuple of this length)")
        return self.expr(value, mod, scope, depth + 1)

    def name_shape(self, name, mod, scope, depth):
        for sc in mod.chain(scope):
            facts = mod.facts(sc)
            if name in facts:
                return self.entry_shape(facts[name], name, mod, sc, depth)
        return _opaque(f"{name} is not bound in the code the gate reads")

    def read_shape(self, name, mod, scope):
        """The shape a read of name gets: its nearest binding; a name no scope binds gets the union over the draft's scopes."""
        if any(name in mod.facts(sc) for sc in mod.chain(scope)):
            return self.name_shape(name, mod, scope, 0)
        shape = None
        for sc in [None] + list(mod.scopes.values()):
            if name in mod.facts(sc):
                shape = union(shape, self.entry_shape(mod.facts(sc)[name], name, mod, sc, 0))
        return shape if shape is not None else _opaque(f"{name} is not bound in the code the gate reads")


def _chain(sub):
    """(root, keys): the innermost value of a subscript chain, and its constant keys from the root outward, up to the first non-constant."""
    slices, node = [], sub
    while isinstance(node, ast.Subscript):
        slices.append(node.slice)
        node = node.value
    keys = []
    for s in reversed(slices):
        key = _const_key(s)
        if key is None:
            break
        keys.append(key)
    return node, keys


def check_draft_shapes(source=None):
    """(failures, unknown, checked) for the draft, or for a planted copy of its text.

    failures: sorted (line, chain text, reason) for a string key a closed shape does not have, or a chain on None.
    unknown: {name: reason} for a chain the code gives no shape for (loader results are the loader gate's and are not listed).
    checked: {name: number of chains verified} for the names whose shape is a mapping, so the gate can be seen to read them.
    """
    text = DRAFT.read_text(encoding="utf-8") if source is None else source
    tree = ast.parse(text)
    res = Resolver(tree)
    mod = res.draft
    failures, unknown, checked = set(), {}, {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Subscript) or not isinstance(node.ctx, ast.Load):
            continue
        root, keys = _chain(node)
        if not any(isinstance(k, str) for k in keys):
            continue
        if isinstance(root, ast.Name):
            if root.id in TABLE:
                continue
            label = root.id
            shape = res.read_shape(root.id, mod, mod.scope_of(node))
        else:
            label = ast.unparse(root)[:60]
            shape = res.expr(root, mod, mod.scope_of(node), 0)
        cur, reason, bad, index_only, any_key = shape, None, None, False, False
        for at, key in enumerate(keys):
            if cur.kind in (OPAQUE, TUPLE):
                index_only = all(isinstance(k, int) for k in keys[at:])
                if not index_only:
                    reason = cur.why if cur.kind == OPAQUE else "a tuple indexed by a key"
                break
            if cur.kind == NONE:
                bad = (key, None)
                break
            if key in cur.keys:
                cur = cur.keys[key]
            elif cur.wild is not None:
                cur = cur.wild
                any_key = True
            elif cur.open:
                reason = f"key {key!r} may be in an open mapping"
                break
            else:
                bad = (key, sorted(map(str, cur.keys))[:12])
                break
        if reason is None and bad is None and any_key:
            reason = "the mapping takes any key (its keys come from a runtime value), so the key is not checked"
        if reason == LOADER or index_only:
            continue
        chain_text = label + "".join(f"[{k!r}]" for k in keys)
        if bad is not None:
            found = "a None value" if bad[1] is None else f"keys {bad[1]}"
            failures.add((node.lineno, chain_text, f"key {bad[0]!r} missing ({found})"))
        elif reason is not None:
            unknown.setdefault(label, reason)
        else:
            checked[label] = checked.get(label, 0) + 1
    return sorted(failures), unknown, checked


def test_every_constant_key_the_draft_reads_from_a_repo_function_exists_in_its_returned_shape():
    failures, _unknown, _checked = check_draft_shapes()
    assert not failures, "\n".join(f"line {line}: {text}: {reason}" for line, text, reason in failures)


def test_the_names_the_gate_cannot_shape_are_exactly_the_documented_ones():
    _failures, unknown, _checked = check_draft_shapes()
    assert set(unknown) == set(DOCUMENTED_UNKNOWN), {k: unknown[k] for k in set(unknown) ^ set(DOCUMENTED_UNKNOWN) if k in unknown}


def test_the_readings_the_draft_reads_by_key_are_shaped_and_checked():
    """Each reading the draft subscripts with a string key has at least one chain the gate verified (not vacuous)."""
    _failures, _unknown, checked = check_draft_shapes()
    for name in ("scene_reading", "time_base_rec", "sr", "guard_result", "camera_guard_out", "state", "conv", "knife_log_state"):
        assert checked.get(name, 0) > 0, f"{name} is not shaped by the gate, so its keys are not checked"


def test_a_settle_key_with_one_letter_wrong_on_the_tuple_unpacked_name_is_a_failure():
    """conv is the second item of settle_start's return, unpacked at the caller: the tuple path must reach settle_check's dict."""
    source = DRAFT.read_text(encoding="utf-8")
    old = 'res = np.array(conv["residual_deg"])'
    assert source.count(old) == 1
    planted = source.replace(old, 'res = np.array(conv["residual_degs"])', 1)
    line = planted.count("\n", 0, planted.index('conv["residual_degs"]')) + 1
    failures, _unknown, _checked = check_draft_shapes(planted)
    assert any(f_line == line and "residual_degs" in text for f_line, text, _reason in failures), failures


def test_a_scene_reading_key_with_one_letter_wrong_is_a_failure():
    source = DRAFT.read_text(encoding="utf-8")
    old = 'scene_reading["base_offsets"]["right"]["pos_error_m"]'
    assert source.count(old) == 1
    planted = source.replace(old, old.replace('"base_offsets"', '"base_offset"'), 1)
    line = planted.count("\n", 0, planted.index('"base_offset"]')) + 1
    failures, _unknown, _checked = check_draft_shapes(planted)
    assert any(f_line == line and "base_offset" in text for f_line, text, _reason in failures), failures


def test_a_key_the_gap_reading_does_not_have_is_a_failure():
    source = DRAFT.read_text(encoding="utf-8")
    anchor = "    visual_run = t2_run_readings.read_guarded("
    assert source.count(anchor) == 1
    planted = source.replace(anchor, "    _planted_gap = gap_run['measured']\n" + anchor, 1)
    line = planted.count("\n", 0, planted.index("_planted_gap = gap_run['measured']")) + 1
    failures, _unknown, _checked = check_draft_shapes(planted)
    assert any(f_line == line and "measured" in text for f_line, text, _reason in failures), failures
