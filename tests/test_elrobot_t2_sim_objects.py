# SPDX-License-Identifier: Apache-2.0
"""A simulator object is passed only where its kind is used, and where it is started, the gate reads it (pure AST; no simulator).

The names of the draft are right and their kinds wrong (slots 1 and 2): a scene is an OmniGibson Scene (not a JSON dict), a robot is an
ElRobot (not a dict of its joints), and a call that subscripts a scene fails only when the simulator runs. The body of a rigid body is not
its prim path: PhysicsStepCoupler.__init__ calls str() on its knife_body and builds an Sdf.Path from it, so an object there is an error on
the first step (slot 2, the ``Ill-formed SdfPath`` warning). This gate types the names of the draft and of the loop modules (t2_episode_loop,
t2_physics_step, t2_run_readings), follows the calls they make into the T2 modules and into simfoundry/cutting (read only), and checks each
call that passes a simulator object:

  1. Kinds. A name is SCALAR (one simulator object: the environment, its scene, a robot, a rigid body, the knife, the board, og.sim), or
     CONTAINER (a dict or list of them: the environment's robots and external sensors, a robot's links and joints, a scene's objects), or DICT
     (a JSON object read from a file). The sources are reviewed (SCALAR_CALLS, SCALAR_ATTRS, CONTAINER_ATTRS, SIM_PATHS); a function returns
     the kind of its return expressions (one level: its parameters are untyped there). A name bound to two kinds is MIXED and is reported,
     not judged. A parameter's kind is what its callers pass (the fixed point over all the call sites in the modules above).
  2. Uses. For each parameter of the callee, the body's uses of it: SUBSCRIPT (param[...]), DICT_METHOD (param.items() / .get() / ...),
     NUMERIC (np.asarray(param), float(param), len(param), range(param), param < x), ARITHMETIC (param + ...), ITER (for x in param, a tuple
     unpacking of it, list(param) / dict(param) / sorted(param) / ..., *param), CONTAINS (x in param), STRING (str(param), Path(param),
     Sdf.Path(param), f"{param}", param.startswith(...) and the other string methods, "..." + param), ATTRIBUTE (param.attr). A use through
     a call to another function is followed one level per depth (a constructor's __init__ and super().__init__ too).
  3. Verdicts. A SCALAR argument whose parameter is used as SUBSCRIPT, DICT_METHOD, NUMERIC, ARITHMETIC, ITER, CONTAINS or STRING is a FAIL:
     a simulator object cannot be subscripted, iterated, searched, read as a number or turned into a path. A SCALAR argument whose parameter
     is documented as a path (its docstring says "path") is a FAIL by the documentation. A CONTAINER or DICT argument whose parameter is used
     only as an attribute is SUSPICIOUS (it is read as an object). What the gate cannot follow (a parameter stored in an attribute or a dict
     literal, which another function reads later) is UNJUDGED and documented below, pair by pair.
  4. Lifecycle. A class with a constructor and a start-like method (start, begin, attach, install; its own or inherited) must be started
     by the draft once the draft has built it: for each constructor the draft reaches (directly or through the functions it calls), the
     names the call is bound to must have one of those methods called on them in the draft. ``lifecycle_findings()`` lists them; a
     constructed class with no call is NOT_STARTED.

The hits are printed by hits() with the file, the line, the call, the argument, the parameter and its uses; the tests hold the real code's
hits exact (a FAIL on the real code is a defect, listed with its reason; SUSPICIOUS entries are listed with the reason). Planted copies (a bad
call inserted into the draft's text, or into a module's text) must FAIL on their own line.
"""

import ast
import re
import sys
from pathlib import Path

import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
REPO = Path(__file__).resolve().parents[1]
DRAFT = TWOARM / "episode_t2.py"
#: The loop side: the modules the draft's ports and readings are built and run in (their functions and closures are typed too).
LOOP_MODULES = ("t2_episode_loop", "t2_physics_step", "t2_run_readings")
sys.path.insert(0, str(TWOARM))

SCALAR, CONTAINER, DICT, MIXED, TEXT = "scalar", "container", "dict", "mixed", "text"
#: Calls whose result is a JSON object or a dict of plain values (reviewed: the file loaders the draft and the T2 modules call).
DICT_CALLS = {"load", "loads", "load_json_with_absolute_usd_paths", "load_pinned_layout", "load_t2_layout", "kitchen_plan", "read_json"}
#: Calls whose result is one simulator object (reviewed: the OmniGibson constructors the draft uses, and the scene's registry lookup).
SCALAR_CALLS = {"Environment", "USDObject", "DatasetObject", "ElRobot", "object_registry"}
#: Attributes of a simulator object that are one object, and those that are a dict or list of objects (reviewed: EntityPrim, Environment, Scene).
SCALAR_ATTRS = {"scene", "root_link"}
CONTAINER_ATTRS = {"robots", "external_sensors", "objects", "links", "joints", "collision_meshes"}
#: The module names whose attribute is a simulator object (og.sim, the global set by omnigibson's simulator).
SIM_PATHS = {"og.sim": SCALAR}
DICT_METHODS = {"items", "get", "keys", "values", "pop", "update", "setdefault", "copy"}
NUMERIC_CALLS = {"asarray", "array", "float", "int", "len", "abs", "sum", "min", "max", "range"}
#: Calls that iterate their argument (a simulator object is not iterable; a dict or list is).
ITER_CALLS = {"dict", "list", "tuple", "set", "frozenset", "sorted", "enumerate", "zip", "reversed", "iter", "any", "all"}
#: Calls and methods that take a path or a string (a rigid body given to them is not a path).
STRING_CALLS = {"str", "repr", "Path", "PurePath", "format"}
STRING_METHODS = {"startswith", "endswith", "split", "rsplit", "replace", "format", "strip", "lstrip", "rstrip", "join", "lower", "upper",
                  "removeprefix", "removesuffix", "encode"}
#: The methods that start an object's life (a subscription, a callback, a thread): a constructed object with one must be started.
START_METHODS = {"start", "begin", "attach", "install"}
ORDER_OPS = (ast.Lt, ast.LtE, ast.Gt, ast.GtE)
#: A parameter use that a simulator object cannot take (its kind of use, the reason it fails).
FAIL_FOR_SCALAR = {"subscript", "dict_method", "numeric", "arithmetic", "iter", "contains", "string"}
#: The uses a container or a dict takes: subscript, dict methods, iteration and containment (a numeric use fails for any kind).
OK_FOR_CONTAINER = {"subscript", "dict_method", "iter", "contains"}
FUNCS = (ast.FunctionDef, ast.AsyncFunctionDef)


def _own_nodes(stmts):
    """The nodes of a body, not descending into nested definitions (their names and uses are their own)."""
    stack = list(stmts)
    while stack:
        node = stack.pop()
        yield node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        stack.extend(ast.iter_child_nodes(node))


def _join(a, b):
    if a is None:
        return b
    if b is None or a == b:
        return a
    return MIXED


def _param_names(fnode):
    args = fnode.args
    return [a.arg for a in list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs)]


def _is_text(node):
    return (isinstance(node, ast.Constant) and isinstance(node.value, str)) or isinstance(node, ast.JoinedStr)


class Module:
    """A file of the draft or a module of the T2 side or of simfoundry: its functions (with their enclosing function), its import aliases,
    its top-level names, its classes, and the class of each method.

    label: the prefix of its callees in the report ("" for the draft, so its callees keep their names; the module's name otherwise).
    """

    def __init__(self, tree, name, label):
        self.tree, self.name, self.label = tree, name, label
        self.top = {n.name: n for n in tree.body if isinstance(n, FUNCS)}
        self.classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
        self.class_of = {}
        for cls in ast.walk(tree):
            if isinstance(cls, ast.ClassDef):
                for m in cls.body:
                    if isinstance(m, FUNCS):
                        self.class_of[id(m)] = cls
        self.funcs = [n for n in ast.walk(tree) if isinstance(n, FUNCS)]
        self.parent = {}
        for f in self.funcs:
            for node in _own_nodes(f.body):
                if isinstance(node, FUNCS):
                    self.parent[id(node)] = f
        self.nested = {}
        for f in self.funcs:
            self.nested.setdefault(f.name, f)
        self.aliases = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    self.aliases[a.asname or a.name.split(".")[0]] = a.name
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                for a in node.names:
                    self.aliases[a.asname or a.name] = f"{node.module}:{a.name}"


class Gate:
    """The kinds, the call hits and the lifecycle findings of the draft's text, and of the modules it reaches (read from their files, or
    from the texts in overrides)."""

    def __init__(self, source, overrides=None):
        overrides = overrides or {}
        self.draft = Module(ast.parse(source, filename="episode_t2.py"), "episode_t2", "")
        self._repo = {}
        self._returns = {}
        self.overrides = overrides
        self.mods = [self.draft]
        for name in LOOP_MODULES:
            mod = self.repo(name)
            if mod is not None:
                self.mods.append(mod)

    # ---- modules and callees
    def repo(self, name):
        """The module of a dotted name (simfoundry.cutting.og_cosim: read from the repository) or of a T2 name (read from the twoarm folder)."""
        if name not in self._repo:
            if name in self.overrides:
                text, path = self.overrides[name], TWOARM / f"{name}.py"
            else:
                path = (REPO / Path(*name.split(".")).with_suffix(".py")) if "." in name else TWOARM / f"{name}.py"
                text = path.read_text(encoding="utf-8") if path.is_file() else None
            self._repo[name] = Module(ast.parse(text, filename=str(path)), name, name) if text is not None else None
        return self._repo[name]

    def _class_method(self, module, cls, method):
        """(Module, FunctionDef) of a method of a class or of its bases, or None."""
        for n in cls.body:
            if isinstance(n, FUNCS) and n.name == method:
                return module, n
        for base in cls.bases:
            found_class = self.class_of_expr(module, base)
            if found_class is not None:
                found = self._class_method(found_class[0], found_class[1], method)
                if found is not None:
                    return found
        return None

    def class_of_expr(self, module, func):
        """(Module, ClassDef) of the class a name or an attribute of a module names, or None."""
        if isinstance(func, ast.Name):
            if func.id in module.classes:
                return module, module.classes[func.id]
            alias = module.aliases.get(func.id)
            if alias and ":" in alias:
                mod, member = alias.split(":")
                m = self.repo(mod)
                if m is not None and member in m.classes:
                    return m, m.classes[member]
            return None
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            alias = module.aliases.get(func.value.id)
            if alias and ":" not in alias:
                m = self.repo(alias)
                if m is not None and func.attr in m.classes:
                    return m, m.classes[func.attr]
            elif alias:
                pkg, member = alias.split(":")
                m = self.repo(f"{pkg}.{member}")
                if m is not None and func.attr in m.classes:
                    return m, m.classes[func.attr]
        return None

    def callee(self, func, scope_fn, module):
        """(Module, FunctionDef) of the function a call names: a def in the scope or in the module, a top-level function or a constructor
        (its __init__) of an imported module, or super().method of the class the scope is a method of."""
        if isinstance(func, ast.Name):
            if scope_fn is not None:
                for n in _own_nodes(scope_fn.body):
                    if isinstance(n, FUNCS) and n.name == func.id:
                        return module, n
            if func.id in module.top:
                return module, module.top[func.id]
            if func.id in module.classes:
                return self._class_method(module, module.classes[func.id], "__init__")
            if func.id in module.nested:
                return module, module.nested[func.id]
            alias = module.aliases.get(func.id)
            if alias and ":" in alias:
                mod, member = alias.split(":")
                return self._top(mod, member)
            return None
        if isinstance(func, ast.Attribute):
            if isinstance(func.value, ast.Call) and isinstance(func.value.func, ast.Name) and func.value.func.id == "super":
                cls = module.class_of.get(id(scope_fn)) if scope_fn is not None else None
                if cls is None:
                    return None
                for base in cls.bases:
                    found_class = self.class_of_expr(module, base)
                    if found_class is not None:
                        found = self._class_method(found_class[0], found_class[1], func.attr)
                        if found is not None:
                            return found
                return None
            if isinstance(func.value, ast.Name):
                alias = module.aliases.get(func.value.id)
                if alias and ":" not in alias:
                    return self._top(alias, func.attr)
                if alias:  # a package's member that is a module (from simfoundry.cutting import og_cosim)
                    pkg, member = alias.split(":")
                    if self.repo(f"{pkg}.{member}") is not None:
                        return self._top(f"{pkg}.{member}", func.attr)
        return None

    def _top(self, mod, name):
        m = self.repo(mod)
        if m is None:
            return None
        if name in m.top:
            return m, m.top[name]
        if name in m.classes:
            return self._class_method(m, m.classes[name], "__init__")
        return None

    def start_methods(self, module, cls):
        """The start-like methods a class has, its own and its bases' (START_METHODS)."""
        out = {n.name for n in cls.body if isinstance(n, FUNCS) and n.name in START_METHODS}
        for base in cls.bases:
            found_class = self.class_of_expr(module, base)
            if found_class is not None:
                out |= self.start_methods(found_class[0], found_class[1])
        return out

    # ---- kinds of expressions
    def kind(self, e, kinds, module):
        if isinstance(e, ast.Name):
            return kinds.get(e.id)
        if isinstance(e, ast.Attribute):
            path = None
            if isinstance(e.value, ast.Name):
                path = f"{e.value.id}.{e.attr}"
            if path in SIM_PATHS:
                return SIM_PATHS[path]
            base = self.kind(e.value, kinds, module)
            if base == SCALAR:
                if e.attr in SCALAR_ATTRS:
                    return SCALAR
                if e.attr in CONTAINER_ATTRS:
                    return CONTAINER
                if e.attr == "prim_path":  # the body's prim path: a string (the fix for the coupler's knife_body)
                    return TEXT
            return None
        if isinstance(e, ast.Subscript):
            base = self.kind(e.value, kinds, module)
            return SCALAR if base == CONTAINER else None
        if isinstance(e, ast.Call):
            func = e.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
            if name in SCALAR_CALLS:
                return SCALAR
            if name in DICT_CALLS:
                return DICT
            target = self.callee(func, None, module)
            if target is not None:
                callee_module, fn = target
                return self.return_kind(callee_module, fn)
            return None
        if isinstance(e, ast.DictComp):
            return CONTAINER if self.kind(e.value, self._with_comp(e.generators, kinds, module), module) == SCALAR else None
        if isinstance(e, ast.ListComp):
            return CONTAINER if self.kind(e.elt, self._with_comp(e.generators, kinds, module), module) == SCALAR else None
        if isinstance(e, ast.Dict):
            vals = [self.kind(v, kinds, module) for v in e.values]
            if vals and all(v == SCALAR for v in vals):
                return CONTAINER
            return DICT
        if isinstance(e, ast.IfExp):
            return _join(self.kind(e.body, kinds, module), self.kind(e.orelse, kinds, module))
        return None

    def _with_comp(self, generators, kinds, module):
        local = dict(kinds)
        for g in generators:
            for name, k in self._targets_of(g.target, g.iter, kinds, module):
                local[name] = _join(local.get(name), k)
        return local

    def _targets_of(self, target, it, kinds, module):
        """(name, kind) for each name bound by a loop or comprehension target over the iterable."""
        out = []
        if isinstance(target, ast.Name):
            ik = self.kind(it, kinds, module)
            if ik == CONTAINER:
                out.append((target.id, SCALAR))
            elif isinstance(it, ast.Call) and isinstance(it.func, ast.Attribute) and it.func.attr == "values" \
                    and self.kind(it.func.value, kinds, module) == CONTAINER:
                out.append((target.id, SCALAR))
        elif isinstance(target, ast.Tuple) and isinstance(it, ast.Call) and isinstance(it.func, ast.Attribute) and it.func.attr == "items" \
                and self.kind(it.func.value, kinds, module) == CONTAINER and len(target.elts) == 2 and isinstance(target.elts[1], ast.Name):
            out.append((target.elts[1].id, SCALAR))
        elif isinstance(target, ast.Tuple) and isinstance(it, (ast.Tuple, ast.List)):
            for pos, elt in enumerate(target.elts):
                if isinstance(elt, ast.Name):
                    ks = {self.kind(row.elts[pos], kinds, module) for row in it.elts
                          if isinstance(row, (ast.Tuple, ast.List)) and pos < len(row.elts)}
                    if len(ks) == 1:
                        out.append((elt.id, ks.pop()))
        return out

    def return_kind(self, module, fn):
        key = (id(module), id(fn))
        if key in self._returns:
            return self._returns[key]
        self._returns[key] = None
        kinds = self.scope_kinds(fn, module, {})
        out = None
        for n in _own_nodes(fn.body):
            if isinstance(n, ast.Return) and n.value is not None:
                out = _join(out, self.kind(n.value, kinds, module))
        self._returns[key] = out
        return out

    def scope_kinds(self, fn, module, param_kinds):
        """The kinds of a function's names: its parameters (from the callers), then its bindings, to a fixed point."""
        kinds = {p: param_kinds.get(p) for p in _param_names(fn)}
        for _ in range(3):
            changed = False
            for n in _own_nodes(fn.body):
                pairs = []
                if isinstance(n, ast.Assign):
                    for t in n.targets:
                        if isinstance(t, ast.Name):
                            pairs.append((t.id, self.kind(n.value, kinds, module)))
                        elif isinstance(t, ast.Tuple) and isinstance(n.value, ast.Tuple) and len(t.elts) == len(n.value.elts):
                            for elt, val in zip(t.elts, n.value.elts):
                                if isinstance(elt, ast.Name):
                                    pairs.append((elt.id, self.kind(val, kinds, module)))
                elif isinstance(n, (ast.For, ast.AsyncFor)):
                    pairs += self._targets_of(n.target, n.iter, kinds, module)
                elif isinstance(n, (ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp)):
                    for g in n.generators:
                        pairs += self._targets_of(g.target, g.iter, kinds, module)
                for name, k in pairs:
                    if name in _param_names(fn) and kinds.get(name) is not None and k is None:
                        continue
                    new = _join(kinds.get(name), k)
                    if new != kinds.get(name):
                        kinds[name] = new
                        changed = True
            if not changed:
                break
        return kinds

    # ---- uses of a parameter in a callee
    def uses(self, fn, pname, module=None, depth=3):
        """The uses of a parameter in its function, and, when the function passes the parameter on to another function, that function's
        uses of the parameter it receives (up to depth levels; a use through a call is marked 'via')."""
        module = module or self.draft
        out = self._direct_uses(fn, pname)
        if depth <= 0:
            return out
        for n in _own_nodes(fn.body):
            if not isinstance(n, ast.Call):
                continue
            target = self.callee(n.func, fn, module)
            if target is None:
                continue
            callee_module, callee_fn = target
            for cparam, arg in self._args(n, callee_fn):
                if isinstance(arg, ast.Name) and arg.id == pname:
                    out += [("via", n.lineno)] + self.uses(callee_fn, cparam, callee_module, depth - 1)
        return sorted(set(out), key=lambda u: (u[1], u[0]))

    def _direct_uses(self, fn, pname):
        def is_p(node):
            return isinstance(node, ast.Name) and node.id == pname

        out = []
        for n in _own_nodes(fn.body):
            if isinstance(n, ast.Subscript) and is_p(n.value):
                out.append(("subscript", n.lineno))
            elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and is_p(n.func.value):
                out.append(("dict_method" if n.func.attr in DICT_METHODS else "attribute", n.lineno))
            elif isinstance(n, ast.Attribute) and is_p(n.value):
                out.append(("attribute", n.lineno))
            elif isinstance(n, ast.Call):
                name = n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", None)
                if name in NUMERIC_CALLS and any(is_p(a) for a in n.args):
                    out.append(("numeric", n.lineno))
                if name in ITER_CALLS and any(is_p(a) for a in n.args):
                    out.append(("iter", n.lineno))
                if any(isinstance(a, ast.Starred) and is_p(a.value) for a in n.args):
                    out.append(("iter", n.lineno))
            elif isinstance(n, ast.BinOp) and any(is_p(s) for s in (n.left, n.right)):
                out.append(("arithmetic", n.lineno))
            elif isinstance(n, (ast.For, ast.AsyncFor)) and is_p(n.iter):
                out.append(("iter", n.lineno))
            elif isinstance(n, ast.Assign) and is_p(n.value) and any(isinstance(t, (ast.Tuple, ast.List)) for t in n.targets):
                out.append(("iter", n.lineno))  # a tuple unpacking iterates its value
            elif isinstance(n, ast.Compare):
                if any(is_p(c) for c, op in zip(n.comparators, n.ops) if isinstance(op, (ast.In, ast.NotIn))):
                    out.append(("contains", n.lineno))
                if any(isinstance(op, ORDER_OPS) for op in n.ops) and (is_p(n.left) or any(is_p(c) for c in n.comparators)):
                    out.append(("numeric", n.lineno))
            elif isinstance(n, ast.Dict) and any(k is None and is_p(v) for k, v in zip(n.keys, n.values)):
                out.append(("iter", n.lineno))  # {**param}
            elif isinstance(n, (ast.List, ast.Tuple)) and any(isinstance(e, ast.Starred) and is_p(e.value) for e in n.elts):
                out.append(("iter", n.lineno))  # [*param]
        out += self._string_uses(fn, pname)
        out += self._stored_string_uses(fn, pname)
        return sorted(set(out), key=lambda u: (u[1], u[0]))

    def _stored_string_uses(self, fn, pname):
        """A parameter stored on self (self.x = p) and read as a string in the same function (str(self.x), Sdf.Path(self.x), ...)."""
        stored = set()
        for n in _own_nodes(fn.body):
            if isinstance(n, ast.Assign) and isinstance(n.value, ast.Name) and n.value.id == pname:
                for t in n.targets:
                    if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self":
                        stored.add(t.attr)
        if not stored:
            return []
        out = []
        for n in _own_nodes(fn.body):
            if isinstance(n, ast.Call):
                name = n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", None)
                arg_is_stored = any(isinstance(a, ast.Attribute) and isinstance(a.value, ast.Name) and a.value.id == "self"
                                    and a.attr in stored for a in n.args)
                if name in STRING_CALLS and arg_is_stored:
                    out.append(("string", n.lineno))
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Attribute) \
                    and isinstance(n.func.value.value, ast.Name) and n.func.value.value.id == "self" and n.func.value.attr in stored \
                    and n.func.attr in STRING_METHODS:
                out.append(("string", n.lineno))
        return out

    def _string_uses(self, fn, pname):
        """The uses that make a parameter a string or a path: str(p), Sdf.Path(p), f"{p}", p.startswith(...), "..." + p."""
        def is_p(node):
            return isinstance(node, ast.Name) and node.id == pname

        out = []
        for n in _own_nodes(fn.body):
            if isinstance(n, ast.Call):
                name = n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", None)
                if name in STRING_CALLS and any(is_p(a) for a in n.args):
                    out.append(("string", n.lineno))
                if isinstance(n.func, ast.Attribute) and is_p(n.func.value) and n.func.attr in STRING_METHODS:
                    out.append(("string", n.lineno))
            elif isinstance(n, ast.JoinedStr) and any(isinstance(v, ast.FormattedValue) and is_p(v.value) for v in n.values):
                out.append(("string", n.lineno))
            elif isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Mod)) \
                    and ((is_p(n.left) and _is_text(n.right)) or (is_p(n.right) and _is_text(n.left))):
                out.append(("string", n.lineno))
        return out

    def documented_path(self, module, fn, pname):
        """Whether the docstrings of the function (and of its class, for a method) say that the parameter is a path."""
        docs = [ast.get_docstring(fn) or ""]
        cls = module.class_of.get(id(fn))
        if cls is not None:
            docs.append(ast.get_docstring(cls) or "")
        for doc in docs:
            for line in doc.splitlines():
                m = re.match(r"\s*(\w+)\s*:\s*(.*)", line)
                if m and m.group(1) == pname and re.search(r"\bpath\b", m.group(2), re.IGNORECASE):
                    return True
        return False

    def verdict(self, kind, uses):
        kinds_used = {u[0] for u in uses} - {"via"}
        if kind == MIXED or kind is None:
            return "UNKNOWN", "a MIXED or unknown kind is not judged"
        if kind == TEXT:
            return "OK", "a string (a prim path or a name) is what the callee's string uses take"
        if not kinds_used:
            return "UNJUDGED", "the callee does not use the parameter in its body (it stores or hands it on)"
        if kind == SCALAR:
            bad = kinds_used & FAIL_FOR_SCALAR
            return ("FAIL", f"a simulator object used as {sorted(bad)}") if bad else ("OK", "")
        if "numeric" in kinds_used:
            return "FAIL", "a container or dict used as a number"
        if kinds_used & OK_FOR_CONTAINER:
            return "OK", ""
        if kinds_used <= {"attribute", "dict_method"}:
            return "SUSPICIOUS", "a container or dict used only as an object (its attributes)"
        return "OK", ""

    # ---- the whole gate
    def run(self):
        """(params, scope): the kind each parameter of each function gets from its callers, and each function's names' kinds."""
        params = {}  # (id(fn), name) -> kind from the call sites
        scope = {}
        for _ in range(4):
            scope = {}
            for module in self.mods:
                for f in sorted(module.funcs, key=lambda x: x.lineno):
                    parent = module.parent.get(id(f))
                    closure = dict(scope[id(parent)]) if parent is not None and id(parent) in scope else {}
                    pk = {p: params.get((id(f), p)) for p in _param_names(f)}
                    closure.update(self.scope_kinds(f, module, pk))
                    scope[id(f)] = closure
            new = {}
            for module in self.mods:
                for f in module.funcs:
                    for n in _own_nodes(f.body):
                        if isinstance(n, ast.Call):
                            target = self.callee(n.func, f, module)
                            if target is None:
                                continue
                            callee_module, fn = target
                            for pname, arg in self._args(n, fn):
                                k = self.kind(arg, scope[id(f)], module)
                                if k is not None:
                                    new[(id(fn), pname)] = _join(new.get((id(fn), pname)), k)
            if new == params:
                break
            params = new
        return params, scope

    def _args(self, call, fn):
        names = _param_names(fn)
        positional = [a.arg for a in list(fn.args.posonlyargs) + list(fn.args.args)]
        if positional and positional[0] == "self":  # a method or a constructor: the call does not pass self
            positional = positional[1:]
        for i, a in enumerate(call.args):
            if isinstance(a, ast.Starred) or i >= len(positional):
                break
            yield positional[i], a
        for kw in call.keywords:
            if kw.arg and kw.arg in names:
                yield kw.arg, kw.value

    def calls(self):
        """Every (module, call, callee module, callee function, parameter, argument, kind) with a kind the gate knows."""
        params, scope = self.run()
        for module in self.mods:
            for f in module.funcs:
                for n in _own_nodes(f.body):
                    if not isinstance(n, ast.Call):
                        continue
                    target = self.callee(n.func, f, module)
                    if target is None:
                        continue
                    callee_module, fn = target
                    for pname, arg in self._args(n, fn):
                        kind = self.kind(arg, scope[id(f)], module)
                        if kind is not None:
                            yield module, n, callee_module, fn, pname, arg, kind

    def hits(self):
        out = []
        for module, n, callee_module, fn, pname, arg, kind in self.calls():
            uses = self.uses(fn, pname, callee_module)
            verdict, why = self.verdict(kind, uses)
            if kind == SCALAR and self.documented_path(callee_module, fn, pname):
                verdict, why = "FAIL", "a simulator object given where the callee documents a path"
            if verdict in ("FAIL", "SUSPICIOUS"):
                label = callee_module.label
                out.append({"file": module.name, "line": n.lineno, "call": ast.unparse(n)[:90], "arg": ast.unparse(arg)[:40], "kind": kind,
                            "callee": f"{label + '.' if label else ''}{fn.name}", "param": pname, "uses": uses, "verdict": verdict,
                            "why": why})
        return sorted({(h["file"], h["line"], h["callee"], h["param"], h["verdict"]): h for h in out}.values(),
                      key=lambda h: (h["file"], h["line"], h["param"]))

    # ---- the lifecycle: what the draft constructs and whether it starts it
    def constructed(self, module, fn, depth=3):
        """(Module, ClassDef) of each class the function constructs, in its own body or in the functions it calls (up to depth)."""
        out = set()
        for n in _own_nodes(fn.body):
            if isinstance(n, ast.Call):
                found_class = self.class_of_expr(module, n.func)
                if found_class is not None:
                    out.add(found_class)
                elif depth > 0:
                    target = self.callee(n.func, fn, module)
                    if target is not None and target[1] is not fn:
                        out |= self.constructed(target[0], target[1], depth - 1)
        return out

    def startable_classes(self, modules):
        """Every class with a constructor and a start-like method (its own or inherited), in the given modules: (module name, class name,
        start methods) sorted."""
        out = []
        for module in modules:
            for name, cls in module.classes.items():
                methods = self.start_methods(module, cls)
                if methods and self._class_method(module, cls, "__init__") is not None:
                    out.append((module.name, name, tuple(sorted(methods))))
        return sorted(out)

    def lifecycle_findings(self):
        """For each startable class the draft's main constructs (directly, or through the calls it makes): the line of the construction,
        the names the result is bound to, and whether the draft calls one of its start methods on one of those names."""
        main = next(n for n in self.draft.tree.body if isinstance(n, FUNCS) and n.name == "main")
        findings = []
        for st in main.body:
            for node in _own_nodes([st]):
                if not isinstance(node, ast.Assign) and not isinstance(node, ast.Expr):
                    continue
                value = node.value
                if value is None:
                    continue
                bound = []
                if isinstance(node, ast.Assign):
                    for t in node.targets:
                        bound += [x.id for x in ast.walk(t) if isinstance(x, ast.Name)]
                for call in [c for c in ast.walk(value) if isinstance(c, ast.Call)]:
                    constructed = set()
                    found_class = self.class_of_expr(self.draft, call.func)
                    if found_class is not None:
                        constructed.add(found_class)
                    else:
                        target = self.callee(call.func, main, self.draft)
                        if target is not None:
                            constructed = self.constructed(target[0], target[1])
                    for cmod, cls in sorted(constructed, key=lambda t: (t[0].name, t[1].name)):
                        methods = self.start_methods(cmod, cls)
                        if not methods:
                            continue
                        started = any(isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr in methods
                                      and isinstance(c.func.value, ast.Name) and c.func.value.id in bound
                                      for c in ast.walk(self.draft.tree))
                        findings.append({"line": call.lineno, "call": ast.unparse(call)[:70], "module": cmod.name, "class": cls.name,
                                         "methods": sorted(methods), "bound": bound, "started": started})
        return sorted({(f["line"], f["class"], tuple(f["bound"])): f for f in findings}.values(), key=lambda f: f["line"])


def hits(source=None, overrides=None):
    """The gate's FAIL and SUSPICIOUS hits over the draft (or a copy of its text) and the modules it reaches (or copies in overrides)."""
    text = DRAFT.read_text(encoding="utf-8") if source is None else source
    return Gate(text, overrides).hits()


def _fail_lines(found, file="episode_t2"):
    return sorted({h["line"] for h in found if h["verdict"] == "FAIL" and h["file"] == file})


def test_the_positive_control_a_scene_passed_to_a_function_that_subscripts_it_is_a_fail():
    """Planted: the draft's own scene (an environment's Scene) passed to background_names_of, which subscripts its argument (a dict)."""
    source = DRAFT.read_text(encoding="utf-8")
    anchor = "    scene = env.scene\n"
    assert source.count(anchor) == 1
    planted = source.replace(anchor, anchor + "    _planted_names = t2_run_readings.background_names_of(scene)\n", 1)
    line = planted.count("\n", 0, planted.index("_planted_names = t2_run_readings")) + 1
    found = hits(planted)
    assert any(h["line"] == line and h["verdict"] == "FAIL" and h["param"] == "scene" and h["kind"] == SCALAR for h in found), found


def test_a_knife_passed_to_a_dict_function_is_a_fail_planted():
    source = DRAFT.read_text(encoding="utf-8")
    anchor = "    scene = env.scene\n"
    planted = source.replace(anchor, anchor + "    _planted_bg = t2_run_readings.background_names_of(knife)\n", 1)
    line = planted.count("\n", 0, planted.index("_planted_bg = t2_run_readings")) + 1
    found = hits(planted)
    assert any(h["line"] == line and h["verdict"] == "FAIL" for h in found), found


def test_a_scene_passed_to_a_function_that_only_takes_its_objects_is_not_a_fail():
    """Negative control: place_robots reads its scene through attributes only (object_registry, objects)."""
    found = hits(DRAFT.read_text(encoding="utf-8"))
    place = [h for h in found if h["callee"].endswith("place_robots")]
    assert not [h for h in place if h["verdict"] == "FAIL"], place


def test_the_real_code_has_no_fail_hit():
    """The draft (its knife body is its prim path, the coupler is started) and the modules it reaches: no simulator object is subscripted,
    iterated, searched, read as a number, or turned into a path where it is passed. Held exact: the list is empty."""
    found = hits()
    fails = [(h["file"], h["line"], h["callee"], h["param"], h["why"]) for h in found if h["verdict"] == "FAIL"]
    assert fails == [], fails


def test_a_robot_passed_to_a_function_that_subscripts_it_is_a_fail_planted():
    source = DRAFT.read_text(encoding="utf-8")
    anchor = "    scene = env.scene\n"
    planted = source.replace(anchor, anchor + "    _planted_robot = t2_run_readings.background_names_of(right)\n", 1)
    line = planted.count("\n", 0, planted.index("_planted_robot = t2_run_readings")) + 1
    found = hits(planted)
    assert any(h["line"] == line and h["verdict"] == "FAIL" and h["kind"] == SCALAR for h in found), found


def test_a_layout_dict_passed_to_a_function_that_reads_only_its_attributes_is_suspicious_planted():
    """board_object reads its scene through an attribute (object_registry); a JSON layout dict handed to it is read as an object."""
    source = DRAFT.read_text(encoding="utf-8")
    anchor = "    scene = env.scene\n"
    planted = source.replace(anchor, anchor + "    _planted_layout = t2_scene_apply.board_object({\"layout\": \"pinned\"})\n", 1)
    line = planted.count("\n", 0, planted.index("_planted_layout = t2_scene_apply")) + 1
    found = hits(planted)
    assert any(h["line"] == line and h["verdict"] == "SUSPICIOUS" and h["kind"] == DICT for h in found), found


def test_the_simulator_itself_passed_to_a_function_that_subscripts_it_is_a_fail_planted():
    """og.sim (the simulator, a source of SCALAR) passed where a dict is read by subscript."""
    source = DRAFT.read_text(encoding="utf-8")
    anchor = "    scene = env.scene\n"
    planted = source.replace(anchor, anchor + "    _planted_sim = t2_run_readings.background_names_of(og.sim)\n", 1)
    line = planted.count("\n", 0, planted.index("_planted_sim = t2_run_readings")) + 1
    found = hits(planted)
    assert any(h["line"] == line and h["verdict"] == "FAIL" and h["kind"] == SCALAR for h in found), found


def test_a_robot_passed_to_make_ports_as_the_joint_map_is_a_fail_planted():
    """make_ports unpacks its joint_map (a tuple of indices and the gear); a robot there is unpacked as a sequence: a FAIL, on the draft's line."""
    source = DRAFT.read_text(encoding="utf-8")
    anchor = "joint_map=(dL, dR, ARM, JAW_2, GEAR_M_PER_RAD)"
    assert source.count(anchor) == 1
    planted = source.replace(anchor, "joint_map=left", 1)
    call_line = planted.count("\n", 0, planted.index("ports = t2_episode_loop.make_ports(")) + 1  # the call starts here; the keyword is on a later line
    found = hits(planted)
    assert any(h["file"] == "episode_t2" and h["line"] == call_line and h["verdict"] == "FAIL" and h["param"] == "joint_map" for h in found), found


def test_a_scene_passed_to_run_episode_loop_as_the_rows_is_a_fail_planted():
    """run_episode_loop copies its rows with dict(rows) and reads them by code; the simulator's scene there is iterated and subscripted."""
    source = DRAFT.read_text(encoding="utf-8")
    anchor = 'ticks_result = t2_episode_loop.run_episode_loop(PHASES, rows, ports, press, start_target=cur["target"])'
    assert source.count(anchor) == 1
    planted = source.replace(anchor, anchor.replace("PHASES, rows,", "PHASES, scene,", 1), 1)
    line = planted.count("\n", 0, planted.index("PHASES, scene,")) + 1
    found = hits(planted)
    assert any(h["file"] == "episode_t2" and h["line"] == line and h["verdict"] == "FAIL" and h["param"] == "rows" for h in found), found


def test_a_simulator_object_passed_to_a_loop_closure_that_reads_it_as_a_dict_is_a_fail_planted():
    """Loop side: make_ports' closure read_joints reads ``left`` by method only; a planted line in make_ports reads it as a dict."""
    text = (TWOARM / "t2_episode_loop.py").read_text(encoding="utf-8")
    anchor = "    robots = {\"left\": left, \"right\": right}\n"
    assert text.count(anchor) == 1
    planted = text.replace(anchor, anchor + "    _planted_read = dict(left)\n", 1)
    line = planted.count("\n", 0, planted.index("_planted_read = dict(left)")) + 1
    found = hits(overrides={"t2_episode_loop": planted})
    # the verdict lands on the draft's call (the argument is the draft's), and its uses name the planted line inside make_ports
    assert any(h["file"] == "episode_t2" and h["callee"].endswith("make_ports") and h["param"] == "left" and h["verdict"] == "FAIL"
               and ("iter", line) in h["uses"] for h in found), found


# ---- the path defect: a body given where a prim path is read (slot 2), and the fix that passes the prim path
BUILD_CALL = "solver, coupling, coupler, sim_from_world = t2_mpm_tofu.build_run_solver(plan_kitchen, knife.root_link.prim_path, DEVICE, board_top_start_mm / 1e3)"
DEFECT_BODY = "knife.root_link, DEVICE"  # the defect of slot 2: the body where its prim path is read


def test_the_body_passed_where_the_prim_path_belongs_is_a_fail_through_the_coupler_planted():
    """The defect's copy: the knife's body (an object) where build_run_solver hands knife_body on to the coupler, whose __init__ calls
    str() on it (a use down two levels, through super().__init__)."""
    source = DRAFT.read_text(encoding="utf-8")
    assert source.count(BUILD_CALL) == 1
    planted = source.replace("knife.root_link.prim_path, DEVICE", DEFECT_BODY, 1)
    line = planted.count("\n", 0, planted.index(DEFECT_BODY)) + 1
    found = hits(planted)
    hit = [h for h in found if h["file"] == "episode_t2" and h["line"] == line and h["param"] == "knife_body"]
    assert hit and hit[0]["verdict"] == "FAIL" and any(u[0] == "string" for u in hit[0]["uses"]), hit


def test_the_whole_knife_object_passed_where_the_prim_path_belongs_is_a_fail_planted():
    """Planted: the knife (the whole USD object, not its body) is a SCALAR too, and the same string use takes it: a FAIL."""
    source = DRAFT.read_text(encoding="utf-8")
    planted = source.replace("knife.root_link.prim_path, DEVICE", "knife, DEVICE", 1)
    line = planted.count("\n", 0, planted.index("knife, DEVICE")) + 1
    found = hits(planted)
    assert any(h["file"] == "episode_t2" and h["line"] == line and h["verdict"] == "FAIL" and h["param"] == "knife_body" for h in found), found


def test_the_real_prim_path_call_is_judged_ok():
    """Negative control: knife.root_link.prim_path is a string (TEXT); the callee's str() and Sdf.Path take it, so the call is OK."""
    source = DRAFT.read_text(encoding="utf-8")
    line = source.count("\n", 0, source.index("knife.root_link.prim_path, DEVICE")) + 1
    gate = Gate(source)
    judged = [(n.lineno, pname, kind, gate.verdict(kind, gate.uses(fn, pname, cm))[0])
              for module, n, cm, fn, pname, arg, kind in gate.calls()
              if module.name == "episode_t2" and n.lineno == line and pname == "knife_body"]
    assert judged == [(line, "knife_body", TEXT, "OK")], judged


def test_the_coupler_the_draft_builds_is_started_on_the_real_draft():
    """The step coupler built by build_run_solver (TwoToolStepCoupler, whose start is PhysicsStepCoupler's) is started by the draft on a
    name it is bound to (coupler.start(), inside the try of the tick loop)."""
    found = Gate(DRAFT.read_text(encoding="utf-8")).lifecycle_findings()
    coupler = [f for f in found if f["class"] == "TwoToolStepCoupler"]
    assert coupler and coupler[0]["started"] is True, found
    assert "coupler" in coupler[0]["bound"] and coupler[0]["methods"] == ["start"], coupler
    assert [f for f in found if not f["started"]] == [], "every startable object the draft constructs must be started"


def test_removing_the_coupler_start_is_a_not_started_mutant_planted():
    """Planted: the draft's coupler.start() removed: the coupler is built and never started, so the finding is not started (a FAIL)."""
    source = DRAFT.read_text(encoding="utf-8")
    anchor = "    coupler.start()\n"
    assert source.count(anchor) == 1
    found = Gate(source.replace(anchor, "", 1)).lifecycle_findings()
    coupler = [f for f in found if f["class"] == "TwoToolStepCoupler"]
    assert coupler and coupler[0]["started"] is False, found


def test_a_mutant_that_stores_the_body_and_builds_the_path_from_self_is_still_a_fail():
    """Planted in simfoundry/cutting/og_cosim.py (read only, through overrides): the constructor keeps the body (no str()) and builds the
    Sdf.Path from self.knife_body. The stored value is still read as a path, so the call with the defect's body is still a FAIL."""
    cosim = (REPO / "simfoundry" / "cutting" / "og_cosim.py").read_text(encoding="utf-8")
    anchor = "self.knife_body = str(knife_body)"
    assert cosim.count(anchor) == 1
    mutant = cosim.replace(anchor, "self.knife_body = knife_body", 1)
    source = DRAFT.read_text(encoding="utf-8").replace("knife.root_link.prim_path, DEVICE", DEFECT_BODY, 1)
    line = source.count("\n", 0, source.index(DEFECT_BODY)) + 1
    found = hits(source, overrides={"simfoundry.cutting.og_cosim": mutant})
    fails = [h for h in found if h["file"] == "episode_t2" and h["line"] == line and h["verdict"] == "FAIL" and h["param"] == "knife_body"]
    assert fails, found


def test_the_documented_path_is_read_from_the_docstring_of_the_constructor_class():
    """PhysicsStepCoupler documents knife_body as a prim path; coupling is not a path."""
    gate = Gate(DRAFT.read_text(encoding="utf-8"))
    cosim = gate.repo("simfoundry.cutting.og_cosim")
    cls = cosim.classes["PhysicsStepCoupler"]
    init = next(n for n in cls.body if isinstance(n, FUNCS) and n.name == "__init__")
    assert gate.documented_path(cosim, init, "knife_body") is True
    assert gate.documented_path(cosim, init, "coupling") is False


def test_the_startable_classes_are_exactly_the_listed_ones():
    """Every class with a constructor and a start-like method in the cutting package and the T2 folder (its own or inherited start)."""
    gate = Gate(DRAFT.read_text(encoding="utf-8"))
    mods = [gate.repo(f"simfoundry.cutting.{p.stem}") for p in sorted((REPO / "simfoundry" / "cutting").glob("*.py"))]
    mods += [gate.repo(p.stem) for p in sorted(TWOARM.glob("*.py"))]
    listed = gate.startable_classes([m for m in mods if m is not None])
    expected = [
        ("simfoundry.cutting.og_cosim", "PhysicsStepCoupler", ("start",)),
        ("simfoundry.cutting.og_two_tool_cosim", "TwoToolStepCoupler", ("start",)),
        ("t2_episode_loop", "PressDriver", ("start",)),
    ]
    assert listed == expected, listed


#: The pairs the gate cannot judge, with the reason: a parameter the callee stores in a container or an attribute, or hands to a loop (the
#: gate follows a parameter through a direct call, not through a container, an attribute or a loop over a literal). Held exact: a pair that
#: becomes judged, or a new one, is re-entered here.
DOCUMENTED_UNJUDGED = {
    ("t2_scene_apply.place_robots", "left"): "the callee loops over (side, robot) pairs of literals: the robot's uses are not followed",
    ("t2_scene_apply.place_robots", "right"): "the callee loops over (side, robot) pairs of literals: the robot's uses are not followed",
    ("t2_run_readings.make_step_readings", "knife_link"): "stored in the callee's result (its readings), not used in its body",
    ("t2_run_readings.make_step_readings", "left_links"): "stored in the callee's result (its readings), not used in its body",
    ("t2_run_readings.make_step_readings", "right_links"): "stored in the callee's result (its readings), not used in its body",
    ("t2_episode_loop.make_ports", "board"): "stored in the ports' dict, which the loop reads later (the closures read it by method)",
    ("t2_episode_loop.make_ports", "left"): "stored in the ports' dict, which the loop reads later (the closures read it by method)",
    ("t2_episode_loop.make_ports", "right"): "stored in the ports' dict, which the loop reads later (the closures read it by method)",
    ("t2_start_guard.run_record", "prov"): "stored in the record (a dict built by the callee)",
    ("t2_start_guard.write_provenance_record", "record"): "written into a file by the callee (json)",
    ("t2_finish.input_record_of", "asset_guard"): "stored in the record of the input",
    ("t2_slice.plan_corner_thickness_mm", "plan"): "read by a helper not followed",
    ("camera_guard_arms.guard_record", "mounts"): "stored in the guard record",
    ("t2_early_notes.merge", "updates"): "merged into the notes dict and written as JSON by the callee (not a use of its items)",
}


def test_the_pairs_the_gate_cannot_judge_are_exactly_the_documented_ones():
    found = Gate(DRAFT.read_text(encoding="utf-8"))
    unjudged = set()
    for module, n, callee_module, fn, pname, arg, kind in found.calls():
        uses = found.uses(fn, pname, callee_module)
        if found.verdict(kind, uses)[0] == "UNJUDGED":
            unjudged.add((f"{callee_module.label + '.' if callee_module.label else ''}{fn.name}", pname))
    assert unjudged == set(DOCUMENTED_UNJUDGED), {"new": sorted(unjudged - set(DOCUMENTED_UNJUDGED)), "gone": sorted(set(DOCUMENTED_UNJUDGED) - unjudged)}
