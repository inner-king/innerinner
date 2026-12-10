# SPDX-License-Identifier: Apache-2.0
"""Call-signature check of a T2 episode copy (episode_t2.py): every call that can be bound to a definition in this repo, bound to its
parameters. Pure AST: the repo's modules are parsed, never imported.

A call is bound when its target is one of these:

* ``alias.func(...)`` where ``alias`` is ``import X`` or ``import X as alias`` and ``X.py`` is a file in the repo directory;
* ``func(...)`` where ``func`` is ``from X import func`` of such a module;
* ``func(...)`` to a function or a class defined at the top level of the copy itself, when no function of the copy rebinds the name.

A class is bound through its own ``__init__``; a class without one is not bound. A bound call that does not fit the parameters (a keyword
they do not take, a required argument missing, too many positional arguments, a keyword given twice) is a problem. A module attribute the
module's file does not define at all is a problem too.

Every other call is counted under the reason it was not bound, and the report prints the count and the lines for each reason, so that no
call is hidden: the module is outside the repo (numpy, omnigibson, ...), the call has ``*`` or ``**`` unpacking, the receiver is a variable
(an object's method), the name is a builtin, the definition is decorated, assigned, defined inside a branch or re-exported, the module has a
star import, the class has no own ``__init__``, the alias is ambiguous or relative, and so on.

The binding follows Python's rules for the parameters: positional-only, positional-or-keyword, ``*args``, keyword-only and ``**kwargs``.
The tests check it against :meth:`inspect.Signature.bind`.

Usage:
    python check_t2_calls.py <episode_t2.py> [--repo <directory of the repo modules>]
Exit status 0 when there is no problem; 1 otherwise.
"""

import ast
import builtins
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
FUNCTION_NODES = (ast.FunctionDef, ast.AsyncFunctionDef)
BRANCH_NODES = (ast.If, ast.Try, ast.With, ast.For, ast.While, ast.Match)
BUILTIN_NAMES = frozenset(dir(builtins))

REASON_EXTERNAL = "module outside the repo (not checked)"
REASON_DOTTED = "dotted module import (not checked)"
REASON_RELATIVE = "relative import (not checked)"
REASON_AMBIGUOUS = "module alias bound to two modules (not checked)"
REASON_ALIAS_REBOUND = "module alias rebound in a function (not checked)"
REASON_STAR_ARGS = "*args or **kwargs at the call site (not bound)"
REASON_METHOD = "object method: the receiver is a variable (not checked)"
REASON_EXPR = "call result or subscript as the receiver (not checked)"
REASON_CHAIN = "attribute chain on a repo module (not checked)"
REASON_BUILTIN = "builtin or name not defined in the copy (not checked)"
REASON_REBOUND = "name rebound in a function of the copy (not checked)"
REASON_BRANCH = "defined inside a branch of its module (not checked)"
REASON_DECORATED = "decorated: the signature may change (not checked)"
REASON_ASSIGNED = "assigned at module level, not a def (not checked)"
REASON_REEXPORT = "re-exported: imported into the module, not defined in it (not checked)"
REASON_STAR_MODULE = "module has a star import: the name is unknown (not checked)"
REASON_NO_INIT = "class without its own __init__ (not checked)"
REASON_CLASS_DECORATED = "decorated class (not checked)"


@dataclass(frozen=True)
class Problem:
    """A call that does not fit its definition, or an attribute the module does not define: its line, the call, and the detail."""

    line: int
    call: str
    kind: str  # "bind" or "no_such_attribute"
    detail: str


@dataclass
class Result:
    """The check's output for one file: the problems, the count bound, and the skipped calls by reason (each with its lines)."""

    total_calls: int = 0
    bound: int = 0
    problems: list = field(default_factory=list)
    skipped: dict = field(default_factory=lambda: defaultdict(list))  # reason -> [line]


def bind_error(args, n_positional, keywords):
    """None when a call with ``n_positional`` positional arguments and these keyword names fits the parameters; else the reason."""
    positional = list(args.posonlyargs) + list(args.args)
    names = [a.arg for a in positional]
    posonly = {a.arg for a in args.posonlyargs}
    kwonly = [a.arg for a in args.kwonlyargs]
    n_defaults = len(args.defaults)
    required = names[: len(names) - n_defaults] if n_defaults else names
    if n_positional > len(names) and args.vararg is None:
        return f"takes {len(names)} positional argument(s), {n_positional} given"
    bound = set(names[:n_positional])
    for keyword in keywords:
        if keyword in posonly:
            if args.kwarg is None:
                return f"positional-only parameter {keyword} given by keyword"
        elif keyword in names:
            if keyword in bound:
                return f"multiple values for {keyword}"
            bound.add(keyword)
        elif keyword in kwonly:
            bound.add(keyword)
        elif args.kwarg is None:
            return f"unexpected keyword {keyword}"
    missing = [name for name in required if name not in bound]
    if missing:
        return "missing " + ", ".join(missing)
    missing_kw = [a.arg for a, default in zip(args.kwonlyargs, args.kw_defaults) if default is None and a.arg not in bound]
    if missing_kw:
        return "missing keyword-only " + ", ".join(missing_kw)
    return None


def _all_args(args):
    """Every parameter node of an ``arguments``: positional-only, positional, ``*args``, keyword-only and ``**kwargs``."""
    out = list(args.posonlyargs) + list(args.args)
    if args.vararg is not None:
        out.append(args.vararg)
    out += list(args.kwonlyargs)
    if args.kwarg is not None:
        out.append(args.kwarg)
    return out


def _target_names(node):
    return [sub.id for sub in ast.walk(node) if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store)]


class ModuleNames:
    """A file's top-level names: its definitions, the names it binds otherwise, its imports, the names bound inside its branches, and
    whether it has a star import."""

    def __init__(self, tree):
        self.defs = {}  # name -> the last top-level def or class (the one a call after the module loads sees)
        self.other = set()
        self.imported = set()
        self.in_branch = set()
        self.star = False
        for stmt in tree.body:
            if isinstance(stmt, FUNCTION_NODES + (ast.ClassDef,)):
                self.defs[stmt.name] = stmt
            elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
                for alias in stmt.names:
                    if alias.name == "*":
                        self.star = True
                    else:
                        self.imported.add(alias.asname or alias.name.split(".")[0])
            elif isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                for target in targets:
                    self.other.update(_target_names(target))
            elif isinstance(stmt, BRANCH_NODES):
                for sub in ast.walk(stmt):
                    if isinstance(sub, FUNCTION_NODES + (ast.ClassDef,)):
                        self.in_branch.add(sub.name)
                    elif isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                        self.in_branch.add(sub.id)


def _own_bindings(node):
    """The names a function or lambda binds in its own scope: its parameters, its stores and its nested definitions (their bodies are
    other scopes). Imports are left out: an import of the same module inside a function binds the same module, and a conflicting one is
    caught as an ambiguous alias."""
    args = node.args
    names = {arg.arg for arg in _all_args(args)}
    stack = list(node.body) if isinstance(node.body, list) else [node.body]
    while stack:
        sub = stack.pop()
        if isinstance(sub, FUNCTION_NODES + (ast.ClassDef,)):
            names.add(sub.name)
            continue
        if isinstance(sub, ast.Lambda):
            continue
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
            names.add(sub.id)
        stack.extend(ast.iter_child_nodes(sub))
    return names


def _module_aliases(tree):
    """``(modules, members, reasons)``: ``modules`` maps an alias to the module it imports (``import X as A``), ``members`` maps a name to
    ``(module, function)`` (``from X import f as g``), and ``reasons`` gives why a name is not bound (an ambiguous alias, a dotted import,
    a relative import)."""
    modules, members, reasons, dotted = {}, {}, {}, set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname is None and "." in alias.name:
                    dotted.add(alias.name.split(".")[0])  # `import a.b` binds the package `a`: its calls are on an expression
                    continue
                name = alias.asname or alias.name
                if modules.get(name, alias.name) != alias.name:
                    reasons[name] = REASON_AMBIGUOUS
                modules[name] = alias.name
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                bound = alias.asname or alias.name
                if node.level or node.module is None:
                    reasons[bound] = REASON_RELATIVE
                    continue
                members[bound] = (node.module, alias.name)
    for name in dotted:
        if name not in modules and name not in members:
            reasons.setdefault(name, REASON_DOTTED)
    return modules, members, reasons


class _Checker:
    """Binds the calls of one file against the repo modules next to it."""

    def __init__(self, source, repo_dir):
        self.tree = ast.parse(source)
        self.repo_dir = Path(repo_dir)
        self.own = ModuleNames(self.tree)
        self.modules, self.members, self.reasons = _module_aliases(self.tree)
        self.loaded = {}
        self.rebound = frozenset()  # the names bound by the functions around the call being bound (set by check)

    def _module(self, name):
        """A repo module's names, or None when the module is not a file in the repo directory."""
        if name not in self.loaded:
            path = self.repo_dir / f"{name}.py"
            self.loaded[name] = ModuleNames(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))) if path.is_file() else None
        return self.loaded[name]

    @staticmethod
    def _lookup(names, attr):
        """``("def" | "class", node)`` for a definition the call binds; ``("skip", reason)``; or ``("missing", None)``."""
        if attr in names.in_branch:
            return "skip", REASON_BRANCH
        if attr in names.defs:
            node = names.defs[attr]
            if isinstance(node, ast.ClassDef):
                return "class", node
            if node.decorator_list:
                return "skip", REASON_DECORATED
            return "def", node
        if attr in names.other:
            return "skip", REASON_ASSIGNED
        if attr in names.imported:
            return "skip", REASON_REEXPORT
        if names.star:
            return "skip", REASON_STAR_MODULE
        return "missing", None

    def _from_module(self, module_name, attr, text):
        """The target of ``attr`` in repo module ``module_name``: ``(kind, value, text)`` as :meth:`_target_of` gives it."""
        names = self._module(module_name)
        if names is None:
            return "skip", REASON_EXTERNAL, text
        kind, value = self._lookup(names, attr)
        if kind == "missing":
            return "problem", f"module {module_name} has no attribute {attr}", text
        return kind, value, text

    def _target_of(self, call):
        """``(kind, value, text)``: ``kind`` is "def" or "class" with its node, "skip" with the reason, or "problem" with the message."""
        func = call.func
        if isinstance(func, ast.Attribute):
            root = func.value
            while isinstance(root, ast.Attribute):
                root = root.value
            if isinstance(func.value, ast.Attribute):  # a chain such as og.sim.step(): the root decides
                if not isinstance(root, ast.Name):
                    return "skip", REASON_EXPR, None
                if root.id in self.reasons:
                    return "skip", self.reasons[root.id], None
                if root.id in self.modules and root.id not in self.rebound:
                    loaded = self._module(self.modules[root.id]) is not None
                    return "skip", (REASON_CHAIN if loaded else REASON_EXTERNAL), None
                return "skip", REASON_METHOD, None
            if not isinstance(func.value, ast.Name):
                return "skip", REASON_EXPR, None
            alias = func.value.id
            text = f"{alias}.{func.attr}"
            if alias in self.reasons:
                return "skip", self.reasons[alias], text
            if alias not in self.modules:  # a variable such as knife.set_pose(): an object's method, whatever else binds it
                return "skip", REASON_METHOD, text
            if alias in self.rebound:
                return "skip", REASON_ALIAS_REBOUND, text
            return self._from_module(self.modules[alias], func.attr, text)
        if isinstance(func, ast.Name):
            name = func.id
            if name in self.reasons:
                return "skip", self.reasons[name], name
            if name in self.members:
                if name in self.rebound:
                    return "skip", REASON_REBOUND, name
                module_name, member = self.members[name]
                return self._from_module(module_name, member, name)
            if name in self.rebound:
                return "skip", REASON_REBOUND, name
            if name in self.own.in_branch:
                return "skip", REASON_BRANCH, name
            if name in self.own.defs and name not in self.own.other:
                node = self.own.defs[name]
                if isinstance(node, ast.ClassDef):
                    return "class", node, name
                if node.decorator_list:
                    return "skip", REASON_DECORATED, name
                return "def", node, name
            if name in self.own.other:
                return "skip", REASON_ASSIGNED, name
            return "skip", REASON_BUILTIN, name
        return "skip", REASON_EXPR, None

    @staticmethod
    def _init_of(cls):
        """The class's own ``__init__``, or the reason it is not bound."""
        if cls.decorator_list:
            return None, REASON_CLASS_DECORATED
        for stmt in cls.body:
            if isinstance(stmt, FUNCTION_NODES) and stmt.name == "__init__":
                if stmt.decorator_list:
                    return None, REASON_DECORATED
                return stmt, None
        return None, REASON_NO_INIT

    def _calls(self, node, rebound):
        """Every call under ``node`` with the names its enclosing functions bind, as ``(call, rebound)`` pairs. A function's decorators,
        defaults and annotations run in the enclosing scope; only its body is in its own."""
        if isinstance(node, ast.Call):
            yield node, rebound
        if isinstance(node, FUNCTION_NODES + (ast.Lambda,)):
            outer = list(node.decorator_list) if isinstance(node, FUNCTION_NODES) else []
            outer += list(node.args.defaults) + [d for d in node.args.kw_defaults if d is not None]
            if isinstance(node, FUNCTION_NODES):
                outer += [a.annotation for a in _all_args(node.args) if a.annotation is not None]
                outer += [node.returns] if node.returns is not None else []
            for part in outer:
                yield from self._calls(part, rebound)
            inner = rebound | _own_bindings(node)
            for stmt in (node.body if isinstance(node.body, list) else [node.body]):
                yield from self._calls(stmt, inner)
            return
        for child in ast.iter_child_nodes(node):
            yield from self._calls(child, rebound)

    def check(self):
        result = Result()
        for node, self.rebound in self._calls(self.tree, frozenset()):
            result.total_calls += 1
            kind, value, text = self._target_of(node)
            text = text or ast.unparse(node.func)
            if kind == "problem":
                result.problems.append(Problem(node.lineno, text, "no_such_attribute", value))
                continue
            if kind == "skip":
                result.skipped[value].append(node.lineno)
                continue
            if any(isinstance(arg, ast.Starred) for arg in node.args) or any(k.arg is None for k in node.keywords):
                result.skipped[REASON_STAR_ARGS].append(node.lineno)
                continue
            n_positional = len(node.args)
            keywords = [k.arg for k in node.keywords]
            if kind == "class":
                init, reason = self._init_of(value)
                if init is None:
                    result.skipped[reason].append(node.lineno)
                    continue
                error = bind_error(init.args, n_positional + 1, keywords)  # the first parameter is the instance
            else:
                error = bind_error(value.args, n_positional, keywords)
            if error is None:
                result.bound += 1
            else:
                result.problems.append(Problem(node.lineno, text, "bind", error))
        result.problems.sort(key=lambda p: (p.line, p.call))
        return result


def check_source(source, repo_dir=HERE):
    """The check of a source text against the repo modules in ``repo_dir``."""
    return _Checker(source, repo_dir).check()


def check_file(path, repo_dir=HERE):
    """The check of a file against the repo modules in ``repo_dir``."""
    return check_source(Path(path).read_text(encoding="utf-8"), repo_dir)


def main(argv=None):
    """Prints the problems and the table of skipped calls by reason; the exit status is 1 when there is a problem."""
    argv = list(sys.argv[1:] if argv is None else argv)
    repo_dir = HERE
    if "--repo" in argv:
        at = argv.index("--repo")
        repo_dir = Path(argv[at + 1])
        del argv[at:at + 2]
    result = check_file(argv[0], repo_dir)
    for p in result.problems:
        print(f"line {p.line}: {p.call}: {p.kind}: {p.detail}")
    print("[건너뛴 호출 · 이유별]")
    for reason, lines in sorted(result.skipped.items(), key=lambda kv: -len(kv[1])):
        print(f"  {len(lines):4d}  {reason}  (lines {sorted(lines)[:12]}{' …' if len(lines) > 12 else ''})")
    skipped = sum(len(v) for v in result.skipped.values())
    print(f"checked (bound) {result.bound}, skipped {skipped}, problems {len(result.problems)}, calls {result.total_calls}")
    return 1 if result.problems else 0


if __name__ == "__main__":
    sys.exit(main())
