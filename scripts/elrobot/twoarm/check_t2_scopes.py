# SPDX-License-Identifier: Apache-2.0
"""Scope check of a T2 episode copy (episode_t2.py): a name read before it is bound, and a name bound nowhere. Pure AST, no imports.

pyflakes (F821) misses two of the crashes the GPU draft had. A name that is bound later in the same function is not "undefined" to F821, so
an earlier read of it passes; and a function-level ``import`` makes its name local to the whole function, so an earlier read of that name
raises UnboundLocalError even though the module imports it at the top.

The rules (decided here; the reasons are in the code):

* Scopes are the module, each function and lambda, and each class body. A class body is not visible to the functions nested in it.
* A binding takes effect where its statement ends: an assignment, an augmented assignment, an annotated assignment with a value, an
  import, and a ``:=``. A ``for`` target takes effect after its iterable; a ``def`` or ``class`` name and an ``except ... as`` name at the
  start of the body; a ``with`` target after its context expression; a parameter before the body.
* A read of a name that is local to its scope (bound anywhere in that scope) is a problem when it comes before the first binding in source
  order. ``a = a + 1`` on an unbound ``a`` is a problem, because the right side is read first. A read inside a loop is judged the same way:
  on the first pass it has no binding yet. A guard that would keep that pass from reaching the read is not analysed, so such a read can be
  a false problem.
* A read of a name that is not local is resolved as Python resolves it: the enclosing function scopes (class bodies skipped), the module,
  then the builtins and the module globals. Nothing found is a problem ("defined nowhere"). A nested function or lambda is checked this way
  only: its body runs later, so a binding after its definition is fine.
* Module globals are defined in every module: ``__file__``, ``__name__``, ``__doc__``, ``__package__``, ``__spec__``, ``__loader__``,
  ``__builtins__``, ``__cached__``.
* The list "bound only in a branch" is for a reviewer, not a verdict. It holds a name whose every binding in its scope sits inside an ``if``,
  ``try``, ``for``, ``while`` or ``match`` body (a ``with`` body alone does not count; a loop body may run zero times, a case may not be
  taken), and that is read where no binding in the same statement list comes before the read. Excluded from the list: a name bound on both
  branches of one ``if`` or ``try`` (its body and its ``else``, or its body and an ``except``); a name bound by ``except ... as`` (the
  handler binds it before its body runs); a binding in the body or ``else`` of a ``try`` whose handlers all leave the block (``raise``,
  ``return``, ``continue`` or ``break``), since the code after such a ``try`` runs only when its body completed; and a read covered by a
  binding in its own statement list, earlier in the list (a read in a nested block counts).
* A ``from x import *`` in a scope makes its unknown names unknown: the defined-nowhere check is skipped for that module, and the
  result says so.
* Not checked: a read after ``del`` (the name is gone then); an ``except ... as`` name read after its handler (Python deletes it there);
  and a binding made through ``global`` in a function, which counts as bound for every read of that name anywhere in the module but is not
  ordered against module-level code.

Usage:
    python check_t2_scopes.py <episode_t2.py>
Exit status 0 when there is no problem; 1 otherwise. The branch-only list is printed in both cases.
"""

import ast
import builtins
import sys
from collections import namedtuple
from dataclasses import dataclass, field
from pathlib import Path

MODULE_GLOBALS = frozenset({"__file__", "__name__", "__doc__", "__package__", "__spec__", "__loader__", "__builtins__", "__cached__"})
BUILTIN_NAMES = frozenset(dir(builtins))
INF_POS = (float("inf"), 0)  # a binding by a function's ``global`` statement: ordered after everything at module level

# pos: where the binding takes effect; branch: the (kind, statement id, branch index) of each conditional container around it (empty when
# it always runs: the branch-only list); blocks: the ids of the statement lists in which a read is covered by it, once a read in such a list
# comes after the statement that holds it
Binding = namedtuple("Binding", "pos line kind branch blocks")
# the containers whose bodies may not run (a loop body may run zero times, a match case may not be taken); the guarded try is not one: see
# visit_Try
BRANCH_KINDS = frozenset({"if", "try", "loop", "match"})


@dataclass(frozen=True)
class Problem:
    """A read that crashes: its line, the scope it is in, the name, the kind, and the detail."""

    line: int
    scope: str
    name: str
    kind: str  # "used_before_binding", "used_before_import", "import_shadows_module_name" or "defined_nowhere"
    detail: str


@dataclass(frozen=True)
class BranchOnly:
    """A name whose every binding in its scope sits in a branch, and which is read: a list for a reviewer, not a verdict."""

    scope: str
    name: str
    bound_lines: tuple
    used_lines: tuple


@dataclass
class Result:
    """The check's output for one file."""

    problems: list = field(default_factory=list)
    branch_only: list = field(default_factory=list)
    scopes: int = 0
    reads: int = 0
    star_import_scopes: list = field(default_factory=list)  # scopes with ``from x import *``: their unknown names are not checked
    skipped_star_reads: int = 0  # reads that resolve nowhere but are in a scope with a star import (not counted as problems)


class Scope:
    """One scope: its bindings by name, its reads in source order, and what it declares global or nonlocal."""

    def __init__(self, kind, name, parent):
        self.kind = kind  # "module", "function" or "class"
        self.name = name
        self.parent = parent
        self.bindings = {}  # name -> [Binding]
        self.reads = []  # (name, pos, line, block)
        self.globals = set()
        self.nonlocals = set()
        self.star_import = False
        self.uses = {}  # name -> [(line, covered)] of reads that resolve to a binding in this scope (for the branch-only list)


def _pos(node):
    return (node.lineno, node.col_offset)


def _end(node):
    return (node.end_lineno, node.end_col_offset)


def _leaves(stmts):
    """True when a statement list ends by leaving its block: a raise, return, continue or break."""
    return bool(stmts) and isinstance(stmts[-1], (ast.Raise, ast.Return, ast.Continue, ast.Break))


def _always_true(test):
    """True for a test that is a constant with a true value (``while True``, ``while 1``)."""
    return isinstance(test, ast.Constant) and bool(test.value)


def _first_break(stmts):
    """The position of the first break that leaves the loop whose body is ``stmts`` (a break in a nested loop leaves that loop; its ``else``
    belongs to this one); None when the loop has no break."""
    found = []
    stack = list(stmts)
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Break):
            found.append(_pos(node))
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            stack.extend(node.orelse)
        elif not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            stack.extend(ast.iter_child_nodes(node))
    return min(found) if found else None


def _all_args(args):
    """Every parameter node of an ``arguments`` (positional-only, positional, *args, keyword-only, **kwargs)."""
    out = list(args.posonlyargs) + list(args.args)
    if args.vararg is not None:
        out.append(args.vararg)
    out += list(args.kwonlyargs)
    if args.kwarg is not None:
        out.append(args.kwarg)
    return out


class _Walker(ast.NodeVisitor):
    """Walks one scope's statements in source order and records its bindings and reads. Nested function and class bodies are new scopes
    (walked by their own walker, appended to ``scopes``)."""

    def __init__(self, scope, scopes):
        self.scope = scope
        self.scopes = scopes
        # the conditional containers around the node being walked, as (kind, statement id, branch index): "if", "try", "loop" or "match"
        self.kinds = []
        self.hidden = []  # a stack of sets: the targets of the comprehension being walked, whose reads are its own
        # the statement lists around the node being walked, outermost first: [list id, start of the statement being walked in it]
        self.chain = []
        # inside the body of a constant true while: (the body's list id, the list the while is in, the position of the loop's first break)
        self.while_true = None

    # -- bindings and reads --------------------------------------------------------------------------------

    def bind(self, name, pos, line, kind, body=None):
        """Binds ``name`` at ``pos``. ``body`` is the statement list a for or with target is bound for: the target is bound before the
        statements of that list run, so a read in them is covered by it (the list is its block), not by the list the statement is in."""
        if name in self.scope.nonlocals:
            return  # the name is the enclosing function's: binding it here does not make it local
        if name in self.scope.globals:
            self.scopes[0].bindings.setdefault(name, []).append(Binding(INF_POS, line, "global store", (), ()))
            return
        # every conditional container around the binding, as (kind, statement id, branch index); empty when the binding always runs
        branch = tuple((ckind, sid, idx) for ckind, sid, idx in self.kinds if ckind in BRANCH_KINDS)
        if body is not None:
            blocks = (id(body),)
        else:
            blocks = (self.chain[-1][0],) if self.chain else ()
        # a plain binding in the body of a constant true while, before the loop's first break, holds after the loop as well: the body runs at
        # least once, and the loop is left only by a break (see visit_While)
        if (body is None and self.while_true is not None and self.chain and self.chain[-1][0] == self.while_true[0]
                and pos < self.while_true[2]):
            blocks += (self.while_true[1],)
        self.scope.bindings.setdefault(name, []).append(Binding(pos, line, kind, branch, blocks))

    def _branches(self, kind, sid, groups):
        """Walks each (branch index, statements) of one conditional statement ``sid`` (an if, a try or a loop)."""
        for idx, stmts in groups:
            self.kinds.append((kind, sid, idx))
            self._body(stmts)
            self.kinds.pop()

    def read(self, name, pos, line):
        if any(name in h for h in self.hidden):
            return
        self.scope.reads.append((name, pos, line, tuple((block, start) for block, start in self.chain)))

    def _target(self, node, pos, kind, body=None):
        """Binds the names of an assignment target at ``pos``; the reads inside attribute and subscript targets are reads."""
        if isinstance(node, ast.Name):
            self.bind(node.id, pos, node.lineno, kind, body)
        elif isinstance(node, (ast.Tuple, ast.List)):
            for elt in node.elts:
                self._target(elt, pos, kind, body)
        elif isinstance(node, ast.Starred):
            self._target(node.value, pos, kind, body)
        else:
            self.visit(node)

    def _body(self, stmts):
        """Walks one statement list. Its statements share a block id; a read records the start of the statement it is in, in each list
        around it, so a read in a nested block counts as after an earlier binding of the same list when that binding precedes the statement
        that holds the read."""
        entry = [id(stmts), None]
        self.chain.append(entry)
        for stmt in stmts:
            entry[1] = _pos(stmt)
            self.visit(stmt)
        self.chain.pop()

    def _qual(self, name):
        return name if self.scope.kind == "module" else f"{self.scope.name}.{name}"

    def _child(self, kind, name):
        child = Scope(kind, self._qual(name), self.scope)
        self.scopes.append(child)
        return child

    # -- names ----------------------------------------------------------------------------------------------

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Store):
            self.bind(node.id, _pos(node), node.lineno, "assignment")  # the fallback for a store no statement method handles
        else:  # a load, or a del (reading the name, which must be bound)
            self.read(node.id, _pos(node), node.lineno)

    # -- statements -----------------------------------------------------------------------------------------

    def visit_Assign(self, node):
        self.visit(node.value)
        for target in node.targets:
            self._target(target, _end(node), "assignment")

    def visit_AugAssign(self, node):
        target = node.target
        if isinstance(target, ast.Name):
            self.read(target.id, _pos(target), target.lineno)  # the old value is read first
            self.visit(node.value)
            self.bind(target.id, _end(node), target.lineno, "augmented assignment")
        else:
            self.visit(target)
            self.visit(node.value)

    def visit_AnnAssign(self, node):
        if self.scope.kind != "function":
            self.visit(node.annotation)  # a function's local annotations are never evaluated
        if node.value is not None:
            self.visit(node.value)
            self._target(node.target, _end(node), "annotated assignment")
        elif not isinstance(node.target, ast.Name):
            self.visit(node.target)

    def visit_For(self, node):
        self.visit(node.iter)  # the iterable is evaluated before the target is bound
        self.kinds.append(("loop", id(node), 0))
        self._target(node.target, _end(node.iter), "for target", body=node.body)
        self._body(node.body)
        self._body(node.orelse)
        self.kinds.pop()

    visit_AsyncFor = visit_For

    def visit_While(self, node):
        self.visit(node.test)
        first_break = _first_break(node.body) if _always_true(node.test) else None
        if first_break is None:
            self._branches("loop", id(node), [(0, node.body), (0, node.orelse)])
            return
        # a constant true test runs the body at least once, and the loop is left by a break only (or a return or raise, which leave the
        # code after it unreached): the statements before the first break run on every path to the break, so their bindings hold after
        # the loop; a statement at or after that break runs only if no break came first, so it is a loop branch
        enclosing = self.chain[-1][0] if self.chain else None
        saved, self.while_true = self.while_true, (id(node.body), enclosing, first_break)
        self._while_true_body(node.body, id(node), first_break)
        self.while_true = saved
        self._branches("loop", id(node), [(0, node.orelse)])

    def _while_true_body(self, stmts, loop_id, first_break):
        entry = [id(stmts), None]
        self.chain.append(entry)
        for stmt in stmts:
            entry[1] = _pos(stmt)
            after_break = _pos(stmt) >= first_break
            if after_break:
                self.kinds.append(("loop", loop_id, 0))
            self.visit(stmt)
            if after_break:
                self.kinds.pop()
        self.chain.pop()

    def visit_If(self, node):
        self.visit(node.test)
        self._branches("if", id(node), [(0, node.body), (1, node.orelse)])

    def visit_Try(self, node):
        # When every handler leaves the block, the code after the try runs only if the body (and else) completed: their bindings hold
        # there, so the try is not a branch for them (the kind is not in BRANCH_KINDS)
        leaves = bool(node.handlers) and all(_leaves(handler.body) for handler in node.handlers)
        kind = "guarded" if leaves else "try"
        self._branches(kind, id(node), [(0, node.body)])
        for index, handler in enumerate(node.handlers):
            self.kinds.append(("try", id(node), 1 + index))
            if handler.type is not None:
                self.visit(handler.type)
            if handler.name:
                self.bind(handler.name, _pos(handler.body[0]), handler.lineno, "except name")
            self._body(handler.body)
            self.kinds.pop()
        self._branches(kind, id(node), [(0, node.orelse)])
        self._body(node.finalbody)  # the final block runs on every path

    visit_TryStar = visit_Try

    def visit_With(self, node):
        for item in node.items:
            self.visit(item.context_expr)
            if item.optional_vars is not None:
                self._target(item.optional_vars, _end(item.context_expr), "with target", body=node.body)
        self._body(node.body)

    visit_AsyncWith = visit_With

    def visit_Match(self, node):
        self.visit(node.subject)
        for index, case in enumerate(node.cases):
            self.kinds.append(("match", id(node), index))
            for sub in ast.walk(case.pattern):
                for attr in ("name", "rest"):  # MatchAs.name, MatchStar.name, MatchMapping.rest
                    captured = getattr(sub, attr, None)
                    if isinstance(captured, str):  # captured before the case body runs: the body is the block it covers
                        self.bind(captured, _end(case.pattern), sub.lineno, "match capture", body=case.body)
            if case.guard is not None:
                self.visit(case.guard)
            self._body(case.body)
            self.kinds.pop()

    def visit_Import(self, node):
        for alias in node.names:
            self.bind(alias.asname or alias.name.split(".")[0], _end(node), node.lineno, "import")

    def visit_ImportFrom(self, node):
        for alias in node.names:
            if alias.name == "*":
                self.scope.star_import = True
            else:
                self.bind(alias.asname or alias.name, _end(node), node.lineno, "import")

    def visit_Global(self, node):
        self.scope.globals.update(node.names)

    def visit_Nonlocal(self, node):
        self.scope.nonlocals.update(node.names)

    # -- definitions ----------------------------------------------------------------------------------------

    def _signature(self, args, annotations):
        """The reads a definition makes at the definition itself: the defaults, and the annotations when they are evaluated."""
        for default in args.defaults:
            self.visit(default)
        for default in args.kw_defaults:
            if default is not None:
                self.visit(default)
        if annotations:
            for arg in _all_args(args):
                if arg.annotation is not None:
                    self.visit(arg.annotation)

    def _function(self, node, name, body):
        child = self._child("function", name)
        for arg in _all_args(node.args):
            child.bindings[arg.arg] = [Binding((0, 0), arg.lineno, "argument", (), ())]
        _Walker(child, self.scopes)._body(body)

    def visit_FunctionDef(self, node):
        for decorator in node.decorator_list:
            self.visit(decorator)
        self._signature(node.args, annotations=True)
        if node.returns is not None:
            self.visit(node.returns)
        self.bind(node.name, _pos(node.body[0]), node.lineno, "def")  # the name is bound once the body exists
        self._function(node, node.name, node.body)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Lambda(self, node):
        self._signature(node.args, annotations=False)
        child = self._child("function", "<lambda>")
        for arg in _all_args(node.args):
            child.bindings[arg.arg] = [Binding((0, 0), arg.lineno, "argument", (), ())]
        _Walker(child, self.scopes).visit(node.body)

    def visit_ClassDef(self, node):
        for decorator in node.decorator_list:
            self.visit(decorator)
        for base in node.bases:
            self.visit(base)
        for keyword in node.keywords:
            self.visit(keyword.value)
        self.bind(node.name, _pos(node.body[0]), node.lineno, "class")
        child = self._child("class", node.name)
        _Walker(child, self.scopes)._body(node.body)

    # -- expressions with their own names -------------------------------------------------------------------

    def visit_NamedExpr(self, node):
        self.visit(node.value)
        self.bind(node.target.id, _end(node), node.target.lineno, "assignment expression")

    def _comprehension(self, node, parts):
        generators = node.generators
        self.visit(generators[0].iter)  # the first iterable is read in the enclosing scope
        targets = set()
        for gen in generators:
            targets |= {n.id for n in ast.walk(gen.target) if isinstance(n, ast.Name)}
        self.hidden.append(targets)
        for i, gen in enumerate(generators):
            if i > 0:
                self.visit(gen.iter)
            for cond in gen.ifs:
                self.visit(cond)
        for part in parts:
            self.visit(part)
        self.hidden.pop()

    def visit_ListComp(self, node):
        self._comprehension(node, [node.elt])

    visit_SetComp = visit_ListComp
    visit_GeneratorExp = visit_ListComp

    def visit_DictComp(self, node):
        self._comprehension(node, [node.key, node.value])


def _resolve(scope, name):
    """The scope that binds ``name`` for a read in ``scope`` that is not local to it: the enclosing function scopes (class bodies are
    skipped), then the module; ``None`` when nothing binds it, ``"builtin"`` for a builtin or a module global."""
    if scope.kind == "module" and name in scope.bindings:  # a module-level ``global`` statement makes the module's own name free here
        return scope
    parent = scope.parent
    while parent is not None:
        if parent.kind != "class" and name in parent.bindings:
            return parent
        parent = parent.parent
    if name in MODULE_GLOBALS or name in BUILTIN_NAMES:
        return "builtin"
    return None


def _enclosing_chain(scope):
    parent = scope.parent
    while parent is not None:
        yield parent
        parent = parent.parent


def _only_in_branches(bindings):
    """True when every binding of a name is inside an if, try, for, while or match body, and no if or try binds it on two of its branches.

    An ``if`` whose body and ``else`` both bind the name, or a ``try`` whose body and an ``except`` both bind it, defines the name on every
    path through that statement; such a name is not listed. An ``except ... as`` name is not listed either: its handler binds it before the
    handler's body runs. Anything else bound only in branches is listed for a reviewer.
    """
    if any(b.kind in ("global store", "except name") or not b.branch for b in bindings):
        return False
    branches = {}
    for b in bindings:
        for ckind, statement, index in b.branch:
            branches.setdefault((ckind, statement), set()).add(index)
    # an if or a try with two of its branches binding the name defines it on every path through that statement; a loop does not (its
    # body may run zero times, and its else is not a second branch that always runs instead)
    return not any(len(indexes) > 1 for (ckind, _statement), indexes in branches.items() if ckind in ("if", "try"))


def analyse(tree):
    """The check of a parsed module: a :class:`Result`."""
    module = Scope("module", "<module>", None)
    scopes = [module]
    walker = _Walker(module, scopes)
    walker._body(tree.body)
    result = Result(scopes=len(scopes))
    for scope in scopes:
        result.reads += len(scope.reads)
        if scope.star_import:
            result.star_import_scopes.append(scope.name)
        for name, pos, line, chain in scope.reads:
            if name in scope.bindings and name not in scope.globals and name not in scope.nonlocals:
                bindings = scope.bindings[name]
                first = min(bindings, key=lambda b: b.pos)
                if pos < first.pos:
                    if first.kind == "import" and scope.kind == "function" and name in module.bindings:
                        kind = "import_shadows_module_name"  # a function-level import makes the module's name local to the function
                    elif first.kind == "import":
                        kind = "used_before_import"
                    else:
                        kind = "used_before_binding"
                    result.problems.append(Problem(line, scope.name, name, kind, f"first bound at line {first.line} ({first.kind})"))
                # covered: a binding in a statement list around the read, which comes before the statement of that list that holds the read
                covered = any(any(block in b.blocks and b.pos < start for block, start in chain) for b in bindings)
                scope.uses.setdefault(name, []).append((line, covered))
                continue
            defining = _resolve(scope, name)
            if defining is None:
                star = [s for s in (scope, *_enclosing_chain(scope)) if s.star_import]
                if star or scopes[0].star_import:
                    result.skipped_star_reads += 1
                else:
                    result.problems.append(Problem(line, scope.name, name, "defined_nowhere", "bound in no enclosing scope, the module or builtins"))
            elif defining != "builtin":
                defining.uses.setdefault(name, []).append((line, False))  # a read from another scope is not on this list's path
    for scope in scopes:
        for name, bindings in scope.bindings.items():
            if name in scope.globals:
                continue
            if not _only_in_branches(bindings):
                continue
            uncovered = sorted({line for line, covered in scope.uses.get(name, []) if not covered})
            if uncovered:
                result.branch_only.append(BranchOnly(scope.name, name, tuple(sorted({b.line for b in bindings})), tuple(uncovered)))
    result.problems.sort(key=lambda p: (p.line, p.name))
    result.branch_only.sort(key=lambda b: (b.scope, b.name))
    return result


def check_source(source, filename="<source>"):
    """The check of a source text."""
    return analyse(ast.parse(source, filename=filename))


def check_file(path):
    """The check of a file."""
    return check_source(Path(path).read_text(encoding="utf-8"), filename=str(path))


def main(argv=None):
    """Prints the problems and the branch-only list of the file named in argv; the exit status is 1 when there is a problem."""
    argv = sys.argv[1:] if argv is None else argv
    result = check_file(argv[0])
    for p in result.problems:
        print(f"line {p.line} {p.scope}: {p.name}: {p.kind} ({p.detail})")
    print("[분기 안에서만 정의 · 판정 아님]")
    for b in result.branch_only:
        print(f"  {b.scope}: {b.name} — bound at lines {list(b.bound_lines)}, read at lines {list(b.used_lines)}")
    if result.star_import_scopes:
        print(f"[별표 가져오기 있는 범위, 정의 없는 이름은 검사하지 않음] {result.star_import_scopes}")
    print(f"{len(result.problems)} problems, {len(result.branch_only)} branch-only names, {result.scopes} scopes, {result.reads} reads")
    return 1 if result.problems else 0


if __name__ == "__main__":
    sys.exit(main())
