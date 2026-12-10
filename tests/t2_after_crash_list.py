# SPDX-License-Identifier: Apache-2.0
"""The callables the T2 draft reaches after its crash point, and whether the slot 2 #1 run executed them (AST; no simulator).

Two drafts are read. The slot-2 draft is the one the run executed (commit 5f03c6d; the log's traceback is its line 1521). The draft under
test is the working tree: its crash statement is the same statement, at the lines the later commits give it.

- Proof (RUN): a call in the slot-2 draft's straight-line code before its failing call, and the callable the call names. A call is straight
  when it runs each time its statement runs: not under an if (unless the test is a decided constant), a try, a while (unless it is
  ``while True``), a conditional expression, a comprehension (only its first iterable), a boolean operator or a lambda; a for over a literal
  or over range of a positive count is straight. The failing call itself is RUN: it was entered and raised on its first line.
  Everything else is NOT_RUN: without a proof, it is not run.
- Reach: every call and every name read, lambdas and comprehensions included. A nested definition's body is read where it is called or
  referenced; the closures a function returns are read too.
- Section A: callables the draft under test first reaches from its crash statement on, and no code before that statement reaches.
- Section B: callables first reached only by code the draft under test added before its crash statement. The slot 2 run never executed
  that code, so these are NOT_RUN unless the slot-2 code reached them too.
"""

import ast, os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TW = REPO / "scripts" / "elrobot" / "twoarm"
DRAFT = "episode_t2"
DRAFT_PATH = TW / f"{DRAFT}.py"
SLOT2_REF = "5f03c6d"  # the draft the slot 2 #1 run executed (its episode_t2.py is 0c12177's)
LOG_PATH = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/logs/T2-V1-v030_5f03c6d.log'))
TABLE = TW / "T2_AFTER_1521.md"
OLD_CRASH = 1521  # the slot-2 draft's failing line: the traceback names it
OLD_CRASH_TEXT = f'episode_t2.py", line {OLD_CRASH}, in main'
FF_ROUTE = "effort"  # effort_model.resolve_ff_route(None): the slot 2 run's FF_ROUTE was unset
PORT_CALLS = {"make_ports", "run_episode_loop", "make_step_readings", "apply_then_model"}

FUNCS = (ast.FunctionDef, ast.AsyncFunctionDef)
DEFS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
def _index(tree):
    """qualname -> definition, for every function (nested ones as Outer.inner) and every class's methods."""
    out = {}

    def walk(node, prefix):
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, FUNCS):
                out[prefix + ch.name] = ch
                walk(ch, prefix + ch.name + ".")
            elif isinstance(ch, ast.ClassDef):
                walk(ch, prefix + ch.name + ".")
            else:
                walk(ch, prefix)

    walk(tree, "")
    return out


def _aliases(tree):
    out = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                out[a.asname or a.name.split(".")[0]] = ("mod", a.name)
        elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
            for a in n.names:
                out[a.asname or a.name] = ("member", n.module, a.name)
    return out


def _module_constants(tree):
    out = {}
    for n in tree.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1:
            t, v = n.targets[0], n.value
            if isinstance(t, ast.Name) and isinstance(v, ast.Constant):
                out[t.id] = v.value
            elif isinstance(t, ast.Tuple) and isinstance(v, ast.Tuple) and len(t.elts) == len(v.elts):
                for te, ve in zip(t.elts, v.elts):
                    if isinstance(te, ast.Name) and isinstance(ve, ast.Constant):
                        out[te.id] = ve.value
    return out


def _module_text(name, ref):
    """The text of a T2 module: from the working tree (ref None), or as the commit ref has it (None when the commit has no such file)."""
    if ref is None:
        path = TW / f"{name}.py"
        return path.read_text(encoding="utf-8") if path.is_file() else None
    done = subprocess.run(["git", "show", f"{ref}:{(TW / f'{name}.py').relative_to(REPO).as_posix()}"], cwd=REPO, capture_output=True)
    return done.stdout.decode("utf-8") if done.returncode == 0 else None


class Version:
    """One text of episode_t2.py with the T2 modules it reaches. The modules come from the working tree (ref None), or from a commit: the
    slot 2 run's proof reads the modules as that run had them (the T2 modules changed after it), and the reach reads the working tree."""

    def __init__(self, draft_text, ref=None):
        self.ref = ref
        self._trees = {DRAFT: ast.parse(draft_text, filename=DRAFT)}
        self._index, self._aliases, self._consts = {}, {}, {}

    def tree(self, name):
        if name not in self._trees:
            text = _module_text(name, self.ref)
            self._trees[name] = ast.parse(text, filename=f"{name}.py") if text is not None else None
        return self._trees[name]

    def index(self, name):
        if name not in self._index:
            tree = self.tree(name)
            self._index[name] = _index(tree) if tree is not None else {}
        return self._index[name]

    def aliases(self, name):
        if name not in self._aliases:
            tree = self.tree(name)
            self._aliases[name] = _aliases(tree) if tree is not None else {}
        return self._aliases[name]

    def consts(self, name):
        if name not in self._consts:
            tree = self.tree(name)
            out = _module_constants(tree) if tree is not None else {}
            if name == DRAFT:
                out["FF_ROUTE"] = FF_ROUTE
            self._consts[name] = out
        return self._consts[name]


def _fold(test, consts):
    """True or False when the test compares a module constant with a literal; None when it is not decided."""
    if isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.left, ast.Name) \
            and isinstance(test.comparators[0], ast.Constant) and test.left.id in consts:
        a, b = consts[test.left.id], test.comparators[0].value
        if isinstance(test.ops[0], ast.Eq):
            return a == b
        if isinstance(test.ops[0], ast.NotEq):
            return a != b
    return None


def _lower(v, mod, expr):
    """A lower bound of an integer expression the analysis can read, else None."""
    if isinstance(expr, ast.Constant) and isinstance(expr.value, int):
        return expr.value
    if isinstance(expr, ast.Name):
        c = v.consts(mod).get(expr.id)
        return c if isinstance(c, int) else None
    if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name):
        a = v.aliases(mod).get(expr.value.id)
        if a and a[0] == "mod" and v.tree(a[1]) is not None:
            val = v.consts(a[1]).get(expr.attr)  # read from the module's source: no import, so the same answer in any interpreter
            return val if isinstance(val, int) else None
        return None
    if isinstance(expr, ast.IfExp):
        d = _fold(expr.test, v.consts(mod))
        if d is True:
            return _lower(v, mod, expr.body)
        if d is False:
            return _lower(v, mod, expr.orelse)
        a, b = _lower(v, mod, expr.body), _lower(v, mod, expr.orelse)
        return min(a, b) if a is not None and b is not None else None
    return None


def straight_calls(v, mod, body):
    """(call, straight) for every call in a body; straight when the call runs each time the body runs (the module's rule)."""
    consts = v.consts(mod)
    out = []

    def walk(node, straight):
        if isinstance(node, ast.Call):
            out.append((node, straight))
        for field, value in ast.iter_fields(node):
            for ch in (value if isinstance(value, list) else [value]):
                if not isinstance(ch, ast.AST) or isinstance(ch, (*DEFS, ast.Lambda)):
                    continue
                s = straight
                if isinstance(node, ast.If) and field in ("body", "orelse"):
                    d = _fold(node.test, consts)
                    if d is None:
                        s = False
                    elif field == "body":
                        s = straight and d
                    else:
                        s = straight and not d
                if isinstance(node, ast.While):
                    s = straight and isinstance(node.test, ast.Constant) and node.test.value is True and field == "body"
                if isinstance(node, (ast.For, ast.AsyncFor)):
                    if field == "body":
                        it = node.iter
                        literal = isinstance(it, (ast.Tuple, ast.List))
                        counted = (isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range"
                                   and len(it.args) == 1 and (_lower(v, mod, it.args[0]) or 0) > 0)
                        s = straight and (literal or counted)
                    elif field == "orelse":
                        s = False
                if isinstance(node, ast.Try) and field in ("handlers", "orelse"):
                    s = False
                if isinstance(node, ast.ExceptHandler):
                    s = False
                if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                    s = straight if (field == "generators" and ch is value[0]) else False
                if isinstance(node, ast.comprehension):
                    s = s if field == "iter" else False
                if isinstance(node, (ast.IfExp, ast.BoolOp)):
                    s = False
                walk(ch, s)

    for st in body:
        if not isinstance(st, DEFS):
            walk(st, True)
    return out


def all_calls(nodes):
    """Every call in the nodes, lambdas and comprehensions included; a nested definition's body is not (its name is, where it is used)."""
    out, stack = [], list(nodes)
    while stack:
        n = stack.pop()
        if isinstance(n, DEFS):
            continue
        if isinstance(n, ast.Call):
            out.append(n)
        stack.extend(ast.iter_child_nodes(n))
    return out


def all_loads(nodes):
    out, stack = [], list(nodes)
    while stack:
        n = stack.pop()
        if isinstance(n, DEFS):
            continue
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
            out.append(n)
        stack.extend(ast.iter_child_nodes(n))
    return out


def _pos(n):
    return (n.lineno, n.col_offset)


def resolve_name(v, mod, name, scope_q):
    idx, al = v.index(mod), v.aliases(mod)
    parts = scope_q.split(".") if scope_q else []
    for k in range(len(parts), -1, -1):
        q = ".".join(parts[:k] + [name]) if k else name
        if q in idx:
            return (mod, q)
    a = al.get(name)
    if a and a[0] == "member" and v.tree(a[1].split(".")[-1]) is not None:
        return (a[1].split(".")[-1], a[2])
    return None


def resolve_call(v, mod, call, scope_q):
    f = call.func
    if isinstance(f, ast.Name):
        return resolve_name(v, mod, f.id, scope_q)
    if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
        a = v.aliases(mod).get(f.value.id)
        if a and a[0] == "mod" and v.tree(a[1]) is not None:
            return (a[1], f.attr)
    return None


def crash_of(main):
    """(index of the statement, the failing call): the one background_names_of call of the draft's main."""
    found = [(i, c) for i, st in enumerate(main.body) for c in ast.walk(st)
             if isinstance(c, ast.Call) and ast.unparse(c.func).endswith("background_names_of")]
    assert len(found) == 1, found
    return found[0]


def slot2_proof(v):
    """The callables the slot-2 run executed, each with its chain of call lines (slot-2 draft lines), and the marks it printed."""
    main = v.index(DRAFT)["main"]
    i, fail = crash_of(main)
    assert fail.lineno == OLD_CRASH, (fail.lineno, OLD_CRASH)
    proven, marks = {}, []

    def prove(mod, q, chain):
        if (mod, q) in proven or q not in v.index(mod):
            return
        proven[(mod, q)] = chain
        for call, straight in straight_calls(v, mod, v.index(mod)[q].body):
            if straight:
                tgt = resolve_call(v, mod, call, q)
                if tgt:
                    prove(tgt[0], tgt[1], chain + [f"{mod}.py:{call.lineno}"])

    for call, straight in straight_calls(v, DRAFT, main.body[:i]):
        if straight:
            tgt = resolve_call(v, DRAFT, call, "main")
            if tgt:
                prove(tgt[0], tgt[1], [f"{DRAFT}.py:{call.lineno}"])
            label = _mark_label(call)
            if label is not None:
                marks.append((call.lineno, label))
    for call, straight in straight_calls(v, DRAFT, [main.body[i]]):
        if not straight or _pos(call) >= _pos(fail) or any(node is fail for node in ast.walk(call)):
            continue  # after the failing call, or an enclosing call whose body never ran
        tgt = resolve_call(v, DRAFT, call, "main")
        if tgt:
            prove(tgt[0], tgt[1], [f"{DRAFT}.py:{call.lineno}"])
    proven[resolve_call(v, DRAFT, fail, "main")] = [f"{DRAFT}.py:{fail.lineno} (the failing call: entered, raised on its first line)"]
    return proven, sorted(marks)


def _mark_label(call):
    """The text a marker prints: the constant of t2_mem.mark(...) or of print("t2-phase: ..."); None for any other call."""
    fn = ast.unparse(call.func)
    if fn == "t2_mem.mark" and call.args:
        arg = call.args[0]
    elif fn == "print" and call.args and isinstance(call.args[0], ast.Constant) and str(call.args[0].value).startswith("t2-phase:"):
        return "t2-phase: " + str(call.args[0].value)[len("t2-phase:"):].strip()
    else:
        return None
    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
        return "t2-mem: " + arg.value
    if isinstance(arg, ast.JoinedStr) and arg.values and isinstance(arg.values[0], ast.Constant):
        return "t2-mem: " + str(arg.values[0].value).rstrip()
    return None


def _log_lines():
    return LOG_PATH.read_text(encoding="utf-8").splitlines()


def evidence(marks, old_line, crash_log, log):
    """The slot-2 log line that shows the code at old_line ran: its nearest preceding marker's line, else the traceback's."""
    prev = [m for m in marks if m[0] <= old_line]
    if not prev:
        return {"marker": None, "log_line": crash_log}
    mline, label = prev[-1]
    needle = label.replace("t2-mem: ", "t2-mem: ", 1)
    hit = next((n for n, text in enumerate(log, 1) if needle in text), None)
    return {"marker": label, "marker_old_line": mline, "log_line": hit if hit is not None else crash_log}


def _added_lines():
    """The draft-under-test lines the commits added (new side), and the lines next to a deletion (a deletion changes its neighbours)."""
    out = subprocess.run(["git", "diff", "-U0", SLOT2_REF, "--", str(DRAFT_PATH.relative_to(REPO))], cwd=REPO, check=True,
                         capture_output=True).stdout.decode("utf-8")
    added = set()
    for m in re.finditer(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", out, re.M):
        c = int(m.group(3))
        d = int(m.group(4)) if m.group(4) is not None else 1
        if d == 0:
            added.update({c, c + 1})  # a pure deletion sits between lines c and c+1
        else:
            added.update(range(c, c + d))
    return added


class Reach:
    """The callables reached from the given statements of the draft's main, each with its first line and whether that line is a port's."""

    def __init__(self, v):
        self.v = v
        self.first = {}

    def add(self, key, line, port):
        mod, q = key
        if key in self.first or q not in self.v.index(mod):
            return
        self.first[key] = (line, port)
        fn = self.v.index(mod)[q]
        for call in sorted(all_calls(fn.body), key=_pos):
            tgt = resolve_call(self.v, mod, call, q)
            if tgt:
                self.add(tgt, line, port)
        for nm in sorted(all_loads(fn.body), key=_pos):
            tgt = resolve_name(self.v, mod, nm.id, q)
            if tgt:
                self.add(tgt, line, port)
        own = {n.name for n in fn.body if isinstance(n, FUNCS)}
        for n in ast.walk(fn):
            if isinstance(n, ast.Return) and isinstance(n.value, ast.Name) and n.value.id in own:
                self.add((mod, q + "." + n.value.id), line, port)

    def add_statements(self, stmts, main_locals):
        for st in stmts:
            port = any(getattr(c.func, "attr", getattr(c.func, "id", None)) in PORT_CALLS for c in all_calls([st]))
            for call in sorted(all_calls([st]), key=_pos):
                tgt = resolve_call(self.v, DRAFT, call, "main")
                if tgt:
                    self.add(tgt, call.lineno, port)
            for nm in sorted(all_loads([st]), key=_pos):
                tgt = resolve_name(self.v, DRAFT, nm.id, "main")
                if tgt:
                    self.add(tgt, nm.lineno, port)
                if nm.id in main_locals:
                    t2 = resolve_call(self.v, DRAFT, main_locals[nm.id], "main")
                    if t2:
                        self.add(t2, nm.lineno, port)


def _main_locals(main):
    """name -> the call a main-level assignment binds it to (a factory's result, e.g. probe = make_probe_step(...))."""
    out = {}
    for st in main.body:
        if isinstance(st, ast.Assign) and isinstance(st.value, ast.Call):
            for t in st.targets:
                for nm in ast.walk(t):
                    if isinstance(nm, ast.Name):
                        out[nm.id] = st.value
    return out


def analyze(old_text, new_text, added, new_ref=None):
    """The analysis: the slot-2 draft's proof (its text and the modules at SLOT2_REF), and the draft under test's reach (its text and the
    modules at new_ref, or the working tree when new_ref is None)."""
    old, new = Version(old_text, ref=SLOT2_REF), Version(new_text, ref=new_ref)
    proven, marks = slot2_proof(old)
    old_main = old.index(DRAFT)["main"]
    old_i, _ = crash_of(old_main)
    new_main = new.index(DRAFT)["main"]
    new_i, new_fail = crash_of(new_main)
    locals_ = _main_locals(new_main)
    pre_u = [st for st in new_main.body[:new_i] if not (set(range(st.lineno, st.end_lineno + 1)) & added)]
    pre_a = [st for st in new_main.body[:new_i] if set(range(st.lineno, st.end_lineno + 1)) & added]
    tail = new_main.body[new_i:]
    r_pre_u, r_pre_a, r_tail = Reach(new), Reach(new), Reach(new)
    r_pre_u.add_statements(pre_u, locals_)
    r_pre_a.add_statements(pre_a, locals_)
    r_tail.add_statements(tail, locals_)
    direct = {}
    for c in all_calls(new_main.body):
        tgt = resolve_call(new, DRAFT, c, "main")
        if tgt:
            direct.setdefault(tgt, []).append(c.lineno)
    crash_log = next((n for n, text in enumerate(_log_lines(), 1) if OLD_CRASH_TEXT in text), None)
    log = _log_lines()

    def row(key, reach_map, section):
        mod, q = key
        line, port = reach_map.first[key]
        fn = new.index(mod)[q]
        r = {"module": mod, "qualname": q, "defined_line": fn.lineno, "first_line": line, "section": section}
        if key in proven:
            chain = proven[key]
            old_line = int(re.match(rf"{DRAFT}\.py:(\d+)", chain[0]).group(1))
            ev = evidence(marks, old_line, crash_log, log)
            r.update(status="RUN", evidence=ev, chain=chain, old_line=old_line)
        else:
            r.update(status="NOT_RUN", evidence=None, chain=None, old_line=None)
        if section == "A":
            if key in direct:
                r["path"] = "main 직접 호출"
            elif port:
                r["path"] = "루프 포트 인자"
            else:
                r["path"] = "호출 체인"
            r["direct_lines"] = sorted(direct.get(key, []))
        return r

    # A: everything the code from the crash statement on reaches, as the slot 2 list was made; the status says whether the run executed it
    # before the crash. B: what only the code added before the crash reaches (not in the unchanged code's reach).
    a_keys = list(r_tail.first)
    b_keys = [k for k in r_pre_a.first if k not in r_pre_u.first]
    items = [row(k, r_tail, "A") for k in sorted(a_keys)]
    added_items = [row(k, r_pre_a, "B") for k in sorted(b_keys)]
    return {"items": items, "added": added_items, "old_crash": OLD_CRASH, "old_crash_statement": old_i,
            "new_crash_line": new_fail.lineno, "new_crash_statement": new_i, "new_crash_statement_line": new_main.body[new_i].lineno,
            "log_crash_line": crash_log,
            "counts": {"RUN": sum(r["status"] == "RUN" for r in items), "NOT_RUN": sum(r["status"] == "NOT_RUN" for r in items)},
            "added_counts": {"RUN": sum(r["status"] == "RUN" for r in added_items), "NOT_RUN": sum(r["status"] == "NOT_RUN" for r in added_items)}}


def _load():
    old_text = subprocess.run(["git", "show", f"{SLOT2_REF}:{DRAFT_PATH.relative_to(REPO).as_posix()}"], cwd=REPO, check=True,
                              capture_output=True).stdout.decode("utf-8")
    return analyze(old_text, DRAFT_PATH.read_text(encoding="utf-8"), _added_lines())


RESULT = _load()
ITEMS = RESULT["items"]
ADDED_ITEMS = RESULT["added"]
COUNTS = RESULT["counts"]
ADDED_COUNTS = RESULT["added_counts"]


def _why(r):
    if r["status"] == "RUN":
        ev = r["evidence"]
        if r["chain"][0].endswith("(the failing call: entered, raised on its first line)"):
            return f"로그 {ev['log_line']}행 (트레이스백 줄 {OLD_CRASH}: 첫 줄에서 실패한 호출, 들어가기만 함) · 호출 5f03c6d 초안 {OLD_CRASH}행"
        if ev["marker"] is None:
            return (f"로그 {ev['log_line']}행 (표지 없음: 트레이스백 줄 {OLD_CRASH} 앞의 직선 코드는 모두 실행됨) · "
                    f"5f03c6d 초안 {r['old_line']}행 호출")
        return (f"로그 {ev['log_line']}행 (표지 `{ev['marker']}`, 5f03c6d 초안 {ev['marker_old_line']}행) · "
                f"호출 5f03c6d 초안 {r['old_line']}행")
    return "증거 없음, 실행 안 됨으로 셈"


def render():
    """The table file's text: the rules, the two sections with their counts, and one row per callable."""
    lines = [
        "# T2: 슬롯 2 #1이 1521행에서 멈춘 뒤 처음 도달하는 함수·클로저",
        "",
        f"기준: 초안 `scripts/elrobot/twoarm/episode_t2.py` (지금 작업 트리, 충돌 문장 {RESULT['new_crash_statement_line']}행, 실패 호출 "
        f"{RESULT['new_crash_line']}행). 슬롯 2 #1의 초안은 커밋 `{SLOT2_REF}`(0c12177과 같은 episode_t2.py, 1521행 = `background_names_of(scene)`).",
        f"로그: `{LOG_PATH}` (줄 {RESULT['log_crash_line']} = 1521행의 트레이스백 `in main`). 줄 번호 `초안 N행`은 5f03c6d 초안의 줄이고, "
        "`처음 도달`은 지금 초안의 줄이다.",
        "",
        "규칙 (AST, 실행 없음; 모듈 주석 참고):",
        "- 실행됨(RUN): 5f03c6d 초안에서 실패 호출 앞의 **직선 코드** 호출(if·while(참 아님)·조건식·내포식·람다 안은 제외, 범위 1회 이상인 for는 직선)로 "
        "도달했다. 실패 호출 `background_names_of`는 들어가서 첫 줄에서 실패했으므로 RUN이다.",
        "- 실행 안 됨(NOT_RUN): 증거가 없다. 증거가 없으면 실행 안 됨으로 센다.",
        "- 경로: `main 직접 호출` (main이 이름으로 부름), `루프 포트 인자` (make_ports·run_episode_loop·make_step_readings·apply_then_model의 "
        "인자로 넘어가 루프가 부름), `호출 체인` (다른 함수 안에서 부름).",
        "- 가정 하나: `FF_ROUTE`는 비었을 때의 `effort`다 (`effort_model.resolve_ff_route(None)`).",
        "",
        f"## A. 충돌 문장({RESULT['new_crash_statement_line']}행) 뒤에서 처음 도달 — 엄격 게이트 범위",
        "",
        f"합계 {len(ITEMS)}: 실행됨 {COUNTS['RUN']}, 실행 안 됨 {COUNTS['NOT_RUN']}.",
        "",
        "| # | 모듈 | 함수·클로저 | 정의 줄 | 처음 도달 (지금 초안) | 경로 | 슬롯 2 #1에서 실행됨 | 증거 또는 이유 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for n, r in enumerate(ITEMS, 1):
        lines.append(f"| {n} | {r['module']} | `{r['qualname']}` | {r['defined_line']} | {r['first_line']} | {r['path']} | "
                     f"{'예' if r['status'] == 'RUN' else '아니오'} | {_why(r)} |")
    lines += [
        "",
        f"## B. 지금 초안이 충돌 문장 앞에 새로 넣은 코드에서만 도달 — 슬롯 2 #1에 없던 코드",
        "",
        f"합계 {len(ADDED_ITEMS)}: 실행됨 {ADDED_COUNTS['RUN']}, 실행 안 됨 {ADDED_COUNTS['NOT_RUN']}.",
        "",
        "| # | 모듈 | 함수·클로저 | 정의 줄 | 처음 도달 (지금 초안) | 슬롯 2 #1에서 실행됨 | 증거 또는 이유 |",
        "|---|---|---|---|---|---|---|",
    ]
    for n, r in enumerate(ADDED_ITEMS, 1):
        why = _why(r) if r["status"] == "RUN" else "슬롯 2 #1에 없던 코드(충돌 앞에 새로 넣음) · 증거 없음, 실행 안 됨으로 셈"
        lines.append(f"| {n} | {r['module']} | `{r['qualname']}` | {r['defined_line']} | {r['first_line']} | "
                     f"{'예' if r['status'] == 'RUN' else '아니오'} | {why} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    if "--write" in sys.argv:
        TABLE.write_text(render(), encoding="utf-8")
        print(f"wrote {TABLE}")
    print(COUNTS, ADDED_COUNTS, RESULT["new_crash_line"], RESULT["new_crash_statement_line"])
