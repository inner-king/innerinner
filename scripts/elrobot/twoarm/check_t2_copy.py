# SPDX-License-Identifier: Apache-2.0
"""Checks the T2 copy (episode_t2.py) against the block table (EPISODE_T2_BLOCKS.md) and the T1 copy (episode_tofu.py).

The table gives every two-tool block of the T1 copy one verdict. The copy keeps the block markers ("# --- 두부 전용 begin: <name> ---" and
"end") for the blocks it keeps (C, B and M). The checks, per verdict:
  C  the body is byte-equal to the T1 body (every line, its indentation included).
  B  the body differs from T1's; its unified diff goes into the report, one per block.
  M  a module call. It counts as M only when (a) the table names it as ``symbols: module.symbol, ...`` and each symbol exists at the top
     level of that module's file, (b) the body references one of the named symbols, and (c) the body has at most M_LIMIT_LINES code lines
     (comments and blank lines do not count). A table M that fails (b) or (c) counts as B.
  I  the block is absent from the copy (the code comes from the T1 module).
  D  the block is absent from the copy, markers too.
Further rules:
  * Every marker in the copy must be a block the table names, and the table must name each T1 block.
  * The lines outside the markers must be T1's outside lines, exactly: a change there is a silent change of the copy's code and is refused.
  * The counted copy blocks (C + B, after the M rule) must be at most COPY_CAP (60).
  * The T1 file must be the one the table was written against (its sha256 is in the table's header).

Usage:
    python check_t2_copy.py <episode_t2.py> [--report <report.md>]
Exit status 0 when every check passes; otherwise 1, with the failures printed.
"""

import ast
import difflib
import hashlib
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
T1_COPY = HERE / "episode_tofu.py"
TABLE = HERE / "EPISODE_T2_BLOCKS.md"
BEGIN = "# --- 두부 전용 begin: "
END = "# --- 두부 전용 end: "
M_LIMIT_LINES = 15  # the hand-set limit on a module-call block's code lines (the coordinator's rule, 2026-11-15); the one place it is set
COPY_CAP = 60  # the copy's cap on C + B blocks (the coordinator's decision (b), 12:30)
ROW = re.compile(r"^\| (\d+) \| (\d+)-(\d+) \| (.*?) \| (\w) \| (.*) \|$")
SHA = re.compile(r"sha256 `([0-9a-f]{64})`")
SYMBOLS = "symbols:"


class CopyCheckError(RuntimeError):
    """The table, the T1 copy or the T2 copy is not what the check needs."""


def parse_symbols(basis):
    """The dotted names after ``symbols:`` (up to the first ';'), or [] when the basis names none."""
    if not basis.startswith(SYMBOLS):
        return []
    part = basis[len(SYMBOLS):].split(";")[0].replace("(예정)", "")
    return [x.strip() for x in part.split(",") if x.strip()]


def top_level_names(path):
    """The names defined at the top level of a module file (functions, classes, and assigned names), read from its source."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names


def symbol_exists(dotted, twoarm=HERE):
    module, _, sym = dotted.partition(".")
    path = Path(twoarm) / f"{module}.py"
    return bool(sym) and path.exists() and sym in top_level_names(path)


def parse_table(text):
    """The table's rows: (number, name, verdict, basis), and the sha256 of the T1 copy it was written against."""
    m = SHA.search(text)
    if m is None:
        raise CopyCheckError("the table's header has no sha256 of the T1 copy")
    rows = []
    for line in text.splitlines():
        r = ROW.match(line)
        if r:
            rows.append((int(r.group(1)), r.group(4), r.group(5), r.group(6)))
    if not rows:
        raise CopyCheckError("the table has no rows")
    bad = [v for _n, _name, v, _b in rows if v not in ("C", "B", "M", "I", "D", "L")]
    if bad:
        raise CopyCheckError(f"unknown verdicts {bad}")
    return rows, m.group(1)


def blocks_of(lines):
    """The blocks of a copy: name -> body lines (the markers excluded). A name used twice is an error."""
    out, name, body = {}, None, None
    for line in lines:
        s = line.strip()
        if s.startswith(BEGIN):
            if name is not None:
                raise CopyCheckError(f"block {name!r} is not closed before {s[len(BEGIN):]!r} begins")
            name = s[len(BEGIN):].rstrip(" -")
            if name in out:
                raise CopyCheckError(f"the block name {name!r} is used twice")
            body = []
            continue
        if s.startswith(END):
            if name is None:
                raise CopyCheckError("an end marker without a begin")
            out[name] = body
            name, body = None, None
            continue
        if name is not None:
            body.append(line)
    if name is not None:
        raise CopyCheckError(f"block {name!r} is not closed")
    return out


def outside_lines(lines):
    """The lines outside every block, markers included as blocks (a block's marker lines and body are not outside)."""
    out, inside = [], False
    for line in lines:
        s = line.strip()
        if s.startswith(BEGIN):
            inside = True
            continue
        if s.startswith(END):
            inside = False
            continue
        if not inside:
            out.append(line)
    return out


def code_lines(body):
    return [l for l in body if l.strip() and not l.strip().startswith("#")]


def effective_verdict(verdict, basis, body):
    """The verdict the copy earns: an M stays M only when it names real symbols, references one, and fits the line limit; otherwise B."""
    if verdict != "M":
        return verdict, ""
    symbols = parse_symbols(basis)
    if not symbols:
        return "B", "the M names no symbol"
    text = "\n".join(body)
    if not any(re.search(rf"\b{re.escape(s.partition('.')[2])}\b", text) for s in symbols):
        return "B", "the body references none of the named symbols"
    n = len(code_lines(body))
    if n > M_LIMIT_LINES:
        return "B", f"the body has {n} code lines (limit {M_LIMIT_LINES})"
    return "M", ""


SPAN = re.compile(r"^\| (\d+) \| (\d+)-(\d+) \| (.*?) \| (\w) \| (.*) \|$")


def table_spans(text):
    """name -> (start, end): the T1 lines the block owns, from the table's lines column. start is the begin marker's line; end is the end
    marker's line, or later when the block owns lines after its end marker (a statement the block's end cuts through)."""
    out = {}
    for line in text.splitlines():
        r = SPAN.match(line)
        if r:
            out[r.group(4)] = (int(r.group(2)), int(r.group(3)))
    return out


_COMPOUND = ("FunctionDef", "AsyncFunctionDef", "ClassDef", "If", "For", "AsyncFor", "While", "With", "AsyncWith", "Try")
_CONTAINERS = ("Dict", "List", "Tuple", "Set", "Call", "BinOp", "BoolOp", "Compare")


def boundary_violations(t1_lines, spans, verdicts=None):
    """The statement rule for the table's block boundaries, read from T1 with ast.

    For a block owning code lines f..l, p is the code line before f and n the code line after l:
      A  a simple statement that starts inside the block and runs past its last line: the block cuts a statement. Always a violation.
      B  a simple statement that starts before the block and ends inside it: allowed only when p and f are the neighbours of two elements
         of a container that starts before f (a dict entry, a call argument, an operand: an element boundary of an enclosing container).
      E  a statement that encloses the block: both ends need such an element boundary (p|f and l|n).
    Returns (name, 'start' or 'end', reason) tuples.
    """
    import ast
    tree = ast.parse("\n".join(t1_lines) + "\n")
    nodes = list(ast.walk(tree))
    simple = [(n.lineno, n.end_lineno) for n in nodes
              if isinstance(n, ast.stmt) and type(n).__name__ not in _COMPOUND]

    def children(n):
        out = []
        for _f, val in ast.iter_fields(n):
            for v in (val if isinstance(val, list) else [val]):
                if isinstance(v, ast.AST) and hasattr(v, "lineno"):
                    out.append(v)
        return out

    def enclosing_element_boundary(a, b, f):
        """a container that starts before f (it encloses the block), with a child ending at a and a child starting at b."""
        for n in nodes:
            if type(n).__name__ in _CONTAINERS and hasattr(n, "lineno") and n.lineno < f and n.end_lineno >= b:
                kids = children(n)
                if any(c.end_lineno == a for c in kids) and any(c.lineno == b for c in kids):
                    return True
        return False

    def is_code(i):
        t = t1_lines[i - 1].strip()
        return bool(t) and not t.startswith("#")

    bad = []
    for name, where, reason, a, b in boundary_cases(t1_lines, spans, is_code, simple, enclosing_element_boundary):
        if verdicts is not None and verdicts.get(name) == "C":
            continue  # a C block is copied verbatim: its cut is harmless if its neighbours are C or outside lines (c_adjacency_failures)
        bad.append((name, where, reason))
    return bad


def boundary_cases(t1_lines, spans, is_code, simple, enclosing_element_boundary):
    """Every statement cut by a block boundary: (name, where, reason, statement first line, statement last line)."""
    bad = []
    for name, (start, end) in spans.items():
        body = [i for i in range(start, end + 1) if is_code(i)]
        if not body:
            continue
        f, l = body[0], body[-1]
        p = max((i for i in range(1, f) if is_code(i)), default=None)
        n = min((i for i in range(l + 1, len(t1_lines) + 1) if is_code(i)), default=None)
        for a, b in simple:
            if f <= a <= l < b:
                bad.append((name, "end", f"the statement at line {a} starts inside the block and runs to line {b}, past its last line {l}", a, b))
            elif a < f <= b <= l:
                if p is None or not enclosing_element_boundary(p, f, f):
                    bad.append((name, "start", f"the statement from line {a} ends at line {b}, inside the block from line {f}", a, b))
            elif a < f and b > l:
                if p is None or not enclosing_element_boundary(p, f, f):
                    bad.append((name, "start", f"the block at line {f} is inside the statement from line {a}, not at an element boundary", a, b))
                if n is None or not enclosing_element_boundary(l, n, f):
                    bad.append((name, "end", f"the block ending at line {l} is inside the statement from line {a}, not at an element boundary", a, b))
    return bad


def c_adjacency_failures(t1_lines, spans, rows, t1_body, t2_body):
    """A C block that cuts a statement is harmless only if the statement's other lines are C or outside lines, or a B block whose changed
    lines do not touch them. Any D, M or L block holding one of those lines, or a changed line of a B block there, is a failure."""
    import difflib
    verdict = {n: v for _no, n, v, _b in rows}
    lines_of = {}
    for name, (st, en) in spans.items():
        lines_of[name] = [i for i in range(st, en + 1)
                          if t1_lines[i - 1].strip() not in (CK_BEGIN(name), CK_END(name))
                          and not (t1_lines[i - 1].strip().startswith(BEGIN) or t1_lines[i - 1].strip().startswith(END))]
    changed = {}
    for name in spans:
        if verdict.get(name) != "B":
            continue
        a_body = t1_body.get(name, [])
        b_body = t2_body.get(name, None)
        if b_body is None:
            changed[name] = set(lines_of[name])  # absent from the copy: every line is gone
            continue
        sm = difflib.SequenceMatcher(None, a_body, b_body, autojunk=False)
        touched = set()
        for tag, i1, i2, _j1, _j2 in sm.get_opcodes():
            if tag in ("replace", "delete"):
                touched.update(lines_of[name][k] for k in range(i1, min(i2, len(lines_of[name]))))
        changed[name] = touched
    import ast
    fails = []
    for name, where, reason, a, b in boundary_cases(t1_lines, spans, lambda i: bool(t1_lines[i - 1].strip()) and not t1_lines[i - 1].strip().startswith("#"),
                                                     [(n.lineno, n.end_lineno) for n in ast.walk(ast.parse("\n".join(t1_lines) + "\n"))
                                                      if isinstance(n, ast.stmt) and type(n).__name__ not in _COMPOUND],
                                                     lambda x, y, f: _enclosing(ast.parse("\n".join(t1_lines) + "\n"), x, y, f)):
        if verdict.get(name) != "C":
            continue
        own = set(lines_of[name])
        for ln in range(a, b + 1):
            if ln in own:
                continue
            for other, (st, en) in spans.items():
                if other == name or not (st <= ln <= en):
                    continue
                if verdict.get(other) in ("D", "M", "L"):
                    fails.append(f"{name!r} (C) cuts statement lines {a}-{b}; line {ln} is in {other!r}, which is {verdict[other]}")
                elif verdict.get(other) == "B" and ln in changed.get(other, set()):
                    fails.append(f"{name!r} (C) cuts statement lines {a}-{b}; line {ln} is a changed line of {other!r}")
    return sorted(set(fails))


def _enclosing(tree, a, b, f):
    import ast
    kids_of = lambda n: [c for _f, v in ast.iter_fields(n) for c in (v if isinstance(v, list) else [v]) if isinstance(c, ast.AST) and hasattr(c, "lineno")]
    for n in ast.walk(tree):
        if type(n).__name__ in _CONTAINERS and hasattr(n, "lineno") and n.lineno < f and n.end_lineno >= b:
            k = kids_of(n)
            if any(c.end_lineno == a for c in k) and any(c.lineno == b for c in k):
                return True
    return False


def t1_blocks(t1_lines, spans):
    """name -> body: the T1 lines of the span with every block marker removed (a merged span holds its partner's markers too).

    A row's own markers, when it has them, must both lie in its span. A span without markers (an outside edit, O) takes all its lines.
    """
    out = {}
    for name, (start, end) in spans.items():
        body = []
        own = {"begin": 0, "end": 0}
        for i in range(start, end + 1):
            t = t1_lines[i - 1].strip()
            if t.startswith(BEGIN):
                if t == CK_BEGIN(name):
                    own["begin"] += 1
                continue
            if t.startswith(END):
                if t == CK_END(name):
                    own["end"] += 1
                continue
            body.append(t1_lines[i - 1])
        if own["begin"] != own["end"] or own["begin"] > 1:
            raise CopyCheckError(f"the span of {name!r} in T1 has {own['begin']} begin and {own['end']} end markers of its own")
        out[name] = body
    return out


def CK_BEGIN(name):
    return BEGIN + name + " ---"


def CK_END(name):
    return END + name + " ---"


def owned_lines(spans):
    """The T1 line numbers (1-based) that a table span owns."""
    own = set()
    for start, end in spans.values():
        own.update(range(start, end + 1))
    return own


def outside_t1(t1_lines, spans):
    own = owned_lines(spans)
    return [l for i, l in enumerate(t1_lines, 1) if i not in own]


def outside_t2(t2_lines):
    """The copy's lines outside every block marker range (a block's markers and body are not outside)."""
    out, inside = [], False
    for line in t2_lines:
        s = line.strip()
        if s.startswith(BEGIN):
            inside = True
            continue
        if s.startswith(END):
            inside = False
            continue
        if not inside:
            out.append(line)
    return out


def marker_spans(t1_lines, rows):
    """Spans from the T1 markers alone (for callers without a table's span column)."""
    out = {}
    for _no, name, _v, _b in rows:
        try:
            b = next(i for i, l in enumerate(t1_lines, 1) if l.strip() == CK_BEGIN(name))
            e = next(i for i, l in enumerate(t1_lines, 1) if l.strip() == CK_END(name))
        except StopIteration:
            continue
        out[name] = (b, e)
    return out


def check(t1_lines, t2_lines, rows, spans=None):
    """The checks: returns (failures, diffs, counts). counts: the effective C, B, M, I, D, and copy = C + B (O blocks included)."""
    if spans is None:
        spans = marker_spans(t1_lines, rows)
    t1 = t1_blocks(t1_lines, spans)
    t2 = blocks_of(t2_lines)
    fail, diffs = [], {}
    import ast
    try:
        ast.parse("\n".join(t2_lines) + "\n")
    except SyntaxError as err:
        fail.append(f"the copy does not parse: line {err.lineno}: {err.msg}")
    for no, name, verdict, basis in rows:
        if "(예정)" in basis:
            continue  # a planned symbol: its module is not written yet (the copy names it all the same)
        for sym in parse_symbols(basis):
            if not symbol_exists(sym):
                fail.append(f"{no} {name!r}: the symbol {sym!r} does not exist in its module")
    names = {n for _no, n, _v, _b in rows}
    merged = {m.strip() for _no, _n, _v, b in rows for m in re.findall(r"merged: ([^;]+)", b)}
    t1_marked = set(re.findall(r"^# --- 두부 전용 begin: (.*) ---$", "\n".join(t1_lines), re.M))
    for name in sorted(t1_marked - names - merged):
        fail.append(f"T1 has a block {name!r} that the table does not name")
    for name in sorted(names - set(spans)):
        fail.append(f"the table row {name!r} has no span")
    for name in sorted(set(t2) - names):
        fail.append(f"the copy has a marker for {name!r}, which the table does not name")
    verdicts = {n: v for _no, n, v, _b in rows}
    for v in boundary_violations(t1_lines, spans, verdicts):
        fail.append(f"{v[0]!r}: a block boundary cuts a statement ({v[1]}): {v[2]}")
    for msg in c_adjacency_failures(t1_lines, spans, rows, t1, t2):
        fail.append(msg)
    counts = {"C": 0, "B": 0, "M": 0, "I": 0, "D": 0, "L": 0}
    for no, name, verdict, basis in rows:
        if name not in t1:
            continue
        here = name in t2
        body = t2.get(name, [])
        eff, why = effective_verdict(verdict, basis, body) if here else (verdict, "")
        counts[eff] += 1
        if eff == "C":
            if not here:
                fail.append(f"{no} {name!r} (C): missing from the copy")
            elif body != t1[name]:
                fail.append(f"{no} {name!r} (C): the body differs from T1's")
        elif eff in ("B", "M"):
            if not here:
                fail.append(f"{no} {name!r} ({verdict}): missing from the copy")
            elif eff == "B" and verdict == "B" and body == t1[name]:
                fail.append(f"{no} {name!r} (B): the body is the same as T1's, so it is not a changed block")
            elif verdict == "B" or eff == "B":
                diffs[name] = "\n".join(difflib.unified_diff(t1[name], body, "T1", "T2", lineterm="", n=2))
        elif eff == "I":
            if here:
                fail.append(f"{no} {name!r} (I): the block is copied, but it is imported from T1")
        elif eff == "D":
            if here:
                fail.append(f"{no} {name!r} (D): the block is still in the copy")
        elif eff == "L":
            if here:
                fail.append(f"{no} {name!r} (L): the block moved to a T2 module function, and is still in the copy")
    copy_n = counts["C"] + counts["B"]
    counts["copy"] = copy_n
    if copy_n > COPY_CAP:
        fail.append(f"the copy has {copy_n} C + B blocks; the cap is {COPY_CAP}")
    o1, o2 = outside_t1(t1_lines, spans), outside_t2(t2_lines)
    if o1 != o2:
        first = next((k for k, (a, b) in enumerate(zip(o1, o2)) if a != b), min(len(o1), len(o2)))
        fail.append(f"the lines outside the blocks differ from T1's ({len(o1)} in T1, {len(o2)} in the copy; first difference at outside line {first + 1})")
    return fail, diffs, counts


def report_text(diffs, failures, counts, order=None):
    lines = ["# T2 copy check: the changed blocks (B) against T1", ""]
    lines.append(f"Counts (after the M rule): C {counts.get('C', 0)}, B {counts.get('B', 0)}, M {counts.get('M', 0)}, I {counts.get('I', 0)}, "
                 f"D {counts.get('D', 0)}; copy blocks C + B = {counts.get('copy', 0)} (cap {COPY_CAP}).")
    lines.append("")
    lines.append(f"Failures: {len(failures)}." if failures else "Failures: none.")
    for f in failures:
        lines.append(f"- {f}")
    lines.append("")
    for name in sorted((k for k in diffs if k != "__demoted__"), key=lambda k: -(order or {}).get(k, 0)):
        lines.append(f"## {name}")
        lines.append("")
        lines.append("```diff")
        lines.append(diffs[name] or "(no lines differ)")
        lines.append("```")
        lines.append("")
    text = "\n".join(lines)
    return re.sub(r"[ \t]+$", "", text, flags=re.M).rstrip("\n") + "\n"


def run(t2_path, t1_path=T1_COPY, table_path=TABLE):
    t1_bytes = Path(t1_path).read_bytes()
    rows, want_sha = parse_table(Path(table_path).read_text(encoding="utf-8"))
    got_sha = hashlib.sha256(t1_bytes).hexdigest()
    if got_sha != want_sha:
        raise CopyCheckError(f"the T1 copy's sha256 is {got_sha}; the table was written against {want_sha}")
    t1_lines = t1_bytes.decode("utf-8").splitlines()
    t2_lines = Path(t2_path).read_text(encoding="utf-8").splitlines()
    return check(t1_lines, t2_lines, rows, table_spans(Path(table_path).read_text(encoding="utf-8")))


def CK_T1_LINES_FOR_ORDER():
    return T1_COPY.read_text(encoding="utf-8").splitlines()


def main(argv):
    if not argv or argv[0].startswith("-"):
        print(__doc__)
        return 2
    report = Path(argv[argv.index("--report") + 1]) if "--report" in argv else None
    try:
        failures, diffs, counts = run(argv[0])
    except CopyCheckError as err:
        print(f"check stopped: {err}")
        return 1
    if report is not None:
        t1_blocks = blocks_of(CK_T1_LINES_FOR_ORDER())
        order = {k: len(code_lines(v)) for k, v in t1_blocks.items()}
        report.write_text(report_text(diffs, failures, counts, order), encoding="utf-8")
    for line in failures:
        print("FAIL", line)
    for note in diffs.get("__demoted__", []):
        print("NOTE", note)
    print(f"copy blocks C + B = {counts['copy']} (cap {COPY_CAP}); {len(failures)} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
