# SPDX-License-Identifier: Apache-2.0
"""The call-signature check of the T2 copy (scripts/elrobot/twoarm/check_t2_calls.py), pure AST: each call that can be bound to a definition in
the repo is bound to its parameters, and every other call is counted under the reason it was not bound.

The binder is checked against :meth:`inspect.Signature.bind` on the same signatures. A planted repo (written to a temporary directory) gives
the problems and the skip reasons each case is supposed to get. The T1 copy is the clean contrast; the T2 copy has no call problem (its
four crash sites are scope problems, see test_elrobot_t2_scopes_check.py)."""

import ast
import inspect
import sys
from pathlib import Path

import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import check_t2_calls as C  # noqa: E402


def _args_of(sig):
    return ast.parse(f"def fn{sig}: pass").body[0].args


@pytest.mark.parametrize("sig, n_positional, keywords", [
    ("(a, b=1, *, c, d=2)", 1, ["c"]),
    ("(a, b=1, *, c, d=2)", 1, []),
    ("(a, b=1, *, c, d=2)", 3, ["c"]),
    ("(a, b=1, *, c, d=2)", 1, ["c", "zz"]),
    ("(a, b=1, *, c, d=2)", 1, ["a", "c"]),
    ("(a, b=1, *, c, d=2)", 0, []),
    ("(a, /, b)", 2, []),
    ("(a, /, b)", 1, ["b"]),
    ("(a, /, b)", 0, ["a", "b"]),
    ("(a, /, b, *, c)", 1, ["b", "c"]),
    ("(a, /, b, *, c)", 1, ["a"]),
    ("(*args, k)", 5, ["k"]),
    ("(*args, k)", 1, []),
    ("(a, **kw)", 1, ["x", "y"]),
    ("(a, **kw)", 2, ["a"]),
    ("(a=1, b=2)", 0, []),
    ("(a=1, b=2)", 3, []),
    ("(a, b, *, c=0)", 2, ["c"]),
    ("(a, b, *, c=0)", 2, []),
    ("(a, *rest, b, c)", 1, ["b", "c"]),
    ("(a, *rest, b, c)", 1, ["b"]),
    ("()", 0, []),
    ("()", 1, []),
    ("(a, b=1, c=2)", 1, ["c"]),
    ("(a, b=1, c=2)", 1, ["b", "c"]),
])
def test_the_binder_agrees_with_inspect_bind(sig, n_positional, keywords):
    ns = {}
    exec(f"def fn{sig}: pass", ns)  # the real signature, as Python reads it
    try:
        inspect.signature(ns["fn"]).bind(*[None] * n_positional, **{k: None for k in keywords})
        real_fits = True
    except TypeError:
        real_fits = False
    assert (C.bind_error(_args_of(sig), n_positional, keywords) is None) == real_fits


# -- a planted repo: the problems and the reasons each call is supposed to get ----------------------------------------------

MOD_A = "\n".join([
    "def f(a, b=1, *, c, d=2):",          # 1
    "    return a",                        # 2
    "class K:",                            # 3
    "    def __init__(self, x, y=0):",    # 4
    "        self.x = x",                  # 5
    "def deco(fn):",                      # 6
    "    return fn",                       # 7
    "@deco",                              # 8
    "def g(a):",                          # 9
    "    return a",                        # 10
    "h = 3",                              # 11
    "from mod_b import re_exported",      # 12
    "",
])
MOD_B = "\n".join([
    "def re_exported(p):",                 # 1
    "    return p",                        # 2
    "if True:",                            # 3
    "    def in_branch(q):",               # 4
    "        return q",                    # 5
    "def star_free(z, /, w):",             # 6
    "    return z",                        # 7
    "",
])
COPY = "\n".join([
    "import mod_a as A",                   # 1
    "import mod_b as B",                   # 2
    "import numpy as np",                  # 3
    "from mod_a import f as ff",           # 4
    "from mod_b import re_exported",       # 5
    "import mod_a as Z",                   # 6
    "import mod_b as Z",                   # 7
    "def local(a, *, k):",                 # 8
    "    return a",                        # 9
    "def use(args):",                      # 10
    "    A.f(1, c=2)",                     # 11  bound, fits
    "    A.f(1)",                          # 12  missing keyword-only c
    "    A.f(1, 2, 3, c=1)",               # 13  too many positional
    "    A.f(1, zz=2, c=1)",               # 14  unexpected keyword
    "    A.f(1, a=2, c=1)",                # 15  multiple values for a
    "    A.nope(1)",                       # 16  no such attribute
    "    A.g(1)",                          # 17  decorated: skipped
    "    A.h(1)",                          # 18  assigned, not a def: skipped
    "    A.K(1)",                          # 19  bound through __init__
    "    A.K()",                           # 20  missing x
    "    ff(1, c=3)",                      # 21  bound through from-import
    "    A.f(*args)",                      # 22  star: skipped
    "    np.zeros(3)",                     # 23  outside the repo: skipped
    "    args.method()",                   # 24  object method: skipped
    "    print(1)",                        # 25  builtin: skipped
    "    re_exported(1)",                  # 26  bound through the re-export of mod_b
    "    B.in_branch(1)",                  # 27  defined inside an if of mod_b: skipped
    "    B.star_free(1, 2)",               # 28  positional-only z, bound
    "    B.star_free(1, w=2)",             # 29  bound
    "    local(1)",                        # 30  missing keyword-only k
    "    local(1, k=2)",                   # 31  bound
    "    Z.f(1, c=1)",                     # 32  alias bound to two modules: skipped
    "def shadow(A):",                      # 33
    "    return A.f(1, c=1)",              # 34  the alias is a parameter here: skipped
    "",
])


@pytest.fixture
def planted(tmp_path):
    (tmp_path / "mod_a.py").write_text(MOD_A, encoding="utf-8")
    (tmp_path / "mod_b.py").write_text(MOD_B, encoding="utf-8")
    copy = tmp_path / "copy.py"
    copy.write_text(COPY, encoding="utf-8")
    return copy, tmp_path


def test_the_planted_calls_get_their_problems_on_the_lines_they_are_on(planted):
    copy, repo = planted
    result = C.check_file(copy, repo)
    assert [(p.line, p.kind) for p in result.problems] == [
        (12, "bind"), (13, "bind"), (14, "bind"), (15, "bind"), (16, "no_such_attribute"), (20, "bind"), (30, "bind")]
    assert "missing keyword-only c" in result.problems[0].detail and "no attribute nope" in result.problems[4].detail


def test_the_planted_calls_are_bound_or_counted_under_their_reason_and_none_is_lost(planted):
    copy, repo = planted
    result = C.check_file(copy, repo)
    assert result.bound == 7 and result.total_calls == 23
    skipped = {reason: lines for reason, lines in result.skipped.items()}
    assert skipped[C.REASON_DECORATED] == [17]
    assert skipped[C.REASON_ASSIGNED] == [18]
    assert skipped[C.REASON_STAR_ARGS] == [22]
    assert skipped[C.REASON_EXTERNAL] == [23]
    assert skipped[C.REASON_METHOD] == [24]
    assert skipped[C.REASON_BUILTIN] == [25]
    assert skipped[C.REASON_BRANCH] == [27]
    assert skipped[C.REASON_AMBIGUOUS] == [32]
    assert skipped[C.REASON_ALIAS_REBOUND] == [34]
    assert result.bound + sum(len(v) for v in result.skipped.values()) + len(result.problems) == result.total_calls


def test_the_command_exits_one_on_a_problem_and_prints_the_table_of_skipped_calls(planted, capsys):
    copy, repo = planted
    assert C.main([str(copy), "--repo", str(repo)]) == 1
    out = capsys.readouterr().out
    assert "[건너뛴 호출 · 이유별]" in out and "checked (bound) 7, skipped 9, problems 7, calls 23" in out


# -- the copies ------------------------------------------------------------------------------------------------------


def test_the_t1_copy_has_no_call_problem_and_no_call_is_lost():
    result = C.check_file(TWOARM / "episode_tofu.py")
    assert result.problems == [], [(p.line, p.call, p.detail) for p in result.problems]
    assert result.bound + sum(len(v) for v in result.skipped.values()) == result.total_calls


def test_the_real_t2_copy_has_no_call_problem_and_no_call_is_lost():
    result = C.check_file(TWOARM / "episode_t2.py")
    assert result.problems == [], [(p.line, p.call, p.detail) for p in result.problems]
    assert result.bound + sum(len(v) for v in result.skipped.values()) == result.total_calls
