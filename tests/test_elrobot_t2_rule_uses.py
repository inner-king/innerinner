# SPDX-License-Identifier: Apache-2.0
"""What the T2 copy takes from the PhysX cutting rule (scripts/elrobot/twoarm/episode_t2.py), read from the syntax tree.

T2's food is MPM particles, so the PhysX rule never reads a blade and its cut log stays empty. The rule is still registered (the knife's cutting
entry, and the registration check), and some outside lines of the copy call it. The copy's outside lines must equal T1's, so those lines stay:
they are inert in T2 (no cuttable candidate exists), and nothing recorded as a result may come from them. This file lists the allowed uses, so
that a new one is a decision, not an accident. Each entry says what the use is for.
"""

import ast
from pathlib import Path

COPY = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm" / "episode_t2.py"

#: The allowed (receiver, attribute) uses of the rule in the copy, and what each one is for.
ALLOWED = {
    ("rule", "configure"): "sets the rule's pieces folder (T1 episode_tofu.py 653); no PhysX cut in T2, so no piece is written",
    ("rule", "get_cutting_rule"): "the registration check: the rule is in the scene (the knife's cutting entry registers it)",
    ("scene.transition_rule_api", "refresh_all_rules"): "a T1 outside line (episode_tofu.py 796): no cuttable candidate, so nothing refreshes",
    ("scene.transition_rule_api", "step"): "a T1 outside line (episode_tofu.py 1487): inert in T2 (no candidate); the tick's physics step calls it",
    ("cut_rule", "monitor"): "a T1 outside line (episode_tofu.py 1490-1492): feeds cur['blade'], which nothing reads or records",
    ("cut_rule", "cut_log"): "the notes' record of the rule's log (run_notes.json, written last); empty in T2; not a result",
    ("cut_rule", "last_decisions"): "the notes' record of the rule's last decisions (run_notes.json); empty in T2; not a result",
}

#: Names of the T1 blade-edge check (episode_tofu.py 796-805). T2 has no such check: its edge is compared on CPU (test_elrobot_t2_knife_axis.py).
FORBIDDEN = {"edge_fields", "cutting_spec"}


def _tree():
    return ast.parse(COPY.read_text(encoding="utf-8"))


def _rule_uses(tree):
    pairs = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            receiver = ast.unparse(node.value)
            if receiver in {"rule", "cut_rule", "scene.transition_rule_api"}:
                pairs.add((receiver, node.attr))
    return pairs


def test_the_rule_is_used_only_in_the_allowed_ways():
    tree = _tree()
    found = _rule_uses(tree)
    assert found - set(ALLOWED) == set(), f"an unclassified use of the rule: {sorted(found - set(ALLOWED))}"
    assert set(ALLOWED) - found == set(), f"an allowed use that the copy no longer has: {sorted(set(ALLOWED) - found)}"


def test_the_blade_edge_check_of_t1_is_not_in_t2():
    tree = _tree()
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)} | {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert not (FORBIDDEN & names), f"the T1 blade-edge check is back: {sorted(FORBIDDEN & names)}"


def test_the_monitor_blade_series_has_one_writer_and_no_reader():
    """cur['blade'] is appended by the monitor's read and read by nothing: a reader added later would make a rule result a record."""
    tree = _tree()
    subs = [n for n in ast.walk(tree) if isinstance(n, ast.Subscript) and ast.unparse(n.value) == "cur" and ast.unparse(n.slice) == "'blade'"]
    assert len(subs) == 1, [s.lineno for s in subs]
    appends = [n for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr == "append" and n.value is subs[0]]
    assert len(appends) == 1, "cur['blade'] is only ever appended to"
