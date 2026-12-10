# SPDX-License-Identifier: Apache-2.0
"""The scope prereg's accepted editions (V1_SCOPE_VERDICT_PREREG_ko.md, outside the repository) and their frozen copies.

The judge accepts the editions in t2_v1_judge.SCOPE_PREREG_EDITIONS (the 10판 and the 11판). The same rule as the force prereg's
(test_elrobot_t2_prereg_editions.py), with named sections instead of pin sections:

  (i)   each frozen copy hashes to its pin (the first 16 hex digits of its sha256);
  (ii)  the live file is one of the accepted editions (it is 10 until the 11판 is swapped in; both must pass);
  (iii) an edition's rule body is the baseline (10판) rule body byte for byte, where the rule body is the text after the title line, without
        the line that quotes the 10판 title ("10판의 첫 줄:") and without exactly the sections the entry names in added_sections (11판: 3h
        and 3i). A section the entry does not name is refused, and a changed rule line is refused, whatever the review says. A named addition
        needs a reviewed reason in rule_change_review: a table line alone is not enough.

The file checks skip where the review folder is not on this machine; the synthetic and planted checks always run.
"""

import hashlib, os
import sys
from pathlib import Path

import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import t2_v1_judge as J  # noqa: E402

REVIEW = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/review_codelead_1114'))
LIVE = REVIEW / "V1_SCOPE_VERDICT_PREREG_ko.md"
BASELINE = "10"
#: The line 11 quotes the 10판 title with (its own first line is its title).
QUOTED_TITLE = "10판의 첫 줄:"


def _without_sections(lines, names):
    """The lines with each named section removed: a section is its heading ("## 3h.") and the lines to the next "## " heading."""
    out, skipping = [], False
    for line in lines:
        if line.startswith("## "):
            skipping = any(line.startswith(f"## {name}.") for name in names)
        if not skipping:
            out.append(line)
    return out


def rule_body(text, entry):
    """The rule body of an edition: the lines after the title line, without the quoted 10판 title and without the entry's added sections."""
    lines = text.splitlines(keepends=True)[1:]  # the title line
    lines = [line for line in lines if not line.startswith(QUOTED_TITLE)]
    return "".join(_without_sections(lines, entry["added_sections"]))


def edition_problem(text, entry, baseline_text):
    """None when the edition is accepted for its text; else why it is refused."""
    for name in entry["added_sections"]:
        if sum(1 for line in text.splitlines() if line.startswith(f"## {name}.")) != 1:
            return f"the named section {name} is not in the copy exactly once"
    if rule_body(text, entry).encode("utf-8") != rule_body(baseline_text, {"added_sections": ()}).encode("utf-8"):
        return "its text differs from the 10판 rule body outside the sections the table names"
    if entry["added_sections"] and not entry.get("rule_change_review"):
        return "it adds named sections but the table gives no reviewed reason for them"
    return None


def _copy(entry):
    return REVIEW / entry["copy"]


def _baseline_text():
    path = _copy(J.SCOPE_PREREG_EDITIONS[BASELINE])
    if not path.exists():
        pytest.skip("the 10판 frozen copy is not on this machine")
    return path.read_text(encoding="utf-8")


# -- the table itself: exactly the two editions, each with its copy (a new edition is a reviewed line here, not a silent addition) ------


def test_the_judge_accepts_exactly_the_10_and_11_editions_with_their_copies_and_pins():
    assert set(J.SCOPE_PREREG_EDITIONS) == {"10", "11"}
    assert J.SCOPE_PREREG_EDITIONS["10"] == {"sha16": "16cf8c6e0f43c061", "copy": "V1_SCOPE_VERDICT_PREREG_ko.v10_16cf8c6e.md",
                                             "rule_change_review": None, "added_sections": ()}
    eleven = J.SCOPE_PREREG_EDITIONS["11"]
    assert eleven["sha16"] == "620cd4183d505680" and eleven["copy"] == "V1_SCOPE_VERDICT_PREREG_ko.v11_620cd418.md"
    assert eleven["added_sections"] == ("3h", "3i")
    assert eleven["rule_change_review"] and "DECISIONS 2026-11-16 12:54:36" in eleven["rule_change_review"]


def test_the_attempt_1_verdict_pin_is_the_10_pin():
    assert J.SCOPE_PREREG_SHA256_16 == "16cf8c6e0f43c061"


# -- (i) the frozen copies hash to their pins (when they are here) ---------------------------------------------------


@pytest.mark.parametrize("edition", sorted(J.SCOPE_PREREG_EDITIONS))
def test_each_frozen_copy_hashes_to_its_pin_when_it_is_here(edition):
    entry = J.SCOPE_PREREG_EDITIONS[edition]
    path = _copy(entry)
    if not path.exists():
        pytest.skip(f"the {edition} frozen copy is not on this machine")
    assert hashlib.sha256(path.read_bytes()).hexdigest()[:16] == entry["sha16"], path.name


# -- (ii) the live file is an accepted edition (when it is here) -----------------------------------------------------


def test_the_live_scope_prereg_file_is_one_of_the_accepted_editions_when_it_is_here():
    if not LIVE.exists():
        pytest.skip("the live scope prereg is not on this machine")
    digest = hashlib.sha256(LIVE.read_bytes()).hexdigest()[:16]
    accepted = {entry["sha16"] for entry in J.SCOPE_PREREG_EDITIONS.values()}
    assert digest in accepted, f"the live scope prereg ({digest}) is not in the table: a new edition needs a reviewed line there"


# -- (iii) each edition's rule body is the 10판 rule body, outside its named sections ----------------------------------------------


@pytest.mark.parametrize("edition", sorted(J.SCOPE_PREREG_EDITIONS))
def test_each_edition_has_the_10_rule_body_or_its_named_sections_when_it_is_here(edition):
    entry = J.SCOPE_PREREG_EDITIONS[edition]
    path = _copy(entry)
    if not path.exists():
        pytest.skip(f"the {edition} frozen copy is not on this machine")
    assert edition_problem(path.read_text(encoding="utf-8"), entry, _baseline_text()) is None


def test_the_11_rule_body_is_the_10_rule_body_byte_for_byte_when_both_are_here():
    if not _copy(J.SCOPE_PREREG_EDITIONS["11"]).exists():
        pytest.skip("the 11판 frozen copy is not on this machine")
    base = _baseline_text()
    eleven = _copy(J.SCOPE_PREREG_EDITIONS["11"]).read_text(encoding="utf-8")
    ten_body = rule_body(base, J.SCOPE_PREREG_EDITIONS["10"]).encode("utf-8")
    assert rule_body(eleven, J.SCOPE_PREREG_EDITIONS["11"]).encode("utf-8") == ten_body
    assert "## 3h." in eleven and "## 3i." in eleven and "## 3h." not in rule_body(eleven, J.SCOPE_PREREG_EDITIONS["11"])


# -- the rule itself, on text (no copy needed) ---------------------------------------------------------------------------

BASE_TEXT = ("# 제목 줄 (10판)\n앞 판 설명.\n\n## 0. 규칙\n- ligament 0 mm 이하면 통과.\n- 중앙값을 쓴다.\n\n## 3g. 두 번째 절\n- 한 줄.\n\n"
             "## 4. 판정\n- 한 줄.\n")
TEN = {"sha16": "x", "copy": "x", "rule_change_review": None, "added_sections": ()}
ELEVEN = {"sha16": "x", "copy": "x", "rule_change_review": "검토: 3h · 3i를 더함", "added_sections": ("3h", "3i")}


def _eleven_text(extra=""):
    """The 11판 shape on the synthetic base: the second title line and the 3h and 3i sections between 3g and 4."""
    return ("# 새 제목 줄 (11판)\n10판의 첫 줄: # 제목 줄 (10판)\n앞 판 설명.\n\n## 0. 규칙\n- ligament 0 mm 이하면 통과.\n- 중앙값을 쓴다.\n\n"
            "## 3g. 두 번째 절\n- 한 줄.\n\n## 3h. 8g 두께\n- 주축 두께.\n\n## 3i. sim_blown\n- 결합 터짐.\n\n" + extra + "## 4. 판정\n- 한 줄.\n")


def test_the_quoted_title_line_and_the_first_line_are_not_part_of_the_rule_body():
    assert rule_body(_eleven_text(), ELEVEN) == rule_body(BASE_TEXT, TEN)
    assert edition_problem(_eleven_text(), ELEVEN, BASE_TEXT) is None


def test_a_section_added_without_a_name_is_refused_even_with_a_review():
    text = _eleven_text(extra="## 3j. 이름 없는 절\n- 더한 것.\n\n")
    assert edition_problem(text, ELEVEN, BASE_TEXT) is not None
    assert edition_problem(text, dict(ELEVEN, added_sections=("3h", "3i", "3j")), BASE_TEXT) is None  # named: then accepted


def test_a_changed_rule_line_is_refused_even_with_a_review_planted():
    mutant = _eleven_text().replace("ligament 0 mm", "ligament 0.5 mm", 1)
    assert mutant != _eleven_text()
    assert edition_problem(mutant, ELEVEN, BASE_TEXT) is not None
    assert edition_problem(mutant, dict(ELEVEN, rule_change_review="검토: 임계를 바꿈"), BASE_TEXT) is not None


def test_a_named_section_without_a_reviewed_reason_is_refused():
    assert edition_problem(_eleven_text(), dict(ELEVEN, rule_change_review=None), BASE_TEXT) is not None


def test_a_named_section_missing_from_the_copy_is_refused():
    text = _eleven_text().replace("## 3i. sim_blown", "## 3x. sim_blown")
    assert "not in the copy exactly once" in edition_problem(text, ELEVEN, BASE_TEXT)


def test_the_10_entry_is_accepted_for_the_10_text_and_refused_for_a_changed_one():
    assert edition_problem(BASE_TEXT, TEN, BASE_TEXT) is None
    assert edition_problem(BASE_TEXT.replace("ligament 0 mm", "ligament 0.5 mm", 1), TEN, BASE_TEXT) is not None


# -- the real 11판 copy: a changed rule line and an unnamed added section are refused (when the copy is here) -------------------


def test_a_changed_rule_line_in_the_11_copy_is_refused_planted():
    if not _copy(J.SCOPE_PREREG_EDITIONS["11"]).exists():
        pytest.skip("the 11판 frozen copy is not on this machine")
    base = _baseline_text()
    eleven = _copy(J.SCOPE_PREREG_EDITIONS["11"]).read_text(encoding="utf-8")
    needle = "ligament 0"
    assert eleven.count(needle) >= 1, "the ligament rule line is not in the 11판 copy"
    assert edition_problem(eleven, J.SCOPE_PREREG_EDITIONS["11"], base) is None
    mutant = eleven.replace(needle, "ligament 0.5", 1)
    assert mutant != eleven
    assert edition_problem(mutant, J.SCOPE_PREREG_EDITIONS["11"], base) is not None


def test_an_unnamed_section_added_to_the_11_copy_is_refused_planted():
    if not _copy(J.SCOPE_PREREG_EDITIONS["11"]).exists():
        pytest.skip("the 11판 frozen copy is not on this machine")
    base = _baseline_text()
    eleven = _copy(J.SCOPE_PREREG_EDITIONS["11"]).read_text(encoding="utf-8")
    mutant = eleven.replace("\n## 4. ", "\n## 3j. 이름 없는 절\n- 더한 것.\n\n## 4. ", 1)
    assert mutant != eleven
    assert edition_problem(mutant, J.SCOPE_PREREG_EDITIONS["11"], base) is not None
