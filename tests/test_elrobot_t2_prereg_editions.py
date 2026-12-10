# SPDX-License-Identifier: Apache-2.0
"""The force prereg's accepted editions (V1_JUDGE_PREREG_ko.md, outside the repository) and their frozen copies.

The judge accepts the editions in t2_v1_judge.PREREG_EDITIONS. Each is checked here when its file is on this machine (the prereg lives in the
review folder, so the checks skip where it is not):

  (i)   each frozen copy hashes to its pin (the first 16 hex digits of its sha256);
  (ii)  the live file is one of the accepted editions;
  (iii) an edition's rule body is the 4.3 body byte for byte. The rule body is the text after the title line, without the lines that quote
        the 4.3 title (4.4 quotes it on its own line) and without every pin section: a section whose heading is "## 2c." or "## 2c-N." (the
        pin sections, one per attempt, so 2c-2, 2c-3 ...) and that runs to the next "## " heading. A rule line that changes is refused unless
        the table gives a reviewed reason in rule_change_review: a table line alone is not enough.
"""

import hashlib, os
import re
import sys
from pathlib import Path

import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import t2_v1_judge as J  # noqa: E402

REVIEW = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/review_codelead_1114'))
LIVE = REVIEW / "V1_JUDGE_PREREG_ko.md"
BASELINE = "4.3"
#: The line 4.4 quotes the 4.3 title with (its own first line is its title).
QUOTED_TITLE = "4.3판의 첫 줄:"
#: A pin section: "## 2c." or "## 2c-N." (N = 2, 3, ...). Nothing else is a pin section.
PIN_SECTION = re.compile(r"^## 2c(-\d+)?\.")


def rule_body(text):
    """The rule body of an edition: the lines after the title line, without the quoted 4.3 title and without the pin sections."""
    lines = text.splitlines(keepends=True)[1:]  # the title line
    lines = [line for line in lines if not line.startswith(QUOTED_TITLE)]
    out, skipping = [], False
    for line in lines:
        if line.startswith("## "):
            skipping = bool(PIN_SECTION.match(line))
        if not skipping:
            out.append(line)
    return "".join(out)


def edition_problem(text, entry, baseline_text):
    """None when the edition's rule body is the baseline's, or its entry gives a reviewed reason for a changed rule; else why it is refused."""
    if rule_body(text).encode("utf-8") == rule_body(baseline_text).encode("utf-8"):
        return None
    if entry.get("rule_change_review"):
        return None
    return "its rule lines differ from the 4.3 rule and the table gives no reviewed reason for that"


def _copy(entry):
    return REVIEW / entry["copy"]


def _baseline_text():
    path = _copy(J.PREREG_EDITIONS[BASELINE])
    if not path.exists():
        pytest.skip("the 4.3 frozen copy is not on this machine")
    return path.read_text(encoding="utf-8")


# -- the table itself: exactly the two editions, each with its copy (a new edition is a reviewed line here, not a silent addition) ------


def test_the_judge_accepts_exactly_the_4_3_and_4_4_editions_with_their_copies_and_pins():
    assert set(J.PREREG_EDITIONS) == {"4.3", "4.4"}
    assert J.PREREG_EDITIONS["4.3"] == {"sha16": "415190d0f88a3797", "copy": "V1_JUDGE_PREREG_ko.v4.3final_415190d0.md",
                                       "rule_change_review": None}
    assert J.PREREG_EDITIONS["4.4"] == {"sha16": "16c19f24c669caeb", "copy": "V1_JUDGE_PREREG_ko.v4.4_16c19f24.md",
                                       "rule_change_review": None}


def test_the_attempt_1_verdict_pin_is_the_4_3_pin():
    assert J.PREREG_SHA256_16 == "415190d0f88a3797"


# -- (i) the frozen copies hash to their pins (when they are here) ---------------------------------------------------


@pytest.mark.parametrize("edition", sorted(J.PREREG_EDITIONS))
def test_each_frozen_copy_hashes_to_its_pin_when_it_is_here(edition):
    entry = J.PREREG_EDITIONS[edition]
    path = _copy(entry)
    if not path.exists():
        pytest.skip(f"the {edition} frozen copy is not on this machine")
    assert hashlib.sha256(path.read_bytes()).hexdigest()[:16] == entry["sha16"], path.name


# -- (ii) the live file is an accepted edition (when it is here) -----------------------------------------------------


def test_the_live_prereg_file_is_one_of_the_accepted_editions_when_it_is_here():
    if not LIVE.exists():
        pytest.skip("the live force prereg is not on this machine")
    digest = hashlib.sha256(LIVE.read_bytes()).hexdigest()[:16]
    accepted = {entry["sha16"] for entry in J.PREREG_EDITIONS.values()}
    assert digest in accepted, f"the live prereg ({digest}) is not in the table: a new edition needs a reviewed line there"


# -- (iii) the rule body of each edition is the 4.3 rule body, or has a reviewed reason ------------------------------------


@pytest.mark.parametrize("edition", sorted(J.PREREG_EDITIONS))
def test_each_edition_has_the_4_3_rule_body_or_a_reviewed_reason_when_it_is_here(edition):
    entry = J.PREREG_EDITIONS[edition]
    path = _copy(entry)
    if not path.exists():
        pytest.skip(f"the {edition} frozen copy is not on this machine")
    assert edition_problem(path.read_text(encoding="utf-8"), entry, _baseline_text()) is None


def test_the_4_4_rule_body_is_the_4_3_rule_body_byte_for_byte_when_both_are_here():
    if not _copy(J.PREREG_EDITIONS["4.4"]).exists():
        pytest.skip("the 4.4 frozen copy is not on this machine")
    base = _baseline_text()
    four_four = _copy(J.PREREG_EDITIONS["4.4"]).read_text(encoding="utf-8")
    assert rule_body(four_four).encode("utf-8") == rule_body(base).encode("utf-8")
    assert rule_body(four_four) != four_four  # the check removes the title, the quoted title and the 2c section


# -- the pin-section pattern and the rule (no copy needed) --------------------------------------------------------------


@pytest.mark.parametrize("heading", ["## 2c. 고정한 기준", "## 2c-2. 시도 2", "## 2c-13. 시도 13"])
def test_the_pin_section_pattern_matches_2c_and_its_numbered_successors(heading):
    assert PIN_SECTION.match(heading)


@pytest.mark.parametrize("heading", ["## 2d. 다른 절", "## 2c 나", "## 2", "### 2c. 소제목", "## 12c. 번호", "## 2c-x. 틀린 번호"])
def test_the_pin_section_pattern_does_not_match_other_headings(heading):
    assert not PIN_SECTION.match(heading)


BASE_TEXT = ("# 제목 줄 (4.3판)\n앞 판 설명.\n\n## 0. 규칙\n- 띠 0.5×–2.0× 안이면 통과.\n- 중앙값을 쓴다.\n\n## 3. 판정\n- 한 줄.\n")


def test_an_added_pin_section_and_the_title_lines_do_not_change_the_rule_body():
    fake = "# 새 제목 줄\n4.3판의 첫 줄: # 제목 줄 (4.3판)\n앞 판 설명.\n\n## 0. 규칙\n- 띠 0.5×–2.0× 안이면 통과.\n- 중앙값을 쓴다.\n\n" \
           "## 2c. 고정한 기준\n- 시도 1.\n\n## 2c-2. 고정한 기준: 시도 2\n- 시도 2.\n\n## 3. 판정\n- 한 줄.\n"
    assert rule_body(fake) == rule_body(BASE_TEXT)
    assert edition_problem(fake, {"rule_change_review": None}, BASE_TEXT) is None


def test_a_changed_threshold_in_the_rule_body_is_refused_planted():
    """Planted: the same text with the band's upper end changed from 2.0 to 2.2 (a rule line): refused unless a reviewed reason is given."""
    mutant = BASE_TEXT.replace("0.5×–2.0×", "0.5×–2.2×", 1)
    assert mutant != BASE_TEXT
    problem = edition_problem(mutant, {"rule_change_review": None}, BASE_TEXT)
    assert problem is not None and "reviewed reason" in problem
    assert edition_problem(mutant, {"rule_change_review": "검토 2026-11-16: 띠 상한을 2.2로 바꿈 (코디네이터 결정)"}, BASE_TEXT) is None


def test_a_changed_threshold_in_the_4_4_copy_is_refused_planted():
    """Planted from the real 4.4 copy: its band's upper end (the rule line 0.5×–2.0×) changed to 2.2. The unchanged copy is accepted; the
    copy with the threshold changed is refused (no reviewed reason in the table)."""
    if not _copy(J.PREREG_EDITIONS["4.4"]).exists():
        pytest.skip("the 4.4 frozen copy is not on this machine")
    base = _baseline_text()
    four_four = _copy(J.PREREG_EDITIONS["4.4"]).read_text(encoding="utf-8")
    needle = "띠 0.5×–2.0×"
    assert four_four.count(needle) >= 1, "the band line is not in the 4.4 copy"
    mutant = four_four.replace(needle, "띠 0.5×–2.2×", 1)
    assert mutant != four_four
    assert edition_problem(four_four, {"rule_change_review": None}, base) is None
    problem = edition_problem(mutant, {"rule_change_review": None}, base)
    assert problem is not None and "reviewed reason" in problem
