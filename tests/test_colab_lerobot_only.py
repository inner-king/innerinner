# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""The Colab training machine's installer, scripts/cutting/policy/colab/lerobot_only.sh, is pinned: a named miniforge release whose sha256 is
checked before it runs, no `latest`, no unpinned pip upgrade. Static checks only: nothing is downloaded or run (an install from the
internet is the user's to approve)."""

import hashlib, os
import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "cutting" / "policy" / "colab" / "lerobot_only.sh"
ORIGINAL = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/research3_tofu_policy/colab/lerobot_only.sh'))
R2_COPY = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/onearm_dice_policy/train_prep_research2/colab/lerobot_only_r2.sh'))
ORIGINAL_MD5, R2_MD5 = "e655afc03c9f0702641e6f6289e6deb1", "e96662502ef00da8e65f4274d764c9ba"
PIN = "26.9.4-2"
SHA = "bbaf16b3897da24c4be50315934ba74848f617b4495982841d6a0a60e0edbbdf"


def _code():
    """The script without its comment lines."""
    return "\n".join(line for line in SCRIPT.read_text().splitlines() if not line.lstrip().startswith("#"))


def test_the_script_parses():
    subprocess.run(["bash", "-n", str(SCRIPT)], check=True)


def test_nothing_in_the_script_takes_the_latest_version():
    assert "latest" not in SCRIPT.read_text().lower().replace("the original took `latest`", ""), "the one mention is the header's"
    assert "latest" not in _code().lower()


def test_the_installer_is_a_named_release_with_its_sha256():
    code = _code()
    (url,) = re.findall(r"^MF=(\S+)$", code, re.M)
    assert url == f"https://github.com/conda-forge/miniforge/releases/download/{PIN}/Miniforge3-{PIN}-Linux-x86_64.sh"
    (sha,) = re.findall(r"^MF_SHA=([0-9a-f]{64})$", code, re.M)
    assert sha == SHA
    assert re.search(r"\| sha256sum -c -", code), "a sha256 line"


def test_the_checksum_is_checked_before_the_installer_runs_and_a_failure_ends_the_script():
    (line,) = [ln for ln in _code().splitlines() if "bash /content/mf.sh" in ln]
    assert line.index("curl") < line.index("sha256sum -c") < line.index("bash /content/mf.sh"), "download, check, then run"
    assert line.count("&&") == 2 and "|| {" in line and "exit 97" in line, "each step needs the one before; a failure ends the script"
    assert "$MF_SHA" in line and "/content/mf.sh" in line


def test_no_pip_upgrade_and_every_package_is_pinned():
    code = _code()
    assert "--upgrade" not in code and "-U " not in code
    installs = [ln for ln in code.splitlines() if "pip install" in ln]
    assert installs, "the premise"
    for ln in installs:
        assert all("==" in word for word in re.findall(r'"([^"]+)"', ln)), ln
    assert "python=3.12" in code and 'ffmpeg=7.1' in code, "the conda pins stay"


def test_the_header_names_both_sources_with_their_md5():
    head = "\n".join(SCRIPT.read_text().splitlines()[:9])
    assert "research3_tofu_policy/colab/lerobot_only.sh" in head and ORIGINAL_MD5 in head
    assert "lerobot_only_r2.sh" in head and R2_MD5 in head


@pytest.mark.skipif(not (ORIGINAL.is_file() and R2_COPY.is_file()), reason="the two source files are not on this machine")
def test_the_sources_are_the_ones_named_and_the_script_installs_what_research_2s_copy_does():
    assert hashlib.md5(ORIGINAL.read_bytes()).hexdigest() == ORIGINAL_MD5 and hashlib.md5(R2_COPY.read_bytes()).hexdigest() == R2_MD5
    r2_code = "\n".join(ln for ln in R2_COPY.read_text().splitlines() if not ln.lstrip().startswith("#"))
    assert _code() == r2_code, "S1 and the full training install the same thing"
    original = "\n".join(ln for ln in ORIGINAL.read_text().splitlines() if not ln.lstrip().startswith("#"))
    for ln in original.splitlines():
        if "latest" in ln or "--upgrade pip" in ln or ln.startswith('echo "LEROBOT-DONE'):
            continue
        assert ln in _code(), f"a line of the original is kept: {ln}"
