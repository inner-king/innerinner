# SPDX-License-Identifier: Apache-2.0
"""The "runner" record of setup.json (scripts/cutting/run_record.py): the commit, the dirty flag and the generator's sha256.

Each case runs in its own temporary git repository (identity given on the command line, so no global config is needed). The record is
null, with no dirty key, when the folder is not a repository.
"""

import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts" / "cutting")]

import run_record as RR  # noqa: E402


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args], check=True,
                   capture_output=True, text=True)


def _repo(tmp_path):
    repo = tmp_path / "tree"
    repo.mkdir()
    _git(repo, "init", "-q")
    gen = repo / "gen.py"
    gen.write_text("print('generator')\n", encoding="utf-8")
    _git(repo, "add", "gen.py")
    _git(repo, "commit", "-q", "-m", "first")
    return repo, gen


def test_a_clean_tree_gives_its_commit_and_dirty_false(tmp_path):
    repo, gen = _repo(tmp_path)
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    rec = RR.runner_record(gen)
    assert rec["commit"] == head and len(head) == 40
    assert rec["dirty"] is False
    assert rec["generator_sha256"] == hashlib.sha256(gen.read_bytes()).hexdigest()


def test_a_changed_tracked_file_is_dirty_but_an_untracked_file_is_not(tmp_path):
    repo, gen = _repo(tmp_path)
    (repo / "scratch.txt").write_text("untracked\n", encoding="utf-8")
    assert RR.runner_record(gen)["dirty"] is False, "an untracked file is not a change of the code"
    gen.write_text("print('changed')\n", encoding="utf-8")
    rec = RR.runner_record(gen)
    assert rec["dirty"] is True
    assert rec["generator_sha256"] == hashlib.sha256(gen.read_bytes()).hexdigest(), "the sha is of the file as it is now"


def test_a_folder_outside_any_repository_gives_a_null_commit_and_no_dirty_key(tmp_path):
    gen = tmp_path / "gen.py"
    gen.write_text("print('no git here')\n", encoding="utf-8")
    rec = RR.runner_record(gen, repo=tmp_path)
    assert rec["commit"] is None
    assert "dirty" not in rec
    assert rec["generator_sha256"] == hashlib.sha256(gen.read_bytes()).hexdigest()
