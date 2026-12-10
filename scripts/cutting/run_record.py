# SPDX-License-Identifier: Apache-2.0
"""The generator's record of the code it ran, for setup.json's "runner" key: the git HEAD of its tree, whether the tracked files differ
from that commit, and the sha256 of the generator file itself.

A run is judged by the code that made it (D3), so this is written at the start of every run. Without git, or when git fails, the commit
is null and there is no "dirty" key: the judgement then has no data, and nothing else is written in its place. Untracked files do not
count as dirty; the run's own outputs live in untracked folders.
"""

import hashlib
import subprocess
from pathlib import Path

GIT_TIMEOUT_S = 30


def file_sha256(path):
    """The sha256 of the file's bytes, as hex."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _git(repo, *args):
    done = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=GIT_TIMEOUT_S)
    if done.returncode != 0:
        raise RuntimeError(done.stderr.strip() or f"git {' '.join(args)} failed")
    return done.stdout


def runner_record(generator_path, repo=None):
    """The "runner" record of a run: ``{"commit", "generator_sha256"}`` and, when the commit is known, ``"dirty"``.

    ``repo`` is the tree the code ran from (default: the generator's own folder). A missing git, a folder outside any repository, or a git
    error gives ``commit: None``.
    """
    generator_path = Path(generator_path)
    repo = Path(repo) if repo is not None else generator_path.parent
    record = {"commit": None, "generator_sha256": file_sha256(generator_path)}
    try:
        commit = _git(repo, "rev-parse", "HEAD").strip()
        if len(commit) != 40:
            raise RuntimeError(f"not a full commit id: {commit!r}")
        dirty = bool(_git(repo, "status", "--porcelain", "--untracked-files=no").strip())
    except (RuntimeError, OSError, subprocess.TimeoutExpired):
        return record
    record["commit"] = commit
    record["dirty"] = dirty
    return record
