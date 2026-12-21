#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""The Diffusion Policy candidate's dataset copy (teammate, 12-10; POLICY_ALT_DP_SMOLVLA_r1 rider): dice_to_lerobot.py of the given worktree, run with the
SAME arguments as ds_main's conversion, but every episode npz is read through a proxy whose top images pass dp224_resize_r1.resize_top_stack (the wrist
and every other array untouched). The converter is not edited: its module-level np.load is replaced by the proxy loader for this process only.
usage: dp224_convert_r1.py <worktree> <dice_to_lerobot.py arguments...>   (--root must name a NEW folder outside the main RB, e.g. ds_main_dp224)"""
import importlib.util
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dp224_resize_r1 as R  # noqa: E402

wt = Path(sys.argv[1]).resolve()
sys.path[:0] = [str(wt / "scripts" / "cutting" / "policy"), str(wt / "scripts" / "cutting"), str(wt)]
spec = importlib.util.spec_from_file_location("dice_to_lerobot", wt / "scripts" / "cutting" / "policy" / "dice_to_lerobot.py")
D2L = importlib.util.module_from_spec(spec)
spec.loader.exec_module(D2L)
TOP = D2L.C.IMAGE_PREFIX + "top"
_real_load = np.load


class _Npz:
    def __init__(self, z):
        self._z, self._cache = z, {}

    def __getitem__(self, k):
        if k == TOP:
            if k not in self._cache:
                self._cache[k] = R.resize_top_stack(self._z[k])
            return self._cache[k]
        return self._z[k]

    def __contains__(self, k):
        return k in self._z.files

    @property
    def files(self):
        return self._z.files

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self._z.close()

    def close(self):
        self._z.close()


def _load(path, *a, **kw):
    z = _real_load(path, *a, **kw)
    return _Npz(z) if hasattr(z, "files") else z


class _NpProxy:
    def __getattr__(self, name):
        return _load if name == "load" else getattr(np, name)


D2L.np = _NpProxy()
_real_episode_images = D2L.C.episode_images


def _episode_images(paths, requested=None):  # the dataset's declared top size is the resized one (the header read gives 224 x 304)
    names, sizes = _real_episode_images(paths, requested)
    if "top" in sizes:
        sizes = dict(sizes, top=R.TOP_HW)
    return names, sizes


D2L.C.episode_images = _episode_images
argv = sys.argv[2:]
if "--root" not in argv or "ds_main_dp224" not in argv[argv.index("--root") + 1]:
    sys.exit("refused: --root must be a ds_main_dp224 folder (a new copy), never the main dataset")
sys.exit(D2L.main(argv))
