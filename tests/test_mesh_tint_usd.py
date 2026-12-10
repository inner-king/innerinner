# SPDX-License-Identifier: Apache-2.0
"""The 5c mesh's tint on the scene's real mesh_background_0.usd, through pxr under the editor env (simfoundry-editor, which has pxr).

The USD is opened read-only and never saved (its md5 is the same before and after). The surfaces are found, the texture reader's file is
replaced in memory by the tinted PNG, the tinted pixels equal the original times the tint, and the reader shows the tinted file.
Skipped where the scene or the editor env is not on this machine.
"""

import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
USD = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/research3_tofu_policy/scenes/lidar_kitchen_full_lidar/s14_og/background/mesh_background_0.usd'))
EDITOR_PY = Path((os.environ.get("SIMFOUNDRY_CONDA_ENVS", os.path.expanduser("~/miniforge3/envs")) + '/simfoundry-editor/bin/python'))


@pytest.mark.skipif(not (USD.is_file() and EDITOR_PY.is_file()), reason="the scene's mesh USD or the editor env is not on this machine")
def test_the_real_mesh_is_tinted_through_its_texture_reader_and_the_usd_is_not_changed(tmp_path):
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    done = subprocess.run([str(EDITOR_PY), str(ROOT / "tests" / "mesh_tint_usd_check.py"), str(USD), str(tmp_path), "1.0", "0.9", "0.8"],
                          capture_output=True, text=True, env=env, timeout=110)
    assert done.returncode == 0, done.stderr[-2000:]
    out = json.loads(done.stdout.strip().splitlines()[-1])
    assert out["surfaces"] == [{"surface": "/mesh_background/material/surface", "texture": "/mesh_background/material/basecolor",
                                "constant": None}]
    entry = out["record"][0]
    assert entry["mode"] == "texture" and entry["source"].endswith("textures/mesh_background_0_basecolor.png")
    assert Path(entry["source"]).is_file() and Path(entry["tinted_png"]).is_file()
    assert out["tint_pixels_equal"] is True, "the tinted texture is not the original times the tint"
    assert out["usd_md5_before"] == out["usd_md5_after"], "the USD was changed: the tint must stay in memory"
    assert out["shown_file"] == entry["tinted_png"]
    assert entry["md5"] and len(entry["md5"]) == 32
