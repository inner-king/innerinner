# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the wrist mount file loader and its pin (scripts/elrobot/twoarm/wrist_mount.py; coder 2, 2026-11-14; B6 and B7).

load_fixed_mounts reads a wrist_mounts.json. load_pinned_fixed_mounts reads it only when its sha256 is the pinned digest. The runner pins research
1's file (WRIST_MOUNT_PATH and WRIST_MOUNT_SHA256 in episode_tofu.py), so a changed or a missing file stops the episode.

Two layers. The first runs on any machine: a synthetic file in a temporary folder, its own hash as the pin, a changed byte, a missing file. The
second reads the runner's pin and the file it names, and it does not skip: when the file is missing it fails, because a skipped test would hide a
missing pin. The runner's constants are read from its syntax tree, since episode_tofu.py cannot be imported without its command line."""

import ast
import hashlib
import json
import sys
from pathlib import Path
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
import scrubbed_literals as SL  # noqa: E402

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import wrist_mount as wm  # noqa: E402


def _runner_pin():
    """The runner's WRIST_MOUNT_PATH and WRIST_MOUNT_SHA256 literals, read from its syntax tree."""
    out = {}
    for node in ast.parse((TWOARM / "episode_tofu.py").read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ("WRIST_MOUNT_PATH", "WRIST_MOUNT_SHA256"):
                out[node.targets[0].id] = SL.literal_eval(node.value)
    return out


def _entry(t, R):
    return {"T_G_cam": {"position_m": list(t), "rotation_matrix": [list(row) for row in R]}}


def _file(tmp_path, data, text=None):
    p = tmp_path / "wrist_mounts.json"
    p.write_text(json.dumps(data) if text is None else text, encoding="utf-8")
    return p


def _valid(tmp_path):
    eye = np.eye(3)
    return _file(tmp_path, {"left": _entry([0.5, 0.2, 0.3], eye), "right": _entry([-0.1, 0.0, 0.05], eye)})


def test_a_file_gives_each_mount_its_position_rotation_hash_and_path(tmp_path):
    eye = np.eye(3)
    p = _file(tmp_path, {"left": _entry([0.1, 0.2, 0.3], eye), "right": _entry([-0.1, 0.0, 0.05], eye)})
    m = wm.load_fixed_mounts(p)
    assert np.allclose(m["left"]["t_G_cam"], [0.1, 0.2, 0.3]) and np.allclose(m["right"]["t_G_cam"], [-0.1, 0.0, 0.05])
    assert np.allclose(m["left"]["R_G_cam"], eye) and np.allclose(m["right"]["R_G_cam"], eye)
    assert m["sha256"] == hashlib.sha256(p.read_bytes()).hexdigest() and m["path"] == str(p)
    for side in ("left", "right"):
        assert m[side]["clearance_m"] is None and m[side]["target_uv"] is None and m[side]["extra_uv"] is None


def test_a_file_without_a_right_mount_is_refused(tmp_path):
    p = _file(tmp_path, {"left": _entry([0.1, 0.2, 0.3], np.eye(3))})
    with pytest.raises(ValueError, match="right"):
        wm.load_fixed_mounts(p)


def test_a_rotation_that_is_not_a_rotation_is_refused(tmp_path):
    p = _file(tmp_path, {"left": _entry([0.1, 0.2, 0.3], 1.01 * np.eye(3)), "right": _entry([0.0, 0.0, 0.0], np.eye(3))})
    with pytest.raises(ValueError, match="not a rotation"):
        wm.load_fixed_mounts(p)


def test_a_position_that_is_not_three_finite_values_is_refused(tmp_path):
    bad_size = _file(tmp_path, {"left": _entry([0.1, 0.2], np.eye(3)), "right": _entry([0.0, 0.0, 0.0], np.eye(3))})
    with pytest.raises(ValueError, match="finite"):
        wm.load_fixed_mounts(bad_size)
    nan = _file(tmp_path, {"left": _entry([0.1, float("nan"), 0.3], np.eye(3)), "right": _entry([0.0, 0.0, 0.0], np.eye(3))})
    with pytest.raises(ValueError, match="finite"):
        wm.load_fixed_mounts(nan)


def test_a_file_that_is_not_json_is_refused(tmp_path):
    p = _file(tmp_path, None, text="{not json")
    with pytest.raises(ValueError, match="not a JSON file"):
        wm.load_fixed_mounts(p)


# --- the pin, on any machine: a synthetic file, its own hash as the pin ---------------------------------------------------------


def test_a_pinned_load_gives_the_mounts_when_the_file_is_the_pinned_one(tmp_path):
    p = _valid(tmp_path)
    pin = hashlib.sha256(p.read_bytes()).hexdigest()
    m = wm.load_pinned_fixed_mounts(p, pin)
    assert m["sha256"] == pin and np.allclose(m["left"]["t_G_cam"], [0.5, 0.2, 0.3])


def test_the_pin_is_compared_in_lower_case(tmp_path):
    p = _valid(tmp_path)
    pin = hashlib.sha256(p.read_bytes()).hexdigest()
    assert wm.load_pinned_fixed_mounts(p, pin.upper())["sha256"] == pin


def test_a_file_changed_by_one_byte_is_refused_against_the_pin(tmp_path):
    p = _valid(tmp_path)
    raw = p.read_bytes()
    pin = hashlib.sha256(raw).hexdigest()
    at = raw.index(b"0.5") + 2  # the 5 of 0.5
    p.write_bytes(raw[:at] + b"6" + raw[at + 1:])  # still valid JSON: one byte differs, so the hash does too
    assert len(p.read_bytes()) == len(raw) and p.read_bytes() != raw
    with pytest.raises(ValueError, match="is not the pinned"):
        wm.load_pinned_fixed_mounts(p, pin)


def test_a_missing_file_is_refused_against_the_pin(tmp_path):
    with pytest.raises(OSError):
        wm.load_pinned_fixed_mounts(tmp_path / "absent" / "wrist_mounts.json", "0" * 64)


def test_a_pin_that_is_not_a_sha256_is_refused_before_the_file_is_read(tmp_path):
    p = _valid(tmp_path)
    for bad in ("", "abc", "g" * 64, "0" * 63):
        with pytest.raises(ValueError, match="is not a sha256"):
            wm.load_pinned_fixed_mounts(p, bad)


def test_a_pin_that_differs_only_in_its_last_digit_is_refused(tmp_path):
    p = _valid(tmp_path)
    pin = hashlib.sha256(p.read_bytes()).hexdigest()
    wrong = pin[:-1] + ("0" if pin[-1] != "0" else "1")  # the same 63 digits, another last one
    assert wrong != pin
    with pytest.raises(ValueError, match="is not the pinned"):
        wm.load_pinned_fixed_mounts(p, wrong)


# --- the pin, against the real file: never skipped ----------------------------------------------------------------------------


def test_the_runner_pins_a_file_that_exists_and_whose_hash_is_the_pin():
    pin = _runner_pin()
    assert set(pin) == {"WRIST_MOUNT_PATH", "WRIST_MOUNT_SHA256"}  # the runner names each constant once
    path = Path(pin["WRIST_MOUNT_PATH"])
    assert path.exists(), f"the pinned mount file is missing: {path} (this test fails rather than skips)"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == pin["WRIST_MOUNT_SHA256"]


def test_the_mounts_the_pin_loads_are_the_values_the_pinned_file_states():
    pin = _runner_pin()
    path = Path(pin["WRIST_MOUNT_PATH"])
    m = wm.load_pinned_fixed_mounts(path, pin["WRIST_MOUNT_SHA256"])
    recorded = json.loads(path.read_text(encoding="utf-8"))
    for side in ("left", "right"):
        assert np.array_equal(m[side]["t_G_cam"], np.array(recorded[side]["T_G_cam"]["position_m"], dtype=float)), side
        assert np.array_equal(m[side]["R_G_cam"], np.array(recorded[side]["T_G_cam"]["rotation_matrix"], dtype=float)), side
