# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the T1 copy of the runner (scripts/elrobot/twoarm/episode_tofu.py, coder 2, 2026-11-14; review C0, the 두부 전용 rows
and C-camera).

The copy differs from episode_1b.py only in the rows its header table names:
  row 1: the header block (the base commit); row 2: the json identity lines (meta["runner"], meta["runner_sha256"]);
  두부 전용 rows: "#   두부 전용 <name> | <line>" gives a line of episode_1b.py that the copy replaces (written exactly), and "(none)"
  for a block that only adds lines. The copy's replacements and additions sit between "# --- 두부 전용 begin: <name> ---" and
  "# --- 두부 전용 end: <name> ---" markers.
The drift test takes the header, the identity lines and the blocks out of the copy, takes the listed lines out of episode_1b.py, and
requires equality. A change to episode_1b.py that is not carried into the copy fails it, on purpose.
Also: the wrist-mount records of a batch of episodes agree: a synthetic batch of twenty always runs; a real batch runs when TOFU_EPISODE_BATCH
names a folder of episode.json. The wrist file's pin is tested in test_elrobot_wrist_mount_file.py."""

import ast
import hashlib
import json
import os
from pathlib import Path
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
import scrubbed_literals as SL  # noqa: E402

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
BASE_COMMIT = "9de3eb6"
HEADER_START = "# --- T1 copy header"
HEADER_END = "# --- end of the T1 copy header ---"
ROW_PREFIX = "#   두부 전용 "
BLOCK_BEGIN = "# --- 두부 전용 begin: "
BLOCK_END = "# --- 두부 전용 end: "
NONE = "(none)"
IDENTITY_LINES = ('    meta["runner"] = Path(__file__).name  # the copy\'s own identity (T1 copy header, row 2)',
                  '    meta["runner_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()')


def _table(copy):
    """{name: [exact 1b lines, or NONE]} from the 두부 전용 rows of the header table."""
    rows = {}
    for line in copy:
        if line.startswith(ROW_PREFIX) and " | " in line:
            name, text = line[len(ROW_PREFIX):].split(" | ", 1)
            rows.setdefault(name.strip(), []).append(text)
    return rows


def _block_names(copy):
    return [line.strip()[len(BLOCK_BEGIN):].rstrip(" -") for line in copy if line.strip().startswith(BLOCK_BEGIN)]


def _without_table_rows(copy):
    """The copy's lines with the header block, the identity lines and the 두부 전용 blocks taken out."""
    out, in_header, in_block = [], False, False
    for line in copy:
        if line.startswith(HEADER_START):
            in_header = True
        if in_header:
            if line.startswith(HEADER_END):
                in_header = False
            continue
        if line.strip().startswith(BLOCK_BEGIN):
            in_block = True
        if in_block:
            if line.strip().startswith(BLOCK_END):
                in_block = False
            continue
        if line in IDENTITY_LINES:
            continue
        out.append(line)
    return out


def _runner_and_copy():
    one_b = (TWOARM / "episode_1b.py").read_text(encoding="utf-8").splitlines()
    copy = (TWOARM / "episode_tofu.py").read_text(encoding="utf-8").splitlines()
    return one_b, copy


def test_the_copy_differs_from_episode_1b_only_in_the_table_rows():
    one_b, copy = _runner_and_copy()
    listed = [text for texts in _table(copy).values() for text in texts if text != NONE]
    for text in listed:
        # a listed line may occur more than once in episode_1b.py: the R1 and R2 DART loops share one exec line, and the copy replaces both
        # loops. The comparison below takes out every occurrence, so a row replaces all of them; a line that is not there still fails.
        assert one_b.count(text) >= 1, f"the listed runner line must occur in episode_1b.py: {text!r}"
    one_b_without_listed = [line for line in one_b if line not in listed]
    assert _without_table_rows(copy) == one_b_without_listed


def test_the_header_names_the_base_commit_and_the_markers_and_rows_agree():
    _, copy = _runner_and_copy()
    header = [line for line in copy if line.startswith("#")][:14]
    assert any(BASE_COMMIT in line for line in header)
    assert sum(line.startswith(HEADER_START) for line in copy) == 1
    for identity in IDENTITY_LINES:
        assert copy.count(identity) == 1
    names = _block_names(copy)
    assert sorted(names) == sorted(set(names))
    assert sum(line.strip().startswith(BLOCK_END) for line in copy) == len(names)
    assert set(names) == set(_table(copy).keys())


def _pin():
    """The runner's WRIST_MOUNT_PATH and WRIST_MOUNT_SHA256 literals, read from its syntax tree (the runner is not imported)."""
    out = {}
    for node in ast.parse((TWOARM / "episode_tofu.py").read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ("WRIST_MOUNT_PATH", "WRIST_MOUNT_SHA256"):
                out[node.targets[0].id] = SL.literal_eval(node.value)
    return out


PIN = _pin()


LAYOUT_OF_MOUNTS = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu/layout/layout_tofu.json'))


def test_the_wrist_mounts_file_names_the_layout_on_disk():
    """The mounts file says which layout it was chosen and rebased on; it must be the layout the runner reads from disk. Not skipped when a file
    is missing: a missing file fails here, as the pin test in test_elrobot_wrist_mount_file.py does."""
    mounts = json.loads(Path(PIN["WRIST_MOUNT_PATH"]).read_text(encoding="utf-8"))
    assert mounts["layout"]["sha256"] == hashlib.sha256(LAYOUT_OF_MOUNTS.read_bytes()).hexdigest()


def mount_record(episode_json):
    """The wrist-mount record of one episode: the file hash, both mounts, and the apertures read at the run."""
    return json.loads(Path(episode_json).read_text(encoding="utf-8"))["wrist_mounts"]


def same_mounts(records):
    return all(r == records[0] for r in records[1:])


def _record(left_x=0.05745):
    return {"source": PIN["WRIST_MOUNT_PATH"], "sha256": PIN["WRIST_MOUNT_SHA256"],
            "left_T_G_cam": {"position_m": [left_x, 0.09951, -0.09642], "rotation_matrix": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]},
            "right_T_G_cam": {"position_m": [0.14095, 0.0, -0.05130], "rotation_matrix": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]},
            "horizontal_aperture_mm_read": {"wrist_left": 20.9950008392334, "wrist_right": 20.9950008392334}, "focal_length_mm": 24.0}


def test_twenty_episodes_with_the_same_mounts_agree(tmp_path):
    records = []
    for i in range(20):
        p = tmp_path / f"s{i}" / "episode.json"
        p.parent.mkdir()
        p.write_text(json.dumps({"wrist_mounts": _record()}), encoding="utf-8")
        records.append(mount_record(p))
    assert len(records) == 20 and same_mounts(records)


def test_one_episode_with_another_mount_makes_the_batch_disagree(tmp_path):
    records = []
    for i in range(20):
        p = tmp_path / f"s{i}" / "episode.json"
        p.parent.mkdir()
        p.write_text(json.dumps({"wrist_mounts": _record(0.05746 if i == 7 else 0.05745)}), encoding="utf-8")
        records.append(mount_record(p))
    assert not same_mounts(records)


@pytest.mark.skipif(not os.environ.get("TOFU_EPISODE_BATCH"), reason="set TOFU_EPISODE_BATCH to a folder of episode.json files")
def test_the_real_batch_has_the_same_wrist_mounts():
    paths = sorted(Path(os.environ["TOFU_EPISODE_BATCH"]).rglob("episode.json"))
    assert paths, "no episode.json under TOFU_EPISODE_BATCH"
    assert same_mounts([mount_record(p) for p in paths])


LAYOUT_FILE = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu/layout/layout_tofu.json'))


@pytest.mark.skipif(not LAYOUT_FILE.exists(), reason="research 1's layout_tofu.json is not on this machine")
def test_the_batch_reading_path_derives_the_spec_and_gives_the_reference_slice_poses():
    # the copy's batch reading (C1): load_layout, from_layout, check_derived, then the poses of the reference slice
    import sys

    sys.path.insert(0, str(TWOARM))
    import tofu_layout  # noqa: E402
    import tofu_spec  # noqa: E402

    lay, sha = tofu_layout.load_layout(LAYOUT_FILE)
    spec = tofu_spec.from_layout(lay, sha)
    assert tofu_spec.check_derived(spec) == []
    assert spec["layout_sha256"] == sha and len(sha) == 64
    poses = {step: q for step, t, q in tofu_layout.right_pose_list(lay) if t == 26}
    assert set(poses) == {"h60", "h30", "h0", "h30_up", "h60_up"}
    assert all(q.shape == (7,) for q in poses.values())
    copy_text = (TWOARM / "episode_tofu.py").read_text(encoding="utf-8")
    assert "tofu_layout.load_layout(LAYOUT)" in copy_text  # the thickness is continuous now: no whole-millimetre constant is read


def test_the_copy_code_has_no_cylinder_stand_in_names():
    # C3: the stand-in is the 두부 상자; the copy's code (below its header) names no cucumber and no CUC_ constant
    copy = (TWOARM / "episode_tofu.py").read_text(encoding="utf-8").splitlines()
    end = next(i for i, line in enumerate(copy) if line.startswith(HEADER_END))
    code = [line for line in copy[end + 1:] if not line.lstrip().startswith("#")]
    assert not any("CUC_" in line for line in code)
    assert not any('"cucumber"' in line for line in code)


@pytest.mark.skipif(not LAYOUT_FILE.exists(), reason="research 1's layout_tofu.json is not on this machine")
def test_the_box_pose_from_the_layout_sits_on_the_board_with_the_asset_turned_plus_90_degrees():
    # C3: the box's world pose the copy builds from tofu_layout.tofu_pose and asset_size_m, checked against the file and the board
    import re
    import sys

    import numpy as np

    sys.path.insert(0, str(TWOARM))
    import tofu_layout  # noqa: E402
    import tofu_spec  # noqa: E402

    lay, sha = tofu_layout.load_layout(LAYOUT_FILE)
    pose = tofu_layout.tofu_pose(lay)
    assert np.allclose(pose["centre_m"], [0.025, 0.14816, -0.045])
    assert np.allclose(pose["asset_quat_xyzw"], [0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4)])
    size_x, size_y, size_z = tofu_layout.asset_size_m(lay)
    assert (size_x, size_y, size_z) == pytest.approx((0.096315, 0.091836, 0.03))
    board_top = float(re.search(r"^BOARD_TOP_Z = (-?[0-9.]+)", (TWOARM / "episode_tofu.py").read_text(encoding="utf-8"), re.M).group(1))
    assert pose["centre_m"][2] - size_z / 2 == pytest.approx(board_top)
    assert tofu_spec.from_layout(lay, sha)["mass_kg"] == pytest.approx(0.2812768961665223)


def test_the_header_table_is_what_the_table_tool_rebuilds():
    # the table is made by scripts/elrobot/twoarm/copy_table.py from the copy's blocks and episode_1b.py (python copy_table.py rewrites it,
    # --check verifies it; C6 fix, the code lead's request): the file's table must be the one the tool builds
    import sys

    sys.path.insert(0, str(TWOARM))
    import copy_table  # noqa: E402

    one_b = (TWOARM / "episode_1b.py").read_text(encoding="utf-8")
    copy_text = (TWOARM / "episode_tofu.py").read_text(encoding="utf-8")
    assert copy_table.rebuild(copy_text, one_b) == copy_text
