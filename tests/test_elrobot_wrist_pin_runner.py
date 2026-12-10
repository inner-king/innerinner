# SPDX-License-Identifier: Apache-2.0
"""Source checks of the runner's wrist mount pin (scripts/elrobot/twoarm/episode_tofu.py; coder 2, 2026-11-14; B7).

No CPU test boots the runner, so the place of the pin, the text of its refusal and the names it uses are checked in the source, as in
tests/test_elrobot_press_runner.py. The file's values are checked in tests/test_elrobot_wrist_mount_file.py, and the batch driver's reading of the
refusal in tests/test_elrobot_wrist_pin_stop.py."""

from pathlib import Path

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
BLOCK_BEGIN = "# --- 두부 전용 begin: wrist mount pin ---"
BLOCK_END = "# --- 두부 전용 end: wrist mount pin ---"


def _src():
    return (TWOARM / "episode_tofu.py").read_text(encoding="utf-8")


def _pin_block():
    src = _src()
    return src[src.index(BLOCK_BEGIN):src.index(BLOCK_END)]


def test_the_pin_is_read_after_the_layout_pin_check_and_before_the_simulator_is_made():
    src = _src()
    layout = src.index("layout_pinned = tofu_layout.pin_record(LAYOUT_SHA256_PIN, layout_sha256)")
    pin = src.index("wrist_pinned = wm.load_pinned_fixed_mounts(WRIST_MOUNT_PATH, WRIST_MOUNT_SHA256)")
    simulator = src.index("    env = og.Environment(")
    assert layout < pin < simulator


def test_the_pin_block_refuses_with_a_plain_refusal_and_never_with_a_seed_refusal():
    block = _pin_block()
    assert 'raise SystemExit(f"refused: the wrist mount file {WRIST_MOUNT_PATH} cannot be used ({err})")' in block
    assert "except (OSError, ValueError) as err:" in block  # a missing file (OSError) is a refusal too, not a traceback
    assert "refuse_seed(" not in block
    assert "refused: seed" not in block  # the smoke script and the batch driver read that opening as a seed's refusal


def test_the_runner_names_the_path_and_the_pin_once_and_no_longer_has_the_old_constants():
    src = _src()
    for name in ("WRIST_MOUNT_PATH", "WRIST_MOUNT_SHA256"):
        assert src.count(f"\n{name} = ") == 1, name
    for gone in ("WRIST_MOUNT_SOURCE", "WRIST_MOUNT_LEFT", "WRIST_MOUNT_RIGHT"):
        assert gone not in src, gone


def test_both_arms_the_guard_and_the_record_take_the_file_in_use():
    src = _src()
    assert "wrist_in_use = WRIST_MOUNTS_FILE if WRIST_MOUNTS_FILE is not None else wrist_pinned" in src
    assert 'LEFT_MOUNT = wrist_in_use["left"]' in src and 'RIGHT_MOUNT = wrist_in_use["right"]' in src
    assert "guard_src = wrist_in_use" in src
    assert '"source": wrist_in_use["path"], "sha256": wrist_in_use["sha256"], "pinned_sha256": WRIST_MOUNT_SHA256' in src
