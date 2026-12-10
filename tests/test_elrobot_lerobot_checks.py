# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the LeRobot converter's pure checks (scripts/elrobot/twoarm/episode_to_lerobot.py, coder 2, 2026-11-13).

The converter imports lerobot inside main(), so these run in any env with numpy.
"""

import hashlib
import importlib.util
import json
from datetime import datetime
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "episode_to_lerobot", Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm" / "episode_to_lerobot.py")
conv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(conv)

LAYOUT = [f"L_q{i}" for i in range(1, 8)] + ["L_gear"] + [f"R_q{i}" for i in range(1, 8)] + ["R_gear"]


def test_an_existing_root_is_refused_not_deleted(tmp_path):
    root = tmp_path / "ds"
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "keep.txt").write_text("precious")
    with pytest.raises(FileExistsError):
        conv.prepare_root(root)
    assert (root / "meta" / "keep.txt").read_text() == "precious"


def test_move_existing_moves_the_folder_aside_and_keeps_everything(tmp_path):
    root = tmp_path / "ds"
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "keep.txt").write_text("precious")
    dest = conv.prepare_root(root, move_existing=True, now=datetime(2026, 11, 13, 9, 30, 5))
    assert not root.exists()
    assert dest == tmp_path / "_moved" / "ds_20261113_093005"
    assert (dest / "meta" / "keep.txt").read_text() == "precious"
    assert conv.prepare_root(tmp_path / "new") is None


def test_check_records_needs_the_dataset_fps_and_one_layout():
    ok = [{"name": "a", "tick_hz": 10, "state_layout": LAYOUT}, {"name": "b", "tick_hz": 10, "state_layout": LAYOUT}]
    assert conv.check_records(ok, 10)
    with pytest.raises(ValueError, match="tick_hz 10 is not the dataset fps 30"):
        conv.check_records(ok, 30)
    other = [{"name": "a", "tick_hz": 10, "state_layout": LAYOUT}, {"name": "b", "tick_hz": 10, "state_layout": LAYOUT[:-1]}]
    with pytest.raises(ValueError, match="different state layouts"):
        conv.check_records(other, 10)
    with pytest.raises(ValueError):
        conv.check_records([], 10)


def test_the_task_comes_from_the_episode_or_the_argument():
    assert conv.episode_task({"name": "t", "task": "cut the tofu box"}, task_arg="other") == "cut the tofu box"
    assert conv.episode_task({"name": "c"}, task_arg="hold the stand-in") == "hold the stand-in"
    with pytest.raises(ValueError, match="no task sentence"):
        conv.episode_task({"name": "c"}, task_arg=None)


def _columns_file(tmp_path, payload, text=None):
    path = tmp_path / "columns.json"
    path.write_text(text if text is not None else json.dumps(payload), encoding="utf-8")
    return path


def test_the_episode_columns_must_name_exactly_the_episodes_converted(tmp_path):
    names = ["s0", "s1"]
    path = _columns_file(tmp_path, {"episodes": {"s0": {"K": 1.0}, "s1": {"K": 2.0}}})
    columns, raw = conv.load_episode_extra(path, names)
    assert columns == {"s0": {"K": 1.0}, "s1": {"K": 2.0}} and raw == path.read_bytes()
    with pytest.raises(ValueError, match=r"missing \['s1'\]"):
        conv.load_episode_extra(_columns_file(tmp_path, {"episodes": {"s0": {}}}), names)
    with pytest.raises(ValueError, match=r"extra \['s2'\]"):
        conv.load_episode_extra(_columns_file(tmp_path, {"episodes": {"s0": {}, "s1": {}, "s2": {}}}), names)
    with pytest.raises(ValueError, match=r"missing \['s1'\], extra \['s9'\]"):
        conv.load_episode_extra(_columns_file(tmp_path, {"episodes": {"s0": {}, "s9": {}}}), names)


@pytest.mark.parametrize("text", ["not json", "[]", '{"columns": {}}', '{"episodes": []}', '{"episodes": {"s0": 3}}'])
def test_a_columns_file_of_the_wrong_shape_is_refused(tmp_path, text):
    with pytest.raises(ValueError):
        conv.load_episode_extra(_columns_file(tmp_path, None, text=text), ["s0"])


def test_a_missing_columns_file_is_refused(tmp_path):
    with pytest.raises(ValueError, match="cannot read"):
        conv.load_episode_extra(tmp_path / "absent.json", ["s0"])


def test_the_columns_file_is_copied_byte_for_byte_and_its_sha256_is_the_copys(tmp_path):
    text = '{ "episodes" :  {"s0": {"원기둥": 1.5}}, "rule":   "kept as written"}\n'  # spacing and non-ASCII are kept as they are
    path = _columns_file(tmp_path, None, text=text)
    columns, raw = conv.load_episode_extra(path, ["s0"])
    root = tmp_path / "ds"
    sha = conv.write_episode_columns(root, raw)
    copied = root / "meta" / "episode_columns.json"
    assert copied.read_bytes() == path.read_bytes() == raw
    assert sha == hashlib.sha256(raw).hexdigest()
    assert columns == {"s0": {"원기둥": 1.5}}


def test_info_extras_names_the_object_only_when_the_episode_has_it():
    assert conv.info_extras({"stand_in": "원기둥 대역(Ø40 × 200 mm, 0.24 kg)"}) == {"stand_in": "원기둥 대역(Ø40 × 200 mm, 0.24 kg)"}
    assert conv.info_extras({"object": "두부 상자(강체)"}) == {"object": "두부 상자(강체)"}
    assert conv.info_extras({"ticks": 113}) == {}  # no KeyError for an episode that names no object
