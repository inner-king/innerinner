# SPDX-License-Identifier: Apache-2.0
"""The dice's backgrounds on the CPU (scripts/cutting/backgrounds.py): the plan's table, the kitchen objects a replaced background takes out,
the seeded draws, and the per-run record. Nothing here runs the simulator; the skybox, the 5c mesh's colour and the plate's material are
GPU checks, and the record says so (``applied`` is False for each).
"""

import dataclasses, os
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts" / "cutting")]

import backgrounds as BG  # noqa: E402

SCENE_JSON = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/research3_tofu_policy/scenes/lidar_kitchen_full_lidar/s14_og/reconstructed_og_scene.json'))
needs_scene = pytest.mark.skipif(not SCENE_JSON.is_file(), reason="the kitchen scene is not on this machine")


def _init_info():
    return json.loads(SCENE_JSON.read_text(encoding="utf-8"))["objects_info"]["init_info"]


# ---- the plan's table ----

def test_the_six_backgrounds_are_the_plan_s_with_their_yaws_and_offsets_and_the_two_d_prime_candidates_follow():
    assert list(BG.BACKGROUNDS) == ["kitchen_mesh", "kitchen_p1", "mailbox", "droid1_norobot", "throwaway", "droid2", "droid2_0", "droid2_270"]
    assert {k: BG.BACKGROUNDS[k].yaw_deg for k in ("mailbox", "droid1_norobot", "throwaway", "droid2", "droid2_0", "droid2_270")} == \
        {"mailbox": 0, "droid1_norobot": 270, "throwaway": 0, "droid2": 90, "droid2_0": 0, "droid2_270": 270}


def test_the_droid_v1_background_is_raised_two_centimetres_and_the_others_are_not():
    assert BG.z_offset_m("droid1_norobot") == pytest.approx(0.020)
    assert all(BG.z_offset_m(k) == 0.0 for k in BG.BACKGROUNDS if k != "droid1_norobot")


EVALUATION_ONLY = ("droid2", "droid2_0", "droid2_270")


def test_droid_v2_and_its_d_prime_candidates_are_held_out_and_the_others_train():
    assert all(BG.BACKGROUNDS[k].learn is False for k in EVALUATION_ONLY)
    assert all(BG.BACKGROUNDS[k].learn for k in BG.BACKGROUNDS if k not in EVALUATION_ONLY)


def test_the_d_prime_candidates_are_the_same_scan_as_d_and_replaced_backgrounds_with_no_offset():
    for k in ("droid2_0", "droid2_270"):
        b = BG.BACKGROUNDS[k]
        assert b.source == "replaced" and b.z_offset_m == 0.0 and b.status == "waiting" and b.place == BG.BACKGROUNDS["droid2"].place


def test_only_the_two_kitchens_are_open_and_the_rest_wait_for_the_placement_rule():
    assert {k for k, b in BG.BACKGROUNDS.items() if b.status == "open"} == {"kitchen_mesh", "kitchen_p1"}


def test_an_unknown_background_names_the_choices():
    with pytest.raises(KeyError, match="kitchen_mesh"):
        BG.background("nowhere")


def test_mutant_the_offset_sign_is_caught(monkeypatch):
    monkeypatch.setitem(BG.BACKGROUNDS, "droid1_norobot", dataclasses.replace(BG.BACKGROUNDS["droid1_norobot"], z_offset_m=-0.020))
    assert BG.z_offset_m("droid1_norobot") != pytest.approx(0.020)  # the check above fails on this mutant


# ---- the kitchen objects a replaced background takes out ----

@needs_scene
def test_a_replaced_background_takes_out_exactly_the_five_kitchen_objects_and_keeps_the_bundle():
    names = [r["name"] for r in BG.removed_objects(_init_info(), "droid1_norobot")]
    assert names == ["iter_2", "iter_3", "iter_5", "iter_6", "iter_7"]  # zucchini, onion, tray, pot, sink stopper
    assert not set(names) & {"iter_0", "iter_1", "iter_4", "robot0", "mesh_background_0"}  # chef knife, board, tofu, robot, background


@needs_scene
def test_each_removal_carries_its_category_and_the_reason():
    rows = BG.removed_objects(_init_info(), "throwaway")
    cats = {r["name"]: r["category"] for r in rows}
    assert cats == {"iter_2": "zucchini", "iter_3": "onion", "iter_5": "beige_tray", "iter_6": "pot_with_liquid", "iter_7": "blue_sink_stopper"}
    assert all(r["reason"] and BG.REMOVAL_RULE in r["reason"] for r in rows)


@needs_scene
def test_a_kitchen_background_takes_nothing_out():
    assert BG.removed_objects(_init_info(), "kitchen_mesh") == []
    assert BG.removed_objects(_init_info(), "kitchen_p1") == []


@needs_scene
def test_mutant_the_tofu_in_the_removals_is_caught(monkeypatch):
    monkeypatch.setitem(BG.KITCHEN_REMOVED, "tofu_block", "mutant: the tofu is not in the bundle")
    names = [r["name"] for r in BG.removed_objects(_init_info(), "mailbox")]
    assert "iter_4" in names and names != ["iter_2", "iter_3", "iter_5", "iter_6", "iter_7"]  # the exact-set check above fails


# ---- the seeded draws ----

def test_the_draws_are_deterministic_in_the_seed_and_differ_between_seeds():
    assert BG.sample_lighting(7) == BG.sample_lighting(7)
    assert BG.sample_lighting(7) != BG.sample_lighting(8)
    assert BG.sample_mesh_hue(7) == BG.sample_mesh_hue(7)
    assert BG.plate_texture_params(7) == BG.plate_texture_params(7)


def test_the_draws_stay_in_their_ranges():
    lo, hi = BG.COLOUR_TEMPERATURE_RANGE_K
    for seed in range(200):
        light = BG.sample_lighting(seed)
        assert BG.LIGHT_INTENSITY[0] <= light["intensity_multiplier"] <= BG.LIGHT_INTENSITY[1]
        assert light["intensity"] == pytest.approx(BG.SKYBOX_INTENSITY_BASE * light["intensity_multiplier"])
        assert lo <= light["colour_temperature_k"] <= hi
        assert 1.0e6 / hi <= light["mired"] <= 1.0e6 / lo  # drawn uniformly in mired, not in K
        assert abs(BG.sample_mesh_hue(seed)) <= BG.MESH_HUE_DEG


def test_the_colour_is_scaled_to_the_luma_target_at_every_seed():
    for seed in range(200):
        r, g, b = BG.sample_lighting(seed)["colour_rgb"]
        assert 0.2126 * r + 0.7152 * g + 0.0722 * b == pytest.approx(BG.LUMA_TARGET, abs=1e-12)


def test_the_temperature_is_drawn_uniformly_in_mired():
    """Uniform in mired puts the median at the mired midpoint, not at the Kelvin midpoint (that would be 4600 K)."""
    lo, hi = BG.COLOUR_TEMPERATURE_RANGE_K
    temps = np.array([BG.sample_lighting(s)["colour_temperature_k"] for s in range(2000)])
    mired_mid = 0.5 * (1.0e6 / hi + 1.0e6 / lo)
    assert np.median(1.0e6 / temps) == pytest.approx(mired_mid, rel=0.05)


def test_mutant_drawn_uniformly_in_kelvin_is_caught_by_the_mired_check(monkeypatch):
    """Control: a Kelvin draw would put the median near the Kelvin midpoint, which the mired check above rejects."""
    lo, hi = BG.COLOUR_TEMPERATURE_RANGE_K
    rng = np.random.default_rng(0)
    kelvin = rng.uniform(lo, hi, 2000)
    mired_mid = 0.5 * (1.0e6 / hi + 1.0e6 / lo)
    assert abs(np.median(1.0e6 / kelvin) - mired_mid) / mired_mid > 0.05


def test_the_lighting_is_the_same_for_every_background_at_one_seed():
    """The lighting is a draw from the seed only: a background does not change it (the same seed gives the same light everywhere)."""
    a = BG.draw_background(BG.background_static("kitchen_mesh"), 3)["lighting"]
    b = BG.draw_background(BG.background_static("throwaway"), 3)["lighting"]
    assert a == b


def test_the_plate_texture_is_a_pattern_of_its_two_colours():
    params = BG.plate_texture_params(11)
    img = BG.plate_texture(params)
    assert img.shape == (BG.PLATE_TEXELS, BG.PLATE_TEXELS, 3) and img.dtype == np.uint8
    colours = {tuple(params["colour_a"]), tuple(params["colour_b"])}
    assert {tuple(v) for v in img.reshape(-1, 3)} <= colours
    assert len({tuple(v) for v in img.reshape(-1, 3)}) == 2  # a period of at most 40 texels over 256: both colours appear


# ---- the record ----

def test_the_record_names_the_files_by_their_md5_and_marks_nothing_applied(tmp_path):
    f = tmp_path / "spec.json"
    f.write_bytes(b"background spec\n")
    static = BG.background_static("kitchen_p1", files=[("splat_pose", f)])
    assert static["files"] == [{"role": "splat_pose", "path": str(f), "md5": hashlib.md5(b"background spec\n").hexdigest()}]
    rec = BG.draw_background(static, 5)
    assert rec["id"] == "kitchen_p1" and rec["seed"] == 5 and rec["learn"] is True
    assert rec["applied"] == {"lighting": False, "mesh_hue": False, "plate": False}
    assert set(rec) >= {"lighting", "mesh_hue_deg", "plate_texture", "removed", "background_z_offset_m", "yaw_deg"}
    json.dumps(rec)  # plain values: the episode record is JSON


def test_the_file_md5_is_the_md5_of_the_bytes(tmp_path):
    f = tmp_path / "x.bin"
    f.write_bytes(bytes(range(256)) * 5000)  # more than one read block
    assert BG.file_md5(f) == hashlib.md5(bytes(range(256)) * 5000).hexdigest()
