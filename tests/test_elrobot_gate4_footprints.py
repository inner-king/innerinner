# SPDX-License-Identifier: Apache-2.0
"""CPU tests for gate 4 (design 5.15, research 3's rule, 2026-11-14) and its records (scripts/elrobot/twoarm/press_gates.py and
gate4_footprints.json): the file and its source, the distance to the union of the two jaws' footprints (0 inside, the distance to the nearest
edge outside, the limit of 1.0 mm passing on the limit), the footprints turned with the tofu's yaw, the record of each distinct contact point, the
window's force-weighted mean position and the nominal pressure (research 2's request). The reproduction on crash check 3 and the source check are
skipped when those records are not on this machine."""

import hashlib, os
import json
import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import press_gates as pg  # noqa: E402
import press_poses as pp_mod  # noqa: E402
import tofu_layout  # noqa: E402

FILE = TWOARM / "gate4_footprints.json"
SOURCE = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu/layout/gate45_usd_20261114/gate45_check.json'))
LAYOUT = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu/layout/layout_tofu.json'))
RECORD = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu_crashchecks/_crashcheck_3'))
needs_source = pytest.mark.skipif(not SOURCE.exists(), reason="the gate-4 source record is not on this machine")
needs_record = pytest.mark.skipif(not ((RECORD / "episode.npz").exists() and LAYOUT.exists()),
                                  reason="crash check 3's record or the layout is not on this machine")

SQUARE = {"square": np.array([[-20.0, -20.0], [20.0, -20.0], [20.0, 20.0], [-20.0, 20.0]])}  # a 40 mm square, mm, tofu frame
JAW1, JAW2 = "Gripper_Jaw_01_v1_1", "Gripper_Jaw_02_v1_1"


def _world(uv_mm, centre=(0.0, 0.0, 0.0), yaw_deg=0.0):
    """The world point of a tofu-frame (u, v) [mm] for a planned press point and a yaw (the inverse of points_to_uv_mm)."""
    return pg._to_world(np.asarray([uv_mm], dtype=float), centre, yaw_deg)[0]


def _gate(contact_points, footprints, yaw_deg=0.0, centre=(0.0, 0.0, 0.0)):
    """A gate that passes on every other condition, so condition 4's verdict is the only one that can fail."""
    return pg.evaluate_gate(force_window_N=np.full(60, 0.35), f_lo_N=0.2, f_hi_N=0.5, move_mm=0.0, yaw_deg=0.0,
                            contact_normals=[[0.0, 0.0, 1.0]] * len(contact_points), contact_points=contact_points,
                            face_centre=list(centre), face_yaw_deg=yaw_deg, other_link_touch=False, arm_hit=False, footprints=footprints)


def test_the_footprint_file_records_its_source_and_hashes():
    doc = json.loads(FILE.read_text(encoding="utf-8"))
    assert doc["source"]["sha256"] == "ed573395def7a0d14b234f49684d31b5e811eddc5b6d929c3a97766623605a4e"
    assert doc["source"]["layout_sha256"] == "7eea44c9b732184bf48760206e7469b18f1cdef1912f40f9a123953858e7fb1d"
    assert doc["source"]["robot_colliders_sha256"] == "490ec093db08d82814d67f05003a9b614cb32b0a18f76e1125fb0ca46f92b0fd"
    assert len(doc["jaws"][JAW1]) == 7 and len(doc["jaws"][JAW2]) == 10


@needs_source
def test_the_footprint_points_are_the_source_points_and_the_source_is_the_recorded_file():
    raw = SOURCE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == "ed573395def7a0d14b234f49684d31b5e811eddc5b6d929c3a97766623605a4e"
    src = json.loads(raw.decode("utf-8"))["nominal"]["q2_footprints_from_pp0_mm"]
    doc = json.loads(FILE.read_text(encoding="utf-8"))
    assert {k: [[float(u), float(v)] for u, v in pts] for k, pts in src.items()} == doc["jaws"]


def test_the_footprints_load_as_two_jaws_and_the_file_hash_is_recorded():
    jaws, sha, source = pg.load_footprints()
    assert set(jaws) == {JAW1, JAW2} and jaws[JAW1].shape == (7, 2) and jaws[JAW2].shape == (10, 2)
    assert sha == hashlib.sha256(FILE.read_bytes()).hexdigest() and source["layout_sha256"].startswith("7eea44c9")


def test_a_point_inside_a_footprint_is_at_zero_and_outside_it_is_the_distance_to_the_nearest_edge():
    assert pg.outside_footprint_mm(_world([0.0, 0.0]), [0.0, 0.0, 0.0], 0.0, SQUARE)[0] == pytest.approx(0.0)
    assert pg.outside_footprint_mm(_world([21.0, 0.0]), [0.0, 0.0, 0.0], 0.0, SQUARE)[0] == pytest.approx(1.0)
    assert pg.outside_footprint_mm(_world([22.0, 0.0]), [0.0, 0.0, 0.0], 0.0, SQUARE)[0] == pytest.approx(2.0)
    assert pg.outside_footprint_mm(_world([21.0, 21.0]), [0.0, 0.0, 0.0], 0.0, SQUARE)[0] == pytest.approx(np.sqrt(2.0))


def test_a_point_exactly_one_millimetre_outside_passes_and_one_point_oh_one_fails():
    assert _gate([_world([21.0, 0.0])], SQUARE)["passed"]
    assert _gate([_world([21.01, 0.0])], SQUARE)["failure"] == "press_off_face"


def test_the_union_counts_the_nearer_footprint():
    two = {"a": SQUARE["square"], "b": SQUARE["square"] + np.array([60.0, 0.0])}  # the second square starts 20 mm to the right of the first
    assert pg.outside_footprint_mm(_world([39.0, 0.0]), [0.0, 0.0, 0.0], 0.0, two)[0] == pytest.approx(1.0)  # 1 mm short of the second square's edge at 40 mm
    assert pg.outside_footprint_mm(_world([30.0, 0.0]), [0.0, 0.0, 0.0], 0.0, two)[0] == pytest.approx(10.0)  # 10 mm from either
    assert pg.outside_footprint_mm(_world([0.0, 0.0]), [0.0, 0.0, 0.0], 0.0, two)[0] == pytest.approx(0.0)


def test_a_thin_footprint_gives_the_distance_to_its_edges_and_not_a_width_test():
    strip = {"strip": np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 0.2], [0.0, 0.2]])}  # 0.2 mm wide
    assert pg.outside_footprint_mm(_world([5.0, 0.1]), [0.0, 0.0, 0.0], 0.0, strip)[0] == pytest.approx(0.0)
    assert pg.outside_footprint_mm(_world([5.0, 0.5]), [0.0, 0.0, 0.0], 0.0, strip)[0] == pytest.approx(0.3)
    assert pg.outside_footprint_mm(_world([5.0, -0.1]), [0.0, 0.0, 0.0], 0.0, strip)[0] == pytest.approx(0.1)


@pytest.mark.parametrize("yaw", [-10.0, 0.0, 10.0])
def test_the_footprints_turn_with_the_tofu_yaw(yaw):
    centre = (0.1, 0.2, 0.0)
    assert pg.outside_footprint_mm(_world([21.0, 0.0], centre, yaw), centre, yaw, SQUARE)[0] == pytest.approx(1.0)
    assert pg.outside_footprint_mm(_world([0.0, 21.0], centre, yaw), centre, yaw, SQUARE)[0] == pytest.approx(1.0)
    if yaw != 0.0:  # the same world point read with no yaw is a different place on the square
        assert pg.outside_footprint_mm(_world([21.0, 0.0], centre, yaw), centre, 0.0, SQUARE)[0] != pytest.approx(1.0)


def test_no_contact_points_pass_condition_four():
    assert _gate([], SQUARE)["passed"]


def test_the_contact_point_of_checks_two_and_three_is_on_the_real_footprint():
    jaws, _, _ = pg.load_footprints()
    d = pg.outside_footprint_mm(_world([0.13, -10.81]), [0.0, 0.0, 0.0], 0.0, jaws)[0]
    assert d == pytest.approx(0.0037, abs=5e-4)  # the nearest edge of the jaw 02 footprint, pp0 frame
    assert _gate([_world([0.13, -10.81])], jaws)["passed"]


def test_points_one_and_a_half_millimetres_beyond_the_old_nominal_spot_fall_off_the_footprints():
    jaws, _, _ = pg.load_footprints()
    far_side = _world([0.0, 10.9])  # 1.5 mm beyond the spot's far edge (9.4 mm), away from the jaws
    side = _world([4.5, 0.0])  # 1.5 mm beyond the spot's side (3 mm), away from the jaws
    assert _gate([far_side], jaws)["failure"] == "press_off_face"
    assert _gate([side], jaws)["failure"] == "press_off_face"


def test_the_footprint_record_lists_each_distinct_point_once_with_its_link():
    jaws, _, _ = pg.load_footprints()
    a, b = _world([0.13, -10.81]), _world([0.14, -10.79])
    rec = pg.footprint_record([a, a, b], [JAW2, JAW2, JAW1], [0.0, 0.0, 0.0], 0.0, jaws)
    assert [c["link"] for c in rec["contacts"]] == [JAW2, JAW1]
    assert rec["contacts_total"] == 3 and rec["max_outside_mm"] == pytest.approx(max(c["outside_mm"] for c in rec["contacts"]))
    assert set(rec["jaw_footprints_uv_mm"]) == {JAW1, JAW2}


def test_the_footprint_record_places_the_footprints_at_the_press_point_and_turns_them_with_the_yaw():
    centre, yaw = [0.2, -0.1, 0.03], 25.0
    rec = pg.footprint_record([], [], centre, yaw, SQUARE)
    uv = np.asarray(rec["jaw_footprints_uv_mm"]["square"])[0]
    world = np.asarray(rec["jaw_footprints_world_m"]["square"])[0]
    th = np.radians(yaw)
    expect = np.array([centre[0] + uv[0] * 1e-3 * np.cos(th) - uv[1] * 1e-3 * np.sin(th),
                       centre[1] + uv[0] * 1e-3 * np.sin(th) + uv[1] * 1e-3 * np.cos(th)])
    assert world[:2] == pytest.approx(expect, abs=1e-6)
    assert world[2] == pytest.approx(centre[2])


def test_the_contact_point_table_weights_the_window_mean_by_force_on_two_known_points():
    sq = SQUARE
    A, B = [0.003, 0.004, 0.0], [0.0, 0.010, 0.0]  # 5 mm and 10 mm from the press point (u, v) = (3, 4) and (0, 10)
    S = 70  # the window is the last 60 steps: steps 10..69
    pts = [[A] if 10 <= s < 40 else ([B] if 40 <= s < 70 else []) for s in range(S)]
    forces = [[0.2] if 10 <= s < 40 else ([0.1] if 40 <= s < 70 else []) for s in range(S)]
    links = [[JAW2] * len(p) for p in pts]
    t = pg.contact_point_table(pts, links, forces, 60, [0.0, 0.0, 0.0], 0.0, sq)
    a, b = t["points"]
    assert (a["u_mm"], a["v_mm"]) == pytest.approx((3.0, 4.0)) and a["distance_from_end_face_centre_mm"] == pytest.approx(5.0)
    assert a["force_N"] == pytest.approx(0.1) and a["force_max_N"] == pytest.approx(0.2)  # 30 of the 60 window steps at 0.2 N
    assert (b["u_mm"], b["v_mm"]) == pytest.approx((0.0, 10.0)) and b["distance_from_end_face_centre_mm"] == pytest.approx(10.0)
    assert b["force_N"] == pytest.approx(0.05) and b["force_max_N"] == pytest.approx(0.1)
    assert t["window_mean_uv_mm"] == pytest.approx([2.0, 6.0])  # (0.1 (3, 4) + 0.05 (0, 10)) / 0.15
    assert t["window_mean_distance_from_end_face_centre_mm"] == pytest.approx(np.sqrt(40.0), abs=1e-4)
    assert a["distance_to_footprint_mm"] == pytest.approx(0.0) and b["distance_to_footprint_mm"] == pytest.approx(0.0)


def test_a_point_seen_only_before_the_window_is_listed_with_zero_window_force():
    S = 70
    early = [[[0.001, 0.0, 0.0]] if s < 5 else [] for s in range(S)]
    forces = [[0.4] if s < 5 else [] for s in range(S)]
    links = [[JAW1] * len(p) for p in early]
    t = pg.contact_point_table(early, links, forces, 60, [0.0, 0.0, 0.0], 0.0, SQUARE)
    assert len(t["points"]) == 1 and t["points"][0]["force_N"] == pytest.approx(0.0) and t["points"][0]["force_max_N"] == pytest.approx(0.0)
    assert t["window_mean_uv_mm"] is None  # nothing in the window carries force


def test_the_nominal_pressure_is_the_window_mean_over_the_nominal_area_in_kpa():
    p = pg.pressure_nominal_kpa(0.3409, 0.7)
    assert p["value_kpa"] == pytest.approx(3.2313, abs=1e-4)  # 0.3409 N / 105.5 mm² = 3.2313 kPa
    assert p["area_mm2"] == pytest.approx(105.5) and p["force_max_over_press_N"] == pytest.approx(0.7)
    assert p["basis"] == "nominal: PhysX collider end-face area; in T1 one jaw vertex bears the press"


def test_the_largest_press_force_is_the_largest_physics_step_and_an_empty_press_is_refused():
    assert pg.press_force_max_N([0.0, 0.3, 0.7, 0.35]) == pytest.approx(0.7)
    with pytest.raises(ValueError):
        pg.press_force_max_N([])


@needs_record
def test_crash_check_three_passes_gate_four_on_its_own_loaded_contacts():
    """The reproduction (2026-11-14): the loaded jaw contacts of crash check 3 against the footprints, placed at the planned press point (rebuilt
    from the draws and the layout). The run failed condition 4 at 1.398 mm against the old spot; on the footprints it passes."""
    z = np.load(RECORD / "episode.npz")
    m = json.loads((RECORD / "episode.json").read_text(encoding="utf-8"))
    C = z["press_contacts"]
    names = {v: k for k, v in m["press_contacts"]["link_index"].items()}
    loaded = C[:, 10] > 0.0
    pts = C[loaded, 3:6]
    lay, _ = tofu_layout.load_layout(LAYOUT)
    dr = m["episode_draws"]
    pp = pp_mod.press_point(lay, np.array(m["press"]["box_planned_vs_first_read"]["planned_centre_m"]), dr["yaw_deg"], dr["press_d_mm"],
                            dr["press_lateral_mm"])
    jaws, _, _ = pg.load_footprints()
    d = pg.outside_footprint_mm(pts, pp, dr["yaw_deg"], jaws)
    assert d.max() == pytest.approx(0.0160, abs=2e-3)
    gate = pg.evaluate_gate(force_window_N=np.full(60, 0.3409), f_lo_N=0.2, f_hi_N=0.5, move_mm=0.0023, yaw_deg=0.0006,
                            contact_normals=C[loaded, 6:9], contact_points=pts, face_centre=pp, face_yaw_deg=dr["yaw_deg"],
                            other_link_touch=False, arm_hit=False, footprints=jaws)
    assert gate["conditions"]["4_face_spot"]["passed"] and gate["passed"]
    assert set(names[int(i)] for i in C[loaded, 2]) == {JAW2}
