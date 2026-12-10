# SPDX-License-Identifier: Apache-2.0
"""Source-text checks of the runner's knife and board wiring (scripts/elrobot/twoarm/episode_tofu.py, coder 2, 2026-11-14; the code lead's (a2)
review). No CPU test boots the runner, so the wiring is checked by its call sites and json keys: the contact-report subscriptions and their release,
the step counter that counts only the episode's steps, the decoding of the other sides after the run, the stop sources, the bolster and drift
records, and the hash of the hulls file. The clearance object's own hash is checked directly."""

import hashlib
import sys
from pathlib import Path

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"


def _src():
    return (TWOARM / "episode_tofu.py").read_text(encoding="utf-8")


def test_the_knife_contacts_come_from_the_contact_report_subscriptions_released_at_the_end():
    src = _src()
    assert "subscribe_physics_on_step_events(fn=on_knife_pre_step, pre_step=True, order=0)" in src
    assert "subscribe_contact_report_events(on_knife_contacts)" in src
    assert "knife_log.closed = True" in src and "knife_subs.clear()" in src
    assert "knife.contact_list()" not in src  # the body-level list cannot tell the blade from the bolster


def test_the_step_counter_counts_only_the_episode_steps_and_the_geom_index_is_checked():
    src = _src()
    assert 'if knife_log_state["recording"]:' in src
    assert 'knife_log_state["recording"] = sink is None' in src
    assert 'knife_log_state["recording"] = False' in src
    assert '"knife_step_alignment"' in src and 'g["phys_step"] != i' in src


def test_the_other_sides_are_decoded_after_the_run_and_an_undecoded_id_is_named():
    src = _src()
    assert "intToSdfPath(actor)" in src and "knife_body_ids_undecoded" in src
    assert "knife_actor_paths" not in src  # no list made at the start: the pieces of a cut are decoded from their ids


def test_the_press_geometry_carries_the_board_reports_and_the_knife_and_gripper_poses():
    src = _src()
    assert '"board_reports": board_reports' in src and '"knife_mat": knife_mat' in src and '"gripper_mat": gripper_mat' in src
    assert 'pose_matrix(right.links["Gripper_Base_v1_1"])' in src


def test_every_stop_site_names_its_source():
    src = _src()
    assert src.count('stop_source = "') == 5  # guard (twice), runner_ik, controller, gate
    assert "stop_source = None" in src


def test_the_json_names_the_knife_board_bolster_and_drift_records():
    src = _src()
    for key in ('meta["knife_colliders"]', 'meta["stop_source"]', 'meta["board_reaction"]', 'meta["knife_contacts"]',
                'meta["bolster"]', 'meta["knife_mount_drift"]'):
        assert key in src, key


def test_the_actual_gap_and_the_planned_gap_take_their_hulls_hash_from_one_clearance_object():
    src = _src()
    assert '"hulls_sha256": exact.hulls_sha256' in src  # the actual gap's basis
    assert '"sha256": clearance.hulls_sha256' in src  # coder 1's planned gap record


def test_the_clearance_object_hashes_the_hulls_file_it_reads():
    sys.path.insert(0, str(TWOARM))
    import exact_clearance as ec  # noqa: E402

    path = TWOARM / "collider_hulls.npz"
    clearance = ec.ExactClearance(path, shape="union")
    assert clearance.hulls_file == "collider_hulls.npz"
    assert clearance.hulls_sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
