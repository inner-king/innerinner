# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks for the knife-adhesion ablation tools: per-episode food variation (scripts/cutting/food/food_variation.py),
the knife phase tracker of the closed-loop policy evaluation (scripts/cutting/food/food_policy_eval.py) and the state/action
encoding of the SmolVLA runs (scripts/cutting/adhesion_ablation/encoding.py). None of them needs Isaac Sim, OmniGibson,
LeRobot or a GPU."""

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "cutting" / "food"))
sys.path.insert(0, str(ROOT / "scripts" / "cutting" / "adhesion_ablation"))


def test_food_variation_is_seeded_and_stays_within_two_sigma():
    fv = importlib.import_module("food_variation")
    a, b = fv.sample("cucumber", 7), fv.sample("cucumber", 7)
    assert a["values"] == b["values"]
    assert fv.sample("cucumber", 8)["values"] != a["values"]
    spec = fv.SPEC["cucumber"]
    for seed in range(40):
        v = fv.sample("cucumber", seed)
        for k in ("E", "Gc", "rho", "D"):
            centre, cv = spec[k]
            assert abs(v["z"][k]) <= 2.0
            assert v["values"][k] == pytest.approx(centre * (1.0 + cv * v["z"][k]), rel=1e-3)


def test_food_variation_fix_pins_one_value_and_keeps_the_other_draws():
    fv = importlib.import_module("food_variation")
    free = fv.sample("cucumber", 3, scale=2.0)
    pinned = fv.sample("cucumber", 3, scale=2.0, fix_z={"E": 0, "Gc": 0, "rho": 0, "sag": 0})
    assert pinned["values"]["E"] == pytest.approx(fv.SPEC["cucumber"]["E"][0])
    assert pinned["values"]["sag"] == 0.0
    assert pinned["values"]["D"] == pytest.approx(free["values"]["D"])  # the diameter-only condition of the test scenes


def test_food_variation_clamps_fracture_energy_to_the_solver_limit():
    fv = importlib.import_module("food_variation")
    v = fv.sample("tofu", 0, dx=1e-5)
    assert v["Gc_clamped"]
    assert v["values"]["Gc"] == pytest.approx(0.95 * fv.PI_MAX * v["values"]["E"] * 1e-5)
    assert v["values"]["relaxed_E"] == pytest.approx(0.25 * v["values"]["E"])


def test_phase_tracker_names_cut_withdraw_top_and_next_approach():
    fpe = importlib.import_module("food_policy_eval")
    tr = fpe.PhaseTracker(z_top=0.030)
    tr.begin(np.array([0.0, 0.0, 0.033, 0.0]))
    assert tr.phase == "cut0"
    for z in np.linspace(0.033, 0.0012, 30):  # down through the food
        tr.update(np.array([0.0, 0.0, z, 0.0]))
    assert tr.phase == "cut0"
    for z in np.linspace(0.0012, 0.044, 40):  # lift out
        tr.update(np.array([0.0, 0.0, z, 0.0]))
    assert tr.phase.startswith("withdraw0") or tr.phase == "top0"
    for _ in range(12):  # hold still above the food
        tr.update(np.array([0.0, 0.0, 0.044, 0.0]))
    assert tr.phase == "top0"
    for z in np.linspace(0.044, 0.036, 12):  # come down again
        tr.update(np.array([0.003, 0.0, z, 0.0]))
    assert tr.phase == "approach1"


def test_encoding_round_trips_positions_and_relative_actions():
    enc = importlib.import_module("encoding")
    xyz = np.array([[0.52, 0.002, 0.115], [0.55, -0.03, 0.20], [0.49, 0.06, 0.13]])
    assert np.allclose(enc.decode_pos(enc.encode_pos(xyz)), xyz, atol=1e-9)
    ref = np.array([0.53, 0.01, 0.16])
    act = np.zeros((4, 9))
    act[:, :3] = ref + np.array([[0.0, 0.0, -0.04], [0.003, 0.0, 0.0], [0.0, -0.002, 0.03], [0.001, 0.001, -0.001]])
    act[:, 3:] = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    back = enc.rel_to_actions(enc.actions_to_rel(act, ref), ref)
    assert np.allclose(back, act, atol=1e-6)


def test_cut_counter_counts_one_cut_per_dip_below_the_low_line():
    enc = importlib.import_module("encoding")
    z = [0.16, 0.12, 0.110, 0.113, 0.15, 0.16, 0.111, 0.16]
    assert enc.cuts_done_series(z).tolist() == [0, 0, 0, 0, 1, 1, 1, 2]
