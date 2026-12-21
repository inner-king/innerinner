# SPDX-License-Identifier: Apache-2.0
"""``--food-albedo``: the food drawn in its own colours (simfoundry/cutting/food_albedo.py).

What is checked: the colours are the source table's, skin for skin particles and a blend from flesh_out at the skin to flesh_in at the
deepest particle for the rest; a material without colours is refused (never tofu-white); every runner material is covered; the default
(``tofu``) leaves setup.json's args as they were and draws what ``tofu_look`` returned; ``material`` is recorded in setup.json's args
and draws the material's colours; the stub run's physics and records do not depend on the option.
"""

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "tests"), str(REPO / "scripts" / "cutting")]

from simfoundry.cutting import food_albedo as FA  # noqa: E402
from simfoundry.cutting.materials import PRESETS  # noqa: E402

# the source's values (og_veg_cut.py VEG table lines 34-59; make_food_shapes.py FOODS for the last three), typed again here on purpose:
# a change to the table has to be a change to this test
CUCUMBER = ((0.10, 0.24, 0.08), (0.92, 0.92, 0.80), (0.80, 0.86, 0.55))
LUNCHEON = ((0.86, 0.56, 0.52), (0.90, 0.62, 0.58), (0.90, 0.62, 0.58))


def _block(n=12):
    """A cube of particles whose outermost layer is the skin."""
    g = (np.arange(n) + 0.5) / n
    x0 = np.stack(np.meshgrid(g, g, g, indexing="ij"), axis=-1).reshape(-1, 3)
    skin = (np.minimum(x0, 1 - x0).min(axis=1) < 1.0 / n)
    return x0, skin


def test_skin_particles_carry_the_skin_colour_and_the_inside_blends_flesh_out_to_flesh_in():
    x0, skin = _block()
    a = FA.material_albedo(x0, skin, "cucumber")
    assert a.shape == (len(x0), 3)
    assert np.array_equal(a[skin], np.tile(CUCUMBER[0], (int(skin.sum()), 1)))
    inner = a[~skin]
    depth = np.minimum(x0[~skin], 1 - x0[~skin]).min(axis=1)
    deepest, shallowest = inner[np.argmax(depth)], inner[np.argmin(depth)]
    assert np.allclose(deepest, CUCUMBER[1], atol=0.03)  # the centre is flesh_in
    assert np.allclose(shallowest, CUCUMBER[2], atol=0.05)  # just under the skin is close to flesh_out
    lo, hi = np.minimum(CUCUMBER[1], CUCUMBER[2]) - 1e-9, np.maximum(CUCUMBER[1], CUCUMBER[2]) + 1e-9
    assert ((inner >= lo) & (inner <= hi)).all()  # a blend never leaves the two colours


def test_luncheon_has_its_own_colour_and_is_not_the_tofu_colour():
    x0, skin = _block()
    a = FA.material_albedo(x0, skin, "luncheon")
    assert np.array_equal(a[skin][0], LUNCHEON[0])
    assert np.allclose(a[~skin], LUNCHEON[1])
    assert not np.allclose(a[skin][0], FA.FOOD_COLORS["tofu"][0], atol=0.1)


def test_a_material_without_colours_is_refused_not_drawn_in_tofu_colours():
    x0, skin = _block()
    for name in ("pork", "firm tofu", "", "Cucumber"):
        with pytest.raises(ValueError, match="no colours"):
            FA.material_albedo(x0, skin, name)
        with pytest.raises(ValueError, match="no colours"):
            FA.food_colors(name)


def test_every_runner_material_has_colours_and_every_colour_belongs_to_a_runner_material():
    assert set(FA.MATERIAL_FOOD) == set(PRESETS)
    assert set(FA.MATERIAL_FOOD.values()) == set(FA.FOOD_COLORS)
    for rgb in (c for colours in FA.FOOD_COLORS.values() for c in colours):
        assert len(rgb) == 3 and all(0.0 <= v <= 1.0 for v in rgb)


def test_a_block_with_no_skin_or_only_skin_still_gets_colours():
    x0, _ = _block(4)
    none = FA.material_albedo(x0, np.zeros(len(x0), bool), "potato")
    every = FA.material_albedo(x0, np.ones(len(x0), bool), "potato")
    assert np.isfinite(none).all() and np.allclose(every, FA.FOOD_COLORS["potato"][0])


def test_the_default_and_material_in_the_runner_arguments():
    import tofu_policy_episodes as G

    record = G.setup_args(types.SimpleNamespace(food_albedo="tofu", material="firm_tofu", visual_background=None))
    assert "food_albedo" not in record
    record = G.setup_args(types.SimpleNamespace(food_albedo="material", material="cucumber", visual_background=None))
    assert record["food_albedo"] == "material"


# ---- the generator's run on the CPU stub (the D3 smoke's arguments; the stub solver does not cut) ----
import elrobot_zcap_control as Z  # noqa: E402
import onearm_stub_env as SE  # noqa: E402
import test_elrobot_dice_stub_episode as STUB  # noqa: E402

needs_files = pytest.mark.skipif(not (Z.available() and STUB.CAM.is_file()),
                                 reason="the v8a files, the boardfit scene or the camera are not here")


def _run(tmp_path, name, *extra):
    drawn = []
    real_init = SE.FakeFoodPoints.__init__

    def init(self, stage, path, skin, radius, unused, rgb, albedo=None):
        drawn.append({"skin": np.asarray(skin, bool).copy(), "albedo": None if albedo is None else np.asarray(albedo, float).copy()})
        real_init(self, stage, path, skin, radius, unused, rgb, albedo=albedo)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(SE.FakeFoodPoints, "__init__", init)
        mp.setattr(STUB.SE.FakeObject, "prim_path", property(lambda self: f"/World/{self.name}"), raising=False)
        mp.setattr(SE.FakeRobot, "prim_path", "/World/robot0", raising=False)
        import torch
        mp.setattr(SE.FakeLink, "collision_boundary_points_world", property(lambda self: torch.zeros(4, 3) + 5.0), raising=False)
        mp.setattr(SE.FakeBodyLink, "contact_list", lambda self: [], raising=False)
        mp.setattr(SE.FakeLink, "contact_list", lambda self: [], raising=False)
        mp.setattr(SE.FakeObject, "collision_points_world", property(lambda self: torch.zeros(4, 3)), raising=False)
        mp.setattr(SE.FakeObject, "get_linear_velocity", lambda self: torch.as_tensor(self.lin_vel), raising=False)
        mp.setattr(SE.FakeObject, "get_angular_velocity", lambda self: torch.as_tensor(self.ang_vel), raising=False)
        import elrobot_self_eye
        mp.setattr(elrobot_self_eye, "under_bar", lambda measured: None)
        cap = SE.run_to_episode(Z.argv(tmp_path / name, seeds=(0, 1)) + ["--top-camera", str(STUB.CAM), "--cameras", "top,wrist", *extra],
                                name="gen_food_albedo_" + name)
    return cap, drawn


@needs_files
def test_the_default_draws_what_tofu_look_returned_and_adds_nothing_to_the_records(tmp_path):
    plain, plain_drawn = _run(tmp_path, "plain")
    explicit, explicit_drawn = _run(tmp_path, "explicit", "--food-albedo", "tofu")
    assert "food_albedo" not in plain["setup"]["args"] and "food_albedo" not in explicit["setup"]["args"]
    # the stub's tofu_look is flat 0.5: a tofu-look call is what the default draws
    assert np.all(plain_drawn[0]["albedo"] == 0.5) and np.array_equal(plain_drawn[0]["albedo"], explicit_drawn[0]["albedo"])
    strip = lambda d: {k: v for k, v in d.items() if k != "args"}  # noqa: E731  (args hold the run's --out)
    assert strip(plain["setup"]) == strip(explicit["setup"])
    assert plain["episode"]["outcome"]["dice_plan"] == explicit["episode"]["outcome"]["dice_plan"]  # not the whole outcome: its times and
    # its success read the wall clock (a loaded machine moves them)


@needs_files
def test_material_draws_the_materials_colours_and_changes_nothing_else(tmp_path):
    plain, _ = _run(tmp_path, "plain", "--material", "cucumber")
    mat, drawn = _run(tmp_path, "mat", "--material", "cucumber", "--food-albedo", "material")
    d = drawn[0]
    assert mat["setup"]["args"]["food_albedo"] == "material"
    assert np.array_equal(d["albedo"][d["skin"]], np.tile(CUCUMBER[0], (int(d["skin"].sum()), 1)))
    assert not np.allclose(d["albedo"], 0.5)
    strip = lambda s: {k: v for k, v in s.items() if k != "args"}  # noqa: E731
    assert strip(plain["setup"]) == strip(mat["setup"])
    assert plain["episode"]["outcome"]["dice_plan"] == mat["episode"]["outcome"]["dice_plan"]
    assert {k: v for k, v in mat["setup"]["args"].items() if k not in ("food_albedo", "out")} == \
           {k: v for k, v in plain["setup"]["args"].items() if k != "out"}
