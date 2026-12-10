# SPDX-License-Identifier: Apache-2.0
"""The food matrix pilot's three added presets (potato, garlic, luncheon; simfoundry/cutting/materials.py).

What is checked: the eight presets that were there are exactly as they were (their repr, taken at 9bcf90f, and their order); the three
new ones have the values of the team branch origin/research4/food-cutting (4432e0e), scripts/cutting/food/og_veg_cut.py, and keep every
other field of the preset they are derived from; they only add names (the vegetable tables and the name map are unchanged); and each
sits under the solver's Pi limit at the default dx. A copy of the module that changes an old preset, or one new value, must fail.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO)]

from simfoundry.cutting import materials as M  # noqa: E402

#: repr of the eight presets at 9bcf90f (before the three were added)
OLD = {
    "firm_tofu": "SoftSolidMaterial(name='firm_tofu', youngs_modulus=26400.0, poisson_ratio=0.4, density=1060.0, viscosity=2.0, fracture_energy=3.0, knife_friction=0.3, board_friction=0.5, contact_friction=0.3, relaxed_modulus=6600.0, relaxation_time=2.0, initiation_length=0.002, tensile_strength=2640.0)",
    "silken_tofu": "SoftSolidMaterial(name='silken_tofu', youngs_modulus=5221.364357482813, poisson_ratio=0.4, density=1040.0, viscosity=1.0, fracture_energy=1.0, knife_friction=0.3, board_friction=0.5, contact_friction=0.3, relaxed_modulus=1740.4547858276044, relaxation_time=2.0, initiation_length=0.002, tensile_strength=522.1364357482813)",
    "extra_firm_tofu": "SoftSolidMaterial(name='extra_firm_tofu', youngs_modulus=27500.0, poisson_ratio=0.4, density=1070.0, viscosity=2.0, fracture_energy=6.0, knife_friction=0.3, board_friction=0.5, contact_friction=0.3, relaxed_modulus=6875.0, relaxation_time=2.0, initiation_length=0.002, tensile_strength=2750.0)",
    "pressed_tofu": "SoftSolidMaterial(name='pressed_tofu', youngs_modulus=105600.0, poisson_ratio=0.4, density=1080.0, viscosity=2.0, fracture_energy=6.0, knife_friction=0.3, board_friction=0.5, contact_friction=0.3, relaxed_modulus=26400.0, relaxation_time=2.0, initiation_length=0.002, tensile_strength=10560.0)",
    "carrot": "SoftSolidMaterial(name='carrot', youngs_modulus=6000000.0, poisson_ratio=0.35, density=1020.0, viscosity=2.0, fracture_energy=389.0, knife_friction=0.41, board_friction=0.5, contact_friction=0.3, relaxed_modulus=0.0, relaxation_time=0.0, initiation_length=0.002, tensile_strength=600000.0)",
    "cucumber": "SoftSolidMaterial(name='cucumber', youngs_modulus=1100000.0, poisson_ratio=0.35, density=995.0, viscosity=2.0, fracture_energy=125.0, knife_friction=0.36, board_friction=0.5, contact_friction=0.3, relaxed_modulus=0.0, relaxation_time=0.0, initiation_length=0.002, tensile_strength=110000.0)",
    "zucchini": "SoftSolidMaterial(name='zucchini', youngs_modulus=1800000.0, poisson_ratio=0.35, density=960.0, viscosity=2.0, fracture_energy=705.0, knife_friction=0.36, board_friction=0.5, contact_friction=0.3, relaxed_modulus=0.0, relaxation_time=0.0, initiation_length=0.002, tensile_strength=180000.0)",
    "onion": "SoftSolidMaterial(name='onion', youngs_modulus=1800000.0, poisson_ratio=0.35, density=1075.0, viscosity=2.0, fracture_energy=451.0, knife_friction=0.477, board_friction=0.5, contact_friction=0.3, relaxed_modulus=0.0, relaxation_time=0.0, initiation_length=0.002, tensile_strength=180000.0)",
}
OLD_ORDER = ["firm_tofu", "silken_tofu", "extra_firm_tofu", "pressed_tofu", "carrot", "cucumber", "zucchini", "onion"]

#: Jiwoo's values (og_veg_cut.py at 4432e0e: lines 594-596 for the potato, NEW_MATS for garlic and luncheon) and the preset each replaces fields of
NEW = {
    "potato": ("cucumber", dict(youngs_modulus=3.0e6, poisson_ratio=0.35, density=1090.0, fracture_energy=300.0, tensile_strength=3.0e5)),
    "garlic": ("carrot", dict(youngs_modulus=6.6e6, poisson_ratio=0.35, density=1120.0, fracture_energy=350.0, knife_friction=0.41,
                              tensile_strength=6.6e5)),
    "luncheon": ("firm_tofu", dict(youngs_modulus=8.0e4, poisson_ratio=0.40, density=1055.0, fracture_energy=20.0, knife_friction=0.30,
                                   relaxed_modulus=4.0e4, relaxation_time=2.0, tensile_strength=1.6e4)),
}
SOLVER_PI_LIMIT = 0.157  # G_c / (E dx), as og_veg_cut.py names it
DX = 4.0e-3


@pytest.mark.parametrize("name", OLD_ORDER)
def test_an_old_preset_is_exactly_as_it_was(name):
    assert repr(M.PRESETS[name]) == OLD[name]


def test_the_old_names_come_first_in_their_order_and_the_new_ones_are_added():
    assert list(M.PRESETS)[:8] == OLD_ORDER
    assert set(M.PRESETS) == set(OLD_ORDER) | set(NEW)


def test_the_tables_built_from_the_vegetables_are_unchanged():
    assert sorted(M.VEGETABLES) == ["carrot", "cucumber", "onion", "zucchini"]
    assert sorted(M.VEGETABLE_RANGES) == ["carrot", "cucumber", "onion", "zucchini"]
    assert sorted(M.TISSUE_KINDS) == ["bulb_scale", "gel", "root_tuber", "watery_fruit"]
    for name in NEW:
        assert M.material_for_name(name) is None, "the name map is the hand-written list: the new foods are not in it"


@pytest.mark.parametrize("name", sorted(NEW))
def test_a_new_preset_has_jiwoos_values_and_the_rest_of_its_base(name):
    base, values = NEW[name]
    m = M.PRESETS[name]
    assert m.name == name
    for field, want in values.items():
        assert getattr(m, field) == pytest.approx(want, rel=1e-12), field
    b = M.PRESETS[base]
    for field in ("viscosity", "board_friction", "contact_friction", "initiation_length", "relaxed_modulus", "relaxation_time", "knife_friction"):
        if field not in values:
            assert getattr(m, field) == getattr(b, field), field


@pytest.mark.parametrize("name", sorted(NEW))
def test_a_new_preset_is_under_the_solvers_pi_limit_at_the_default_dx(name):
    m = M.PRESETS[name]
    assert m.fracture_energy / (m.youngs_modulus * DX) <= SOLVER_PI_LIMIT


def test_the_luncheons_tensile_strength_is_jiwoos_and_not_e_over_10():
    m = M.PRESETS["luncheon"]
    assert m.tensile_strength == pytest.approx(0.2 * m.youngs_modulus), "measured failure 16 kPa at E 80 kPa"
    assert m.critical_opening == pytest.approx(2.0 * m.fracture_energy / m.tensile_strength)
    for name in ("potato", "garlic"):
        assert M.PRESETS[name].tensile_strength == pytest.approx(0.1 * M.PRESETS[name].youngs_modulus)


def _mutant(tmp_path, old, new):
    src = (REPO / "simfoundry" / "cutting" / "materials.py").read_text()
    assert src.count(old) == 1, old
    path = tmp_path / "materials_mutant.py"
    path.write_text(src.replace(old, new))
    spec = importlib.util.spec_from_file_location("materials_mutant", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_mutant_an_old_preset_changed_is_caught(tmp_path):
    mut = _mutant(tmp_path, 'ONION = _vegetable("onion", 1.8e6, 0.35, 1075.0, 451.0, 0.477)', 'ONION = _vegetable("onion", 1.8e6, 0.35, 1075.0, 450.0, 0.477)')
    assert repr(mut.PRESETS["onion"]) != OLD["onion"], "the snapshot check must fail it"


def test_mutant_a_new_value_changed_is_caught(tmp_path):
    mut = _mutant(tmp_path, "youngs_modulus=8.0e4, poisson_ratio=0.40", "youngs_modulus=8.5e4, poisson_ratio=0.40")
    assert mut.PRESETS["luncheon"].youngs_modulus != pytest.approx(NEW["luncheon"][1]["youngs_modulus"]), "the value check must fail it"
