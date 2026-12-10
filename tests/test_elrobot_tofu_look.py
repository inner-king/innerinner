# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the tofu box's look (coder 2, 2026-11-14; the code lead's request). The flat look is the default: the P3 tofu's skin colour at
the P3 block's roughness, with no texture. The texture look keeps research 3's map. The two looks share the box, mass, collider and material
path, so a cut piece takes its parent's look. The runner takes its look from TOFU_LOOK, refuses a missing asset, and hands the cut colour to
the rule. The USD checks need pxr (usd-core in the simfoundry-editor env) and skip where it is missing."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
TWOARM = REPO / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import tofu_spec  # noqa: E402

from simfoundry.cutting import box_asset as ba  # noqa: E402
from simfoundry.cutting import render  # noqa: E402

RUNNER = (TWOARM / "episode_tofu.py").read_text(encoding="utf-8")


def test_the_looks_agree_between_the_asset_module_and_the_spec():
    assert ba.LOOKS == tuple(tofu_spec.LOOK_ASSETS) == ("flat", "texture")
    assert tofu_spec.DEFAULT_LOOK == "flat"
    assert tofu_spec.SPEC["asset_usd"] == tofu_spec.LOOK_ASSETS["flat"]
    assert tofu_spec.asset_usd() == tofu_spec.asset_usd("flat")
    assert tofu_spec.asset_usd("flat").endswith("tofu_box_flat/tofu_box.usda")
    assert tofu_spec.asset_usd("texture").endswith("tofu_box/tofu_box.usda")
    with pytest.raises(ValueError):
        tofu_spec.asset_usd("wood")


def test_the_flat_look_is_the_skin_colour_at_the_p3_roughness_with_no_texture():
    assert ba.look_material("flat") == {"look": "flat", "diffuse_rgb": [float(v) for v in render.SKIN_RGB], "roughness": 0.6,
                                        "texture": None}


def test_the_texture_look_names_the_map_beside_the_asset_at_its_own_roughness():
    assert ba.look_material("texture") == {"look": "texture", "diffuse_rgb": None, "roughness": 0.8, "texture": "tofu_block_Kd.png"}


def test_an_unknown_look_and_a_colour_on_the_texture_look_are_refused():
    with pytest.raises(ValueError):
        ba.look_material("wood")
    with pytest.raises(ValueError):
        ba.look_material("texture", diffuse_rgb=(0.5, 0.5, 0.5))
    assert ba.look_material("flat", diffuse_rgb=(0.1, 0.2, 0.3))["diffuse_rgb"] == [0.1, 0.2, 0.3]


def test_the_runner_takes_its_look_from_the_environment_and_refuses_a_missing_asset():
    assert 'TOFU_LOOK = os.environ.get("TOFU_LOOK", tofu_spec.DEFAULT_LOOK)' in RUNNER
    assert "TOFU_USD = tofu_spec.asset_usd(TOFU_LOOK)" in RUNNER
    assert 'raise SystemExit(f"refused: the box asset of look {TOFU_LOOK!r} is missing: {TOFU_USD}")' in RUNNER
    assert 'tofu_spec.SPEC["asset_usd"]' not in RUNNER  # the box's path comes from its look, not from the spec's default


def test_the_runner_hands_the_cut_colour_to_the_rule_and_records_the_material():
    assert "from simfoundry.cutting.render import CUT_RGB" in RUNNER
    assert "rule.configure(interior_color=tuple(float(v) for v in CUT_RGB))" in RUNNER
    assert '"tofu_material": TOFU_MATERIAL' in RUNNER
    assert np.allclose(np.asarray(render.CUT_RGB) * 255.0, [238, 233, 223])  # the agreed cut colour; the runner reads it, it is not retyped
    assert np.allclose(np.asarray(render.SKIN_RGB) * 255.0, [229, 221, 211])


def _write(base, look):
    """The look's asset written under base/<look>; returns (the stage, the .usda path)."""
    pytest.importorskip("pxr")
    from pxr import Usd

    base.mkdir(parents=True, exist_ok=True)
    texture = base / "src_texture.png"
    texture.write_bytes(b"\x89PNG-test")
    path = ba.write_box_usd(base / look / "tofu_box.usda", texture_src=texture if look == "texture" else None, look=look)
    return Usd.Stage.Open(path), Path(path)


def test_the_flat_asset_has_the_skin_colour_at_the_p3_roughness_and_no_texture(tmp_path):
    stage, path = _write(tmp_path, "flat")
    from pxr import UsdShade

    shader = UsdShade.Shader(stage.GetPrimAtPath("/tofu_box/Looks/tofu/Shader"))
    colour = shader.GetInput("diffuse_color_constant").Get()
    assert [colour[0], colour[1], colour[2]] == pytest.approx([float(v) for v in render.SKIN_RGB], abs=1e-6)
    assert shader.GetInput("reflection_roughness_constant").Get() == pytest.approx(0.6)
    assert "diffuse_texture" not in [i.GetBaseName() for i in shader.GetInputs()]
    assert sorted(p.name for p in path.parent.iterdir()) == ["tofu_box.usda"]  # no texture beside the flat asset


def test_the_texture_asset_points_at_the_map_beside_it_at_its_roughness(tmp_path):
    stage, path = _write(tmp_path, "texture")
    from pxr import UsdShade

    shader = UsdShade.Shader(stage.GetPrimAtPath("/tofu_box/Looks/tofu/Shader"))
    assert shader.GetInput("diffuse_texture").Get().path == "./" + ba.TOFU_TEXTURE_NAME
    assert (path.parent / ba.TOFU_TEXTURE_NAME).exists()
    assert shader.GetInput("reflection_roughness_constant").Get() == pytest.approx(0.8)


def _geometry(stage):
    from pxr import UsdGeom, UsdPhysics

    vis = UsdGeom.Mesh(stage.GetPrimAtPath("/tofu_box/base_link/visuals/block"))
    col = UsdGeom.Mesh(stage.GetPrimAtPath("/tofu_box/base_link/collisions/block"))
    return {"visual": (np.asarray(vis.GetPointsAttr().Get(), dtype=float), list(vis.GetFaceVertexCountsAttr().Get()),
                       list(vis.GetFaceVertexIndicesAttr().Get())),
            "collider": (np.asarray(col.GetPointsAttr().Get(), dtype=float), list(col.GetFaceVertexCountsAttr().Get()),
                         list(col.GetFaceVertexIndicesAttr().Get())),
            "mass": float(UsdPhysics.MassAPI(stage.GetPrimAtPath("/tofu_box/base_link")).GetMassAttr().Get()),
            "category": stage.GetPrimAtPath("/tofu_box").GetAttribute("ig:category").Get()}


def test_both_looks_have_the_same_box_collider_mass_and_category_at_the_p3_size(tmp_path):
    flat, _ = _write(tmp_path, "flat")
    texture, _ = _write(tmp_path, "texture")
    a, b = _geometry(flat), _geometry(texture)
    for key in ("visual", "collider"):
        assert np.array_equal(a[key][0], b[key][0]) and a[key][1:] == b[key][1:], key
    assert a["mass"] == b["mass"] == pytest.approx(ba.TOFU_MASS_KG)
    assert a["category"] == b["category"] == "tofu"
    extent = a["visual"][0].max(axis=0) - a["visual"][0].min(axis=0)
    assert extent == pytest.approx(list(ba.TOFU_SIZE_M), rel=1e-5)  # 96.3 x 91.8 x 30 mm


def test_the_visual_mesh_binds_the_skin_material_at_the_path_a_cut_piece_references(tmp_path):
    pytest.importorskip("pxr")
    from pxr import UsdShade

    for look in ("flat", "texture"):
        stage, _ = _write(tmp_path, look)
        mesh = stage.GetPrimAtPath("/tofu_box/base_link/visuals/block")
        assert str(UsdShade.MaterialBindingAPI(mesh).GetDirectBinding().GetMaterialPath()) == "/tofu_box/Looks/tofu", look


def test_the_flat_asset_reads_as_a_cuttable_source(tmp_path):
    pytest.importorskip("pxr")
    from simfoundry.cutting import usd_io

    _, path = _write(tmp_path, "flat")
    source, _info = usd_io.read_source(path)
    assert len(source.visuals) == 1 and len(source.hulls) == 1


def test_the_texture_look_writes_the_same_bytes_as_the_asset_built_before(tmp_path):
    """The old look is unchanged: the texture look reproduces the texture asset built on 2026-11-13, byte for byte."""
    existing = Path(tofu_spec.LOOK_ASSETS["texture"])
    if not existing.exists():
        pytest.skip("the texture asset is not built on this machine")
    _, path = _write(tmp_path, "texture")
    assert path.read_bytes() == existing.read_bytes()


def test_the_build_script_writes_the_flat_look_by_default_and_needs_a_folder_for_the_texture(tmp_path):
    pytest.importorskip("pxr")
    spec = importlib.util.spec_from_file_location("build_tofu_box", TWOARM / "build_tofu_box.py")
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    assert build.main([str(tmp_path / "flat_out")]) == 0
    assert sorted(p.name for p in (tmp_path / "flat_out").iterdir()) == ["tofu_box.usda"]  # the flat look carries no texture
    with pytest.raises(SystemExit):
        build.main(["--look", "texture"])  # the texture asset is not rebuilt by default: argparse refuses without a folder
