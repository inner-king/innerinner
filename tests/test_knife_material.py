# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Focused CPU tests for opt-in runtime knife visual material overrides (scripts/cutting/knife_material.py)."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "scripts" / "cutting"), str(REPO / "scripts" / "cutting" / "policy")]

import knife_material as KM  # noqa: E402

SEED902_NPZ = Path(
    (os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/one_arm_elrobot/dice_runner/evals/eval_ab2b39b_kitchen_mesh_v5b_visual_ab587427/chunk_00900/ep_00902.npz'
)
)


class _FakeAttr:
    def __init__(self, value=None):
        self._value = value
        self.connected = None

    def Set(self, value):
        self._value = value

    def Get(self):
        return self._value

    def ConnectToSource(self, src):
        self.connected = src


class _FakePrim:
    def __init__(self, path, valid=True, *, is_mesh=True, has_collision_api=False, purpose="default"):
        self._path = str(path)
        self._valid = valid
        self.is_mesh = is_mesh
        self.has_collision_api = has_collision_api
        self.purpose = purpose
        self.bound_material = None
        self.binding_strength = None
        self.touched = False

    def GetPath(self):
        return self._path

    def IsValid(self):
        return self._valid

    def IsA(self, schema):
        return schema == "Mesh" and self.is_mesh

    def HasAPI(self, api):
        return api == "CollisionAPI" and self.has_collision_api


class _FakeMaterial:
    def __init__(self, path):
        self._path = str(path)
        self.outputs = {}

    def GetPath(self):
        return self._path

    def CreateSurfaceOutput(self, render_context=""):
        key = f"surface:{render_context}"
        self.outputs[key] = _FakeAttr()
        return self.outputs[key]

    def CreateDisplacementOutput(self, render_context=""):
        key = f"displacement:{render_context}"
        self.outputs[key] = _FakeAttr()
        return self.outputs[key]

    def CreateVolumeOutput(self, render_context=""):
        key = f"volume:{render_context}"
        self.outputs[key] = _FakeAttr()
        return self.outputs[key]


class _FakeShader:
    def __init__(self, path, corrupt=None):
        self._path = str(path)
        self.source_asset = None
        self.sub_id = None
        self.shader_id = None
        self.inputs = {}
        self.outputs = {}
        self._corrupt = corrupt or {}

    def SetSourceAsset(self, asset, ctx):
        self.source_asset = (asset, ctx)

    def SetSourceAssetSubIdentifier(self, sub_id, ctx):
        self.sub_id = (sub_id, ctx)

    def CreateIdAttr(self, shader_id):
        self.shader_id = shader_id

    def CreateInput(self, name, _vtype):
        attr = _FakeAttr()
        self.inputs[name] = attr
        return attr

    def GetInput(self, name):
        if name in self._corrupt:
            return _FakeAttr(self._corrupt[name])
        return self.inputs[name]

    def CreateOutput(self, name, _vtype):
        out = f"{self._path}.outputs:{name}"
        self.outputs[name] = out
        return out


class _FakeStage:
    def __init__(self, prim_paths, *, ignore_bind=False, corrupt_shader=None):
        self.prims = {p: _FakePrim(p) for p in prim_paths}
        self.materials = {}
        self.shaders = {}
        self.ignore_bind = ignore_bind
        self.corrupt_shader = corrupt_shader or {}

    def GetPrimAtPath(self, path):
        return self.prims.get(str(path), _FakePrim(path, valid=False))


def _fake_pxr(stage):
    class _MaterialAPI:
        @staticmethod
        def Define(st, path):
            mat = _FakeMaterial(path)
            st.materials[str(path)] = mat
            return mat

    class _ShaderAPI:
        @staticmethod
        def Define(st, path):
            sh = _FakeShader(path, corrupt=st.corrupt_shader.get(str(path)))
            st.shaders[str(path)] = sh
            return sh

    class _BindingAPI:
        def __init__(self, prim):
            self.prim = prim

        @classmethod
        def Apply(cls, prim):
            return cls(prim)

        def Bind(self, material, bindingStrength=None):
            self.prim.touched = True
            if not stage.ignore_bind:
                self.prim.bound_material = material
                self.prim.binding_strength = bindingStrength

        def ComputeBoundMaterial(self):
            return self.prim.bound_material, None

    gf = SimpleNamespace(Vec3f=lambda r, g, b: (float(r), float(g), float(b)))
    sdf = SimpleNamespace(
        AssetPath=lambda p: str(p),
        ValueTypeNames=SimpleNamespace(Color3f="color3f", Float="float", Token="token"),
    )
    usd_shade = SimpleNamespace(
        Material=_MaterialAPI,
        Shader=_ShaderAPI,
        MaterialBindingAPI=_BindingAPI,
        Tokens=SimpleNamespace(strongerThanDescendants="strongerThanDescendants"),
    )
    return {
        "Gf": gf,
        "Sdf": sdf,
        "Usd": SimpleNamespace(
            PrimRange=lambda root: [
                p for path, p in stage.prims.items()
                if path == root.GetPath() or path.startswith(root.GetPath() + "/")
            ]
        ),
        "UsdGeom": SimpleNamespace(
            Mesh="Mesh",
            Tokens=SimpleNamespace(guide="guide", proxy="proxy", default_="default"),
            Imageable=lambda prim: SimpleNamespace(ComputePurpose=lambda: prim.purpose),
        ),
        "UsdPhysics": SimpleNamespace(CollisionAPI="CollisionAPI"),
        "UsdShade": usd_shade,
    }


def _knife_stage(*, include_handle=True, ignore_bind=False, corrupt_shader=None):
    root = "/World/scene_0/knife"
    paths = [
        f"{root}/knife_wrist_link/visuals/blade",
        f"{root}/knife_wrist_link/visuals/bolster",
        f"{root}/knife_wrist_link/collisions/blade",
        f"{root}/knife_wrist_link/collisions/bolster",
        f"{root}/knife_wrist_link/collisions/handle",
    ]
    if include_handle:
        paths.append(f"{root}/knife_wrist_link/visuals/handle")
    return _FakeStage(paths, ignore_bind=ignore_bind, corrupt_shader=corrupt_shader)


def test_realistic_stainless_binds_visual_meshes_only_and_leaves_collisions_untouched():
    stage = _knife_stage()
    rec = KM.apply_knife_material(stage, "/World/scene_0/knife", "realistic_stainless", pxr_modules=_fake_pxr(stage))

    assert json.loads(json.dumps(rec)) == rec
    assert rec["preset"] == "realistic_stainless"
    assert rec["mode"] == "runtime_usd_override"
    assert rec["gpu_verified"] is False
    assert set(rec["parts"]) == {"blade", "bolster", "handle"}

    for part in ("blade", "bolster", "handle"):
        vis = stage.prims[f"/World/scene_0/knife/knife_wrist_link/visuals/{part}"]
        col = stage.prims[f"/World/scene_0/knife/knife_wrist_link/collisions/{part}"]
        mat_path = f"/World/scene_0/knife/Looks/RuntimeOverride_realistic_stainless/{part}"
        assert vis.bound_material.GetPath() == mat_path
        assert vis.binding_strength == "strongerThanDescendants"
        assert col.touched is False and col.bound_material is None

        mdl = stage.shaders[f"{mat_path}/Shader"]
        prev = stage.shaders[f"{mat_path}/Preview"]
        assert mdl.source_asset == ("OmniPBR.mdl", "mdl")
        assert mdl.sub_id == ("OmniPBR", "mdl")
        assert mdl.inputs["metallic_texture_influence"].Get() == 0.0
        assert mdl.inputs["reflection_roughness_texture_influence"].Get() == 0.0
        assert prev.shader_id == "UsdPreviewSurface"

    blade_rb = rec["parts"]["blade"]["read_back"]
    bolster_rb = rec["parts"]["bolster"]["read_back"]
    handle_rb = rec["parts"]["handle"]["read_back"]
    assert blade_rb["metallic_constant"] == 1.0 and blade_rb["reflection_roughness_constant"] < 0.3
    assert bolster_rb["metallic_constant"] == 1.0 and bolster_rb["reflection_roughness_constant"] < 0.3
    assert handle_rb["metallic_constant"] == 0.0 and handle_rb["reflection_roughness_constant"] >= 0.45
    assert all(c < 0.1 for c in handle_rb["diffuse_color_constant"])


def test_missing_visual_prim_unknown_preset_and_readback_mismatch_raise():
    stage = _knife_stage()
    with pytest.raises(KM.KnifeMaterialError, match="unknown knife material preset"):
        KM.apply_knife_material(stage, "/World/scene_0/knife", "gold_plated", pxr_modules=_fake_pxr(stage))

    missing_stage = _knife_stage(include_handle=False)
    with pytest.raises(KM.KnifeMaterialError, match="visuals/handle"):
        KM.apply_knife_material(missing_stage, "/World/scene_0/knife", "realistic_stainless", pxr_modules=_fake_pxr(missing_stage))

    no_bind_stage = _knife_stage(ignore_bind=True)
    with pytest.raises(KM.KnifeMaterialError, match="bound material reads back"):
        KM.apply_knife_material(no_bind_stage, "/World/scene_0/knife", "realistic_stainless", pxr_modules=_fake_pxr(no_bind_stage))

    bad_val_stage = _knife_stage(
        corrupt_shader={"/World/scene_0/knife/Looks/RuntimeOverride_realistic_stainless/blade/Shader": {"metallic_constant": float("nan")}}
    )
    with pytest.raises(KM.KnifeMaterialError, match="not finite"):
        KM.apply_knife_material(bad_val_stage, "/World/scene_0/knife", "realistic_stainless", pxr_modules=_fake_pxr(bad_val_stage))


def test_setup_args_omits_default_and_cli_refuses_franka_knife_material():
    import tofu_policy_episodes as TPE

    default_args = SimpleNamespace(visual_background="none", knife_material=None, robot="elrobot")
    assert "knife_material" not in TPE.setup_args(default_args)

    opt_in_args = SimpleNamespace(visual_background="none", knife_material="realistic_stainless", robot="elrobot")
    assert TPE.setup_args(opt_in_args)["knife_material"] == "realistic_stainless"

    proc = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "cutting" / "tofu_policy_episodes.py"),
         "--out", "/tmp/unused_knife_mat_test", "--knife-material", "realistic_stainless"],
        capture_output=True, text=True, check=False,
        env=dict(os.environ, PYTHONPATH=str(REPO)),
    )
    assert proc.returncode == 2
    assert "--knife-material needs --robot elrobot" in proc.stderr


def test_v5b_usd_unchanged_and_seed902_replay_compatible():
    pytest.importorskip("torch")
    import elrobot_knife as EK
    import replay_server as RS

    v5b = EK.get("v5b_visual")
    if Path(v5b["usd"]["path"]).is_file():
        assert EK.check_file(v5b["usd"], "v5b USD") == v5b["usd"]["sha256"]

    if SEED902_NPZ.is_file():
        cmd, demo, _sha = RS.load_episode(SEED902_NPZ)
        assert cmd.shape == (300, 7) and demo.shape == (300, 7)
        with np.load(SEED902_NPZ) as z:
            pt = np.asarray(z["policy_target"], np.float32)
        assert np.array_equal(cmd[1:], pt[:-1])


def _robot_stage(*, include_visuals=True, ignore_bind=False, corrupt_shader=None):
    stage = _FakeStage([], ignore_bind=ignore_bind, corrupt_shader=corrupt_shader)
    root = "/World/scene_0/robot0"
    prims = [
        _FakePrim(root, is_mesh=False),
        _FakePrim(f"{root}/base_link/collisions/base_link_col_0", is_mesh=True, has_collision_api=True, purpose="guide"),
        _FakePrim(f"{root}/Joint_01_1/collisions/Joint_01_1_col_0", is_mesh=True, has_collision_api=False, purpose="default"),
        _FakePrim(f"{root}/Joint_01_1/visuals/helper_guide", is_mesh=True, has_collision_api=False, purpose="guide"),
        _FakePrim(f"{root}/Joint_01_1/visuals/collider_with_api", is_mesh=True, has_collision_api=True, purpose="default"),
        _FakePrim("/World/scene_0/robot0_other/base_link/visuals/base_link", is_mesh=True),
        _FakePrim("/World/scene_0/knife/knife_wrist_link/visuals/blade", is_mesh=True),
    ]
    if include_visuals:
        prims.extend([
            _FakePrim(f"{root}/base_link/visuals/base_link", is_mesh=True),
            _FakePrim(f"{root}/ST3215_1_v1_1/visuals/ST3215_1_v1_1", is_mesh=True),
            _FakePrim(f"{root}/Gripper_Jaw_01_v1_1/visuals/Gripper_Jaw_01_v1_1", is_mesh=True),
        ])
    stage.prims = {p.GetPath(): p for p in prims}
    return stage


def test_white_painted_binds_robot_visual_meshes_only_and_leaves_collisions_and_other_objects_untouched():
    stage = _robot_stage()
    rec = KM.apply_robot_material(stage, "/World/scene_0/robot0", "white_painted", pxr_modules=_fake_pxr(stage))

    assert json.loads(json.dumps(rec)) == rec
    assert rec["preset"] == "white_painted"
    assert rec["mode"] == "runtime_usd_override"
    assert rec["gpu_verified"] is False
    assert rec["mesh_count"] == 3
    expected_mat = "/World/scene_0/robot0/Looks/RuntimeOverride_white_painted/body"
    assert rec["material"] == expected_mat
    assert set(rec["meshes"]) == {
        "/World/scene_0/robot0/base_link/visuals/base_link",
        "/World/scene_0/robot0/ST3215_1_v1_1/visuals/ST3215_1_v1_1",
        "/World/scene_0/robot0/Gripper_Jaw_01_v1_1/visuals/Gripper_Jaw_01_v1_1",
    }

    for path in rec["meshes"]:
        p = stage.prims[path]
        assert p.bound_material.GetPath() == expected_mat
        assert p.binding_strength == "strongerThanDescendants"

    for untouched in (
        "/World/scene_0/robot0/base_link/collisions/base_link_col_0",
        "/World/scene_0/robot0/Joint_01_1/collisions/Joint_01_1_col_0",
        "/World/scene_0/robot0/Joint_01_1/visuals/helper_guide",
        "/World/scene_0/robot0/Joint_01_1/visuals/collider_with_api",
        "/World/scene_0/robot0_other/base_link/visuals/base_link",
        "/World/scene_0/knife/knife_wrist_link/visuals/blade",
    ):
        p = stage.prims[untouched]
        assert p.touched is False and p.bound_material is None, untouched

    rb = rec["read_back"]
    assert rb["metallic_constant"] == 0.0
    assert 0.8 <= rb["diffuse_color_constant"][0] <= 0.95
    assert rb["diffuse_color_constant"][0] == rb["diffuse_color_constant"][1] == rb["diffuse_color_constant"][2]
    assert 0.15 <= rb["reflection_roughness_constant"] <= 0.45
    assert rb["metallic_texture_influence"] == 0.0
    assert rb["reflection_roughness_texture_influence"] == 0.0


def test_robot_material_errors_on_unknown_preset_missing_root_empty_visuals_and_bad_readback():
    stage = _robot_stage()
    with pytest.raises(KM.KnifeMaterialError, match="unknown robot material preset"):
        KM.apply_robot_material(stage, "/World/scene_0/robot0", "chrome", pxr_modules=_fake_pxr(stage))

    with pytest.raises(KM.KnifeMaterialError, match="robot prim not found"):
        KM.apply_robot_material(stage, "/World/scene_0/missing_robot", "white_painted", pxr_modules=_fake_pxr(stage))

    empty_stage = _robot_stage(include_visuals=False)
    with pytest.raises(KM.KnifeMaterialError, match="no visual mesh prims"):
        KM.apply_robot_material(empty_stage, "/World/scene_0/robot0", "white_painted", pxr_modules=_fake_pxr(empty_stage))

    no_bind_stage = _robot_stage(ignore_bind=True)
    with pytest.raises(KM.KnifeMaterialError, match="bound material reads back"):
        KM.apply_robot_material(no_bind_stage, "/World/scene_0/robot0", "white_painted", pxr_modules=_fake_pxr(no_bind_stage))

    bad_stage = _robot_stage(
        corrupt_shader={"/World/scene_0/robot0/Looks/RuntimeOverride_white_painted/body/Shader": {"reflection_roughness_constant": float("inf")}}
    )
    with pytest.raises(KM.KnifeMaterialError, match="not finite"):
        KM.apply_robot_material(bad_stage, "/World/scene_0/robot0", "white_painted", pxr_modules=_fake_pxr(bad_stage))


def test_robot_material_default_omitted_and_franka_refused():
    import tofu_policy_episodes as TPE

    default_args = SimpleNamespace(visual_background="none", knife_material=None, robot_material=None, robot="elrobot")
    assert "robot_material" not in TPE.setup_args(default_args)

    opt_in_args = SimpleNamespace(visual_background="none", knife_material=None, robot_material="white_painted", robot="elrobot")
    assert TPE.setup_args(opt_in_args)["robot_material"] == "white_painted"

    proc = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "cutting" / "tofu_policy_episodes.py"),
         "--out", "/tmp/unused_robot_mat_test", "--robot-material", "white_painted"],
        capture_output=True, text=True, check=False,
        env=dict(os.environ, PYTHONPATH=str(REPO)),
    )
    assert proc.returncode == 2
    assert "--robot-material needs --robot elrobot" in proc.stderr
