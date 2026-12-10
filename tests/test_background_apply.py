# SPDX-License-Identifier: Apache-2.0
"""The background apply on the CPU (scripts/cutting/background_apply.py), with fakes that have the same attributes as the skybox and the
USD prims. A value the simulator clips, ignores or turns into NaN fails the apply (the read-back check). The 5c mesh is tinted through its
texture readers (a real PNG on disk here; the real USD is test_mesh_tint_usd.py). The GPU check is separate (the record's gpu_verified).
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts" / "cutting")]

import background_apply as BA  # noqa: E402
import backgrounds as BG  # noqa: E402


@pytest.fixture(autouse=True)
def _fresh_original_textures(monkeypatch):
    """Each test starts with no remembered original textures (the map is process state for the real run)."""
    monkeypatch.setattr(BA, "ORIGINAL_TEXTURES", {})


class FakeSkybox:
    def __init__(self):
        self.intensity = 2500.0
        self.color = [1.0, 1.0, 1.0]


class ClippingSkybox(FakeSkybox):
    @property
    def intensity(self):
        return min(self._i, 2000.0)

    @intensity.setter
    def intensity(self, value):
        self._i = value


class IgnoringSkybox(FakeSkybox):
    @property
    def color(self):
        return [1.0, 1.0, 1.0]

    @color.setter
    def color(self, value):
        pass


class NanSkybox(FakeSkybox):
    @property
    def intensity(self):
        return float("nan")

    @intensity.setter
    def intensity(self, value):
        pass


class FakeAsset:
    """An asset-valued attribute's value: a path and, when the stage resolved it, the file it resolves to."""

    def __init__(self, path, resolved=""):
        self.path = path
        self.resolvedPath = resolved


class FakeAttr:
    def __init__(self, value, connections=()):
        self.value = value
        self._connections = list(connections)

    def Set(self, value):
        self.value = value

    def Get(self):
        return self.value

    def GetConnections(self):
        return list(self._connections)


class FakePrim:
    def __init__(self, path, type_name="Shader", attrs=None):
        self.path = path
        self.type_name = type_name
        self.attrs = dict(attrs or {})

    def GetPath(self):
        return self.path

    def GetTypeName(self):
        return self.type_name

    def GetAttribute(self, name):
        return self.attrs.get(name)


class FakeStage:
    def __init__(self, prims):
        self.prims = {str(p.path): p for p in prims}

    def Traverse(self):
        return iter(self.prims.values())

    def GetPrimAtPath(self, path):
        return self.prims[str(path)]


def _draw(seed=4):
    return BG.draw_background(BG.background_static("kitchen_mesh"), seed)


def _png(path, rgb):
    arr = np.zeros((4, 5, 3), dtype=np.uint8)
    arr[...] = rgb
    arr[0, 0] = (200, 100, 50)  # a pixel that is not uniform, so a wrong tint shows
    Image.fromarray(arr).save(path)
    return arr


def _mesh_stage(tmp_path, *, texture=True, constant=(0.8, 0.8, 0.8)):
    """A surface fed by a texture reader (a real PNG) or by a constant colour, under a root like the scene's."""
    png = tmp_path / "basecolor.png"
    original = _png(png, (120, 130, 140))
    reader = FakePrim("/World/scene_0/mesh_background_0/material/basecolor", "Shader",
                      {"inputs:file": FakeAttr(FakeAsset("@./textures/basecolor.png@", str(png)))})
    surf_attrs = {"info:id": FakeAttr("UsdPreviewSurface"), "inputs:diffuseColor": FakeAttr(None, [])}
    if texture:
        surf_attrs["inputs:diffuseColor"] = FakeAttr(None, ["/World/scene_0/mesh_background_0/material/basecolor.outputs:rgb"])
    else:
        surf_attrs["inputs:diffuseColor"] = FakeAttr(constant)
    surface = FakePrim("/World/scene_0/mesh_background_0/material/surface", "Shader", surf_attrs)
    stage = FakeStage([surface, reader])
    return stage, png, original


# ---- the skybox ----

def test_a_skybox_that_shows_what_was_set_passes_and_returns_what_it_shows():
    lighting = _draw()["lighting"]
    read = BA.apply_skybox(FakeSkybox(), lighting)
    assert read["intensity"] == pytest.approx(lighting["intensity"], rel=1e-9)
    assert read["colour_rgb"] == pytest.approx(lighting["colour_rgb"], abs=1e-9)


def test_a_clipped_intensity_fails_the_read_back():
    with pytest.raises(BA.BackgroundApplyError, match="skybox intensity"):
        BA.apply_skybox(ClippingSkybox(), {"intensity": 2500.0, "colour_rgb": [1.0, 1.0, 1.0]})


def test_an_ignored_colour_fails_the_read_back():
    with pytest.raises(BA.BackgroundApplyError, match="skybox colour"):
        BA.apply_skybox(IgnoringSkybox(), {"intensity": 2500.0, "colour_rgb": [1.2, 0.8, 0.5]})


def test_a_non_finite_value_after_the_apply_fails():
    with pytest.raises(BA.BackgroundApplyError, match="not finite"):
        BA.apply_skybox(NanSkybox(), {"intensity": 2500.0, "colour_rgb": [1.0, 1.0, 1.0]})


def test_mutant_without_the_read_back_passes_the_clipped_skybox_and_the_real_apply_rejects_it(monkeypatch):
    real_apply = BA.apply_skybox

    def no_read_back(skybox, lighting):
        skybox.intensity = float(lighting["intensity"])
        skybox.color = [float(v) for v in lighting["colour_rgb"]]
        return {"intensity": float(lighting["intensity"]), "colour_rgb": list(lighting["colour_rgb"])}

    monkeypatch.setattr(BA, "apply_skybox", no_read_back)
    assert BA.apply_skybox(ClippingSkybox(), {"intensity": 2500.0, "colour_rgb": [1.0, 1.0, 1.0]})["intensity"] == 2500.0
    with pytest.raises(BA.BackgroundApplyError):
        real_apply(ClippingSkybox(), {"intensity": 2500.0, "colour_rgb": [1.0, 1.0, 1.0]})


# ---- the 5c mesh's surfaces ----

def test_the_surface_is_found_with_the_texture_reader_that_feeds_its_diffuse_colour(tmp_path):
    stage, _, _ = _mesh_stage(tmp_path)
    found = BA.mesh_surfaces(stage, "/World/scene_0/mesh_background_0")
    assert found == [{"surface": "/World/scene_0/mesh_background_0/material/surface",
                      "texture": "/World/scene_0/mesh_background_0/material/basecolor", "constant": None}]


def test_a_constant_diffuse_colour_is_found_as_a_constant(tmp_path):
    stage, _, _ = _mesh_stage(tmp_path, texture=False, constant=(0.5, 0.4, 0.3))
    assert BA.mesh_surfaces(stage, "/World/scene_0/mesh_background_0")[0]["constant"] == [0.5, 0.4, 0.3]


def test_a_root_with_no_surface_is_an_error_not_a_silent_skip(tmp_path):
    stage, _, _ = _mesh_stage(tmp_path)
    with pytest.raises(BA.BackgroundApplyError, match="no UsdPreviewSurface"):
        BA.mesh_surfaces(stage, "/World/scene_0/some_other_object")


def test_a_diffuse_colour_that_is_neither_texture_nor_value_is_an_error(tmp_path):
    stage, _, _ = _mesh_stage(tmp_path, texture=False, constant=None)
    with pytest.raises(BA.BackgroundApplyError, match="neither a texture nor a value"):
        BA.mesh_surfaces(stage, "/World/scene_0/mesh_background_0")


# ---- the tint: the texture reader's file becomes the tinted PNG, read back ----

def test_the_tinted_texture_is_the_original_times_the_tint_and_the_reader_shows_it(tmp_path):
    stage, png, original = _mesh_stage(tmp_path)
    tint = [1.0, 0.9, 0.8]
    record = BA.apply_mesh_tint(stage, "/World/scene_0/mesh_background_0", tint, tmp_path / "out", tag="t", layer_dir=tmp_path)
    tinted = np.asarray(Image.open(record[0]["tinted_png"]).convert("RGB")).astype(np.float64)
    expected = np.clip(np.round(original.astype(np.float64) * np.asarray(tint)), 0, 255)
    assert np.array_equal(tinted, expected)
    reader = stage.GetPrimAtPath("/World/scene_0/mesh_background_0/material/basecolor")
    assert reader.GetAttribute("inputs:file").Get() == record[0]["tinted_png"]
    assert record[0]["md5"] == BG.file_md5(record[0]["tinted_png"])


def test_every_episode_tints_the_original_not_the_previous_tinted_png(tmp_path):
    stage, _, original = _mesh_stage(tmp_path)
    BA.apply_mesh_tint(stage, "/World/scene_0/mesh_background_0", [0.5, 0.5, 0.5], tmp_path / "e1", tag="a", layer_dir=tmp_path)
    tint2 = [0.9, 0.9, 0.9]
    record = BA.apply_mesh_tint(stage, "/World/scene_0/mesh_background_0", tint2, tmp_path / "e2", tag="b", layer_dir=tmp_path)
    tinted = np.asarray(Image.open(record[0]["tinted_png"]).convert("RGB")).astype(np.float64)
    assert np.array_equal(tinted, np.clip(np.round(original.astype(np.float64) * 0.9), 0, 255))  # not 0.5 * 0.9


def test_mutant_tinting_the_last_tinted_png_is_caught_by_the_second_episode_check(tmp_path, monkeypatch):
    class NoMemory(dict):
        def setdefault(self, key, default):  # the mutant: the current file is the source every time
            return default

    stage, _, original = _mesh_stage(tmp_path)
    monkeypatch.setattr(BA, "ORIGINAL_TEXTURES", NoMemory())
    BA.apply_mesh_tint(stage, "/World/scene_0/mesh_background_0", [0.5, 0.5, 0.5], tmp_path / "e1", tag="a", layer_dir=tmp_path)
    record = BA.apply_mesh_tint(stage, "/World/scene_0/mesh_background_0", [0.9, 0.9, 0.9], tmp_path / "e2", tag="b", layer_dir=tmp_path)
    tinted = np.asarray(Image.open(record[0]["tinted_png"]).convert("RGB")).astype(np.float64)
    assert not np.array_equal(tinted, np.clip(np.round(original.astype(np.float64) * 0.9), 0, 255)), "the mutant must differ"


def test_a_reader_that_does_not_take_the_new_file_fails_the_read_back(tmp_path):
    class IgnoringAsset(FakeAttr):
        def Set(self, value):
            pass

    stage, _, _ = _mesh_stage(tmp_path)
    stage.GetPrimAtPath("/World/scene_0/mesh_background_0/material/basecolor").attrs["inputs:file"] = IgnoringAsset(
        FakeAsset("@./basecolor.png@", str(tmp_path / "basecolor.png")))
    with pytest.raises(BA.BackgroundApplyError, match="the reader shows"):
        BA.apply_mesh_tint(stage, "/World/scene_0/mesh_background_0", [0.9, 0.9, 0.9], tmp_path / "out", tag="x", layer_dir=tmp_path)


def test_a_constant_colour_is_multiplied_and_read_back(tmp_path):
    stage, _, _ = _mesh_stage(tmp_path, texture=False, constant=(0.5, 0.4, 0.3))
    record = BA.apply_mesh_tint(stage, "/World/scene_0/mesh_background_0", [1.0, 0.5, 2.0], tmp_path / "out", tag="c")
    assert record[0]["mode"] == "constant" and record[0]["colour"] == pytest.approx([0.5, 0.2, 0.6])


def test_a_texture_that_is_not_on_disk_fails(tmp_path):
    stage, png, _ = _mesh_stage(tmp_path)
    png.unlink()
    with pytest.raises(BA.BackgroundApplyError, match="not on disk"):
        BA.apply_mesh_tint(stage, "/World/scene_0/mesh_background_0", [0.9, 0.9, 0.9], tmp_path / "out", tag="x", layer_dir=tmp_path)


# ---- which background has a mesh ----

def test_the_mesh_root_is_the_objects_prim_for_the_kitchen_mesh_and_none_for_the_splat():
    scene = SimpleNamespace(object_registry=lambda kind, name: SimpleNamespace(prim_path="/World/scene_0/mesh_background_0"))
    assert BA.mesh_root(scene, "kitchen_mesh") == "/World/scene_0/mesh_background_0"
    assert BA.mesh_root(scene, "kitchen_p1") is None  # the splat replaces the mesh: the tint is not applicable


# ---- the whole apply ----

def test_apply_background_with_the_splat_marks_the_mesh_not_applicable(tmp_path):
    draw = _draw()
    read = BA.apply_background(draw, FakeSkybox(), None, None)
    assert read["mesh_tint"] is None and read["plate"] is None
    assert draw["applied"] == {"lighting": True, "mesh_hue": False, "plate": False}


def test_apply_background_with_the_mesh_tints_it_and_marks_it_applied(tmp_path):
    stage, _, _ = _mesh_stage(tmp_path)
    draw = _draw()
    read = BA.apply_background(draw, FakeSkybox(), stage, "/World/scene_0/mesh_background_0", out_dir=tmp_path / "out", layer_dir=tmp_path)
    assert read["mesh_tint"][0]["mode"] == "texture"
    assert draw["applied"] == {"lighting": True, "mesh_hue": True, "plate": False}


def test_apply_background_with_a_mesh_needs_the_stage_and_a_folder(tmp_path):
    with pytest.raises(BA.BackgroundApplyError, match="needs the stage"):
        BA.apply_background(_draw(), FakeSkybox(), None, "/World/scene_0/mesh_background_0")


# ---- the plate's texture ----

def test_the_plate_texture_is_the_written_png_read_back_by_path_and_md5(tmp_path):
    png = tmp_path / "plate.png"
    md5 = BG.write_plate_png(BG.plate_texture_params(9), png)
    prim = FakePrim("/World/plate/material", "Material", {"inputs:diffuse_texture": FakeAttr(str(png))})
    assert BA.plate_applies(prim, png, md5) == {"path": str(png), "md5": md5}


def test_a_plate_png_that_changed_after_it_was_written_fails(tmp_path):
    png = tmp_path / "plate.png"
    md5 = BG.write_plate_png(BG.plate_texture_params(9), png)
    png.write_bytes(png.read_bytes() + b"x")
    prim = FakePrim("/World/plate/material", "Material", {"inputs:diffuse_texture": FakeAttr("")})
    with pytest.raises(BA.BackgroundApplyError, match="changed after it was written"):
        BA.plate_applies(prim, png, md5)


def test_the_png_is_the_seed_s_pattern_and_the_same_for_the_same_seed(tmp_path):
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    assert BG.write_plate_png(BG.plate_texture_params(9), a) == BG.write_plate_png(BG.plate_texture_params(9), b)
    assert BG.write_plate_png(BG.plate_texture_params(10), b) != BG.write_plate_png(BG.plate_texture_params(9), a)


def test_the_lighting_read_back_matches_the_colour_the_draw_set_at_every_seed():
    for seed in range(20):
        draw = _draw(seed=seed)
        read = BA.apply_skybox(FakeSkybox(), draw["lighting"])
        assert read["colour_rgb"] == pytest.approx(draw["lighting"]["colour_rgb"], abs=1e-12)
