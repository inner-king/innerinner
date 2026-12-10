"""논문 그림 (오브젝트 합성) 패널: Hunyuan3D-2.1 메쉬(glb)를 회색 형상 · 질감 · 점유 격자(복셀)로 렌더. Mac Blender.
  blender -b -P scen_render/paper_fig/render_mesh.py -- <glb> <out_prefix> [--voxel 0.04]
출력: <out_prefix>_tex.png, _shape.png, _vox.png (투명 배경 600×600)
"""
import math
import sys

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
glb, pre = argv[0], argv[1]
vox = float(argv[argv.index("--voxel") + 1]) if "--voxel" in argv else 0.04

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
bpy.ops.import_scene.gltf(filepath=glb)
objs = [o for o in sc.objects if o.type == "MESH"]
for o in objs: o.select_set(True)
bpy.context.view_layer.objects.active = objs[0]
if len(objs) > 1: bpy.ops.object.join()
ob = bpy.context.view_layer.objects.active
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
bb = [ob.matrix_world @ Vector(c) for c in ob.bound_box]
lo = Vector([min(v[i] for v in bb) for i in range(3)]); hi = Vector([max(v[i] for v in bb) for i in range(3)])
s = 1.0 / max(hi - lo)
ob.location = -(lo + hi) / 2 * s; ob.scale = (s, s, s)
bpy.ops.object.transform_apply(location=True, scale=True)
print("bbox (norm)", [round(x * s, 3) for x in (hi - lo)])

cam_d = bpy.data.cameras.new("c"); cam_d.lens = 50
cam = bpy.data.objects.new("c", cam_d); sc.collection.objects.link(cam); sc.camera = cam
el, az, r = math.radians(30), math.radians(35), 2.9
cam.location = (r * math.cos(el) * math.sin(az), -r * math.cos(el) * math.cos(az), r * math.sin(el))
d = -cam.location; cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
for name, rot, en in [("k", (50, 10, 30), 3.0), ("f", (60, -20, -120), 1.0)]:
    ld = bpy.data.lights.new(name, "SUN"); ld.energy = en
    lo_ = bpy.data.objects.new(name, ld); lo_.rotation_euler = [math.radians(a) for a in rot]; sc.collection.objects.link(lo_)
w = bpy.data.worlds.new("w"); w.use_nodes = True; w.node_tree.nodes["Background"].inputs[1].default_value = 0.8; sc.world = w
sc.render.engine = "CYCLES"; sc.cycles.samples = 48; sc.cycles.use_denoising = True
try:
    sc.cycles.device = "GPU"
    bpy.context.preferences.addons["cycles"].preferences.compute_device_type = "METAL"
except Exception:
    pass
sc.render.film_transparent = True; sc.render.resolution_x = sc.render.resolution_y = 600
sc.view_settings.view_transform = "Standard"


def grey(name, rgb):
    m = bpy.data.materials.new(name); m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]; p.inputs["Base Color"].default_value = (*rgb, 1); p.inputs["Roughness"].default_value = 0.6
    return m


def shot(tag):
    sc.render.filepath = f"{pre}_{tag}.png"; bpy.ops.render.render(write_still=True)


tex = [s_ for s_ in ob.data.materials]
shot("tex")
ob.data.materials.clear(); ob.data.materials.append(grey("g", (0.72, 0.72, 0.72))); shot("shape")
mod = ob.modifiers.new("v", "REMESH"); mod.mode = "BLOCKS"; mod.octree_depth = max(3, round(math.log2(1 / vox)))
mod.use_remove_disconnected = False
ob.data.materials.clear(); ob.data.materials.append(grey("b", (0.33, 0.47, 0.70))); shot("vox")
print("done", pre)
