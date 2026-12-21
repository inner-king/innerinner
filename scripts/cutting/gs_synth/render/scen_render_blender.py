"""[ours] 두부 썰기 녹화본(static/scenrec/<id>) → 레이 추적 영상 + Mac 에서 바로 여는 3D(USDZ). Mac Blender(Cycles, Metal)에서 돌림.

  blender -b -P render/scen_render_blender.py -- --scen <scenrec>/tofu_slice4_01 --assets <assets> \
          --out <out>/tofu_slice4_01 --mode video|usdz|test [--view oblique] [--spp 64] [--frames 1-583] [--urdf … --knife …]

입력 : <scen>/parts.trp(입자 · 조각, innercut_rec.py) · <scen>/traj.json(관절 Q 60 Hz) · scenrec/index.json(칼 grasp_R · origin)
       URDF norma-core/hardware/elrobot/simulation/elrobot_follower.urdf(콘솔과 같은 것) · 칼 static/models/knife_real.glb
       <assets>(synth/scen_assets.py, 콘솔 가우시안 k1207_sfm 에서 구움): bg_<view>.png · env.hdr · surf.npz · views.json
출력 : video → <out>/video/<id>_<view>.mp4 (1280×720, 30 fps, 1배속 19.4 s): Cycles 로 로봇 · 칼 · 두부를 그리고(필름 투명),
               가우시안 표면 높이 지도를 그림자 받이(shadow catcher: 그림자 + 뒤에 있는 것 가림)로, env.hdr 을 빛으로 → bg 위에 합성
       usdz  → <out>/3d/<id>.usdz (15 fps): 로봇 관절 · 칼 · 두부 겉면(프레임마다) · 부엌 바닥(높이 지도 + 가우시안 색 텍스처)
두부 겉면: 프레임마다 입자(약 3.5만, 간격 1.5 mm)를 조각별로 Points to Volume(반지름 1.2 × 간격) → Volume to Mesh.
좌표: 로봇 베이스(z 위, m) = Blender 월드.
"""
import argparse
import gzip
import json
import math
import os
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = Path(__file__).resolve().parent
# 로봇 URDF(+ assets/*.stl)와 칼 glb 는 1 MB 넘는 파일이라 저장소에 없음 → 환경 변수 또는 --urdf / --knife (README 「자산」)
URDF = Path(os.environ.get("ELROBOT_URDF", "norma-core/hardware/elrobot/simulation/elrobot_follower.urdf"))
KNIFE_GLB = Path(os.environ.get("KNIFE_GLB", "assets_ext/knife_real.glb"))
ARM = [f"rev_motor_0{i}" for i in range(1, 8)]
GRIP_Q = math.radians(77.58)   # J8: 칼 손잡이(실제 glb 두께 19.6 mm)를 턱 두 개가 맞닿게 쥔 자세 = 실제 손목 녹화에서 잰 77.58°(wrist_knife_check.py). 녹화본 Q 에는 J8 이 없음. 옛 0.25 는 턱 사이 44 mm 로 벌어져 손잡이에 안 닿았음(12-11)


# ---------------------------------------------------------------- 녹화본 풀기 (innercut_rec.py encode 의 역)
def load_trp(path):
    b = open(path, "rb").read()
    assert b[:4] == b"TRP1"
    N, nf, fps, chunk, nc = struct.unpack_from("<5I", b, 4)
    scale, *origin = struct.unpack_from("<4f", b, 24)
    o = 40; pieces = np.frombuffer(b, np.uint8, nf, o); o += nf; o += (-o) % 4
    off = np.frombuffer(b, np.uint32, nc + 1, o)
    return dict(b=b, N=N, nf=nf, fps=fps, chunk=chunk, nc=nc, scale=scale, origin=np.array(origin, np.float32), off=off, pieces=pieces)


def decode_chunk(r, c):
    raw = np.frombuffer(gzip.decompress(r["b"][r["off"][c]:r["off"][c + 1]]), np.uint8)
    N = r["N"]; M = 3 * N; F = min(r["chunk"], r["nf"] - c * r["chunk"])
    lo = raw[:F * M]; hi = raw[F * M:2 * F * M]; o = 2 * F * M
    o += F * M                                                              # 법선 차분(안 씀)
    pc = raw[o:o + F * N]
    d = (lo.astype(np.uint16) | (hi.astype(np.uint16) << 8)).view(np.int16).reshape(F, 3, N).astype(np.int32)
    q = np.empty_like(d)
    q[0] = np.cumsum(d[0], axis=1)                                          # 첫 프레임: 입자 순서 따라 공간 차분
    for f in range(1, F): q[f] = q[f - 1] + d[f]                            # 나머지: 앞 프레임과 시간 차분
    q = ((q + 32768) % 65536 - 32768).astype(np.int16)                      # int16 감김
    P = q.astype(np.float32).transpose(0, 2, 1) * r["scale"] + r["origin"]  # F × N × 3 (m)
    pcs = np.cumsum(pc.reshape(F, N).astype(np.int32), axis=0) % 256       # 조각 번호(시간 차분)
    return P, pcs.astype(np.uint8)


# ---------------------------------------------------------------- 장면
def mat(name, color, rough=0.5, metal=0.0, sss=0.0, alpha=1.0):
    m = bpy.data.materials.new(name); m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*color, 1.0); p.inputs["Roughness"].default_value = rough; p.inputs["Metallic"].default_value = metal
    if sss:
        p.inputs["Subsurface Weight"].default_value = sss
        p.inputs["Subsurface Radius"].default_value = (0.004, 0.0035, 0.0025)
        p.inputs["Subsurface Scale"].default_value = 1.0
    return m


def rpy_matrix(xyz, rpy):
    r, p, y = rpy
    R = Matrix.Rotation(y, 4, "Z") @ Matrix.Rotation(p, 4, "Y") @ Matrix.Rotation(r, 4, "X")
    return Matrix.Translation(Vector(xyz)) @ R


def build_robot(col):
    root = ET.parse(URDF).getroot()
    f3 = lambda s, d="0 0 0": [float(v) for v in (s or d).split()]   # noqa: E731
    mats = {}
    for m in root.findall("material"):
        c = m.find("color"); rgba = f3(c.get("rgba")) if c is not None else [0.8, 0.8, 0.8, 1]
        dark = sum(rgba[:3]) < 0.6
        mats[m.get("name")] = mat("urdf_" + m.get("name"), (0.02, 0.02, 0.022) if dark else (0.80, 0.80, 0.78), rough=0.45 if dark else 0.55)
    links = {}
    for L in root.findall("link"):
        e = bpy.data.objects.new("L_" + L.get("name"), None); e.empty_display_size = 0.01; col.objects.link(e); links[L.get("name")] = e
        for vis in L.findall("visual"):
            g = vis.find("geometry/mesh")
            if g is None: continue
            fn = URDF.parent / g.get("filename"); sc = f3(g.get("scale"), "1 1 1")
            bpy.ops.wm.stl_import(filepath=str(fn))
            ob = bpy.context.selected_objects[0]; ob.name = f"V_{L.get('name')}"
            for c in ob.users_collection: c.objects.unlink(ob)
            col.objects.link(ob)
            org = vis.find("origin"); M = rpy_matrix(f3(org.get("xyz") if org is not None else None), f3(org.get("rpy") if org is not None else None))
            ob.parent = e; ob.matrix_parent_inverse = Matrix(); ob.matrix_basis = M @ Matrix.Diagonal((*sc, 1))
            mm = vis.find("material"); ob.data.materials.append(mats.get(mm.get("name") if mm is not None else "", list(mats.values())[0]))
            for p in ob.data.polygons: p.use_smooth = False
    joints = {}
    for J in root.findall("joint"):
        org = J.find("origin"); M = rpy_matrix(f3(org.get("xyz") if org is not None else None), f3(org.get("rpy") if org is not None else None))
        ax = J.find("axis"); axis = Vector(f3(ax.get("xyz"), "1 0 0") if ax is not None else [1, 0, 0]).normalized()
        jo = bpy.data.objects.new("J_" + J.get("name"), None); jo.empty_display_size = 0.005; col.objects.link(jo)
        jo.parent = links[J.find("parent").get("link")]; jo.matrix_parent_inverse = Matrix(); jo.matrix_basis = M
        mv = bpy.data.objects.new("Q_" + J.get("name"), None); mv.empty_display_size = 0.005; col.objects.link(mv)
        mv.parent = jo; mv.matrix_parent_inverse = Matrix()
        ch = links[J.find("child").get("link")]; ch.parent = mv; ch.matrix_parent_inverse = Matrix(); ch.matrix_basis = Matrix()
        mim = J.find("mimic")
        joints[J.get("name")] = dict(type=J.get("type"), axis=axis, obj=mv,
                                     mimic=(mim.get("joint"), float(mim.get("multiplier", 1)), float(mim.get("offset", 0))) if mim is not None else None)
    return links, joints


def set_joints(joints, q, frame):
    val = dict(zip(ARM, q)); val["rev_motor_08"] = GRIP_Q
    for n, j in joints.items():
        if j["mimic"]: v = val.get(j["mimic"][0], 0.0) * j["mimic"][1] + j["mimic"][2]
        elif j["type"] in ("revolute", "continuous", "prismatic"): v = val.get(n, 0.0)
        else: continue
        o = j["obj"]
        if j["type"] == "prismatic":
            o.location = j["axis"] * v; o.keyframe_insert("location", frame=frame)
        else:
            o.rotation_mode = "QUATERNION"; o.rotation_quaternion = (Matrix.Rotation(v, 4, j["axis"])).to_quaternion()
            o.keyframe_insert("rotation_quaternion", frame=frame)


def build_knife(col, link, kn):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(KNIFE_GLB))
    new = [o for o in bpy.data.objects if o not in before]
    R = kn["grasp_R"]; o = kn["origin"]
    G = Matrix(((R[0][0], R[0][1], R[0][2], o[0]), (R[1][0], R[1][1], R[1][2], o[1]), (R[2][0], R[2][1], R[2][2], o[2]), (0, 0, 0, 1)))
    C = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))  # glTF 가져오기(Y 위 → Z 위)를 되돌림
    k = bpy.data.objects.new("knife", None); col.objects.link(k); k.parent = link; k.matrix_parent_inverse = Matrix(); k.matrix_basis = G @ C.inverted()
    steel = mat("knife_steel", (0.78, 0.78, 0.77), rough=0.28, metal=1.0)
    for ob in new:
        for c in list(ob.users_collection): c.objects.unlink(ob)
        col.objects.link(ob)
        if ob.parent is None: ob.parent = k; ob.matrix_parent_inverse = Matrix()
        if ob.type == "MESH" and not any(m and m.node_tree and "Metallic" in m.node_tree.nodes.get("Principled BSDF", None).inputs and
                                         m.node_tree.nodes["Principled BSDF"].inputs["Metallic"].default_value > 0.5 for m in ob.data.materials if m):
            pass
    return k, steel


def tofu_nodes(spacing, voxel, material):
    ng = bpy.data.node_groups.new("tofu_surface", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N = ng.nodes; Lk = ng.links
    gi = N.new("NodeGroupInput"); go = N.new("NodeGroupOutput")
    m2p = N.new("GeometryNodeMeshToPoints"); m2p.inputs["Radius"].default_value = spacing * 1.2
    Lk.new(gi.outputs[0], m2p.inputs["Mesh"])
    att = N.new("GeometryNodeInputNamedAttribute"); att.data_type = "INT"; att.inputs["Name"].default_value = "piece"
    join = N.new("GeometryNodeJoinGeometry")
    for i in list(range(8)):                      # 조각 0..7 (작은 조각 255 는 안 그림)
        cmp = N.new("FunctionNodeCompare"); cmp.data_type = "INT"; cmp.operation = "EQUAL"
        Lk.new(att.outputs["Attribute"], cmp.inputs[0]); cmp.inputs[1].default_value = i
        sep = N.new("GeometryNodeSeparateGeometry"); sep.domain = "POINT"
        Lk.new(m2p.outputs[0], sep.inputs["Geometry"]); Lk.new(cmp.outputs[0], sep.inputs["Selection"])
        p2v = N.new("GeometryNodePointsToVolume"); p2v.inputs["Resolution Mode"].default_value = "Size"
        p2v.inputs["Voxel Size"].default_value = voxel; p2v.inputs["Density"].default_value = 1.0; p2v.inputs["Radius"].default_value = spacing * 1.2
        Lk.new(sep.outputs["Selection"], p2v.inputs["Points"])
        v2m = N.new("GeometryNodeVolumeToMesh"); v2m.inputs["Resolution Mode"].default_value = "Grid"; v2m.inputs["Threshold"].default_value = 0.3
        Lk.new(p2v.outputs[0], v2m.inputs[0]); Lk.new(v2m.outputs[0], join.inputs[0])
    sm = N.new("GeometryNodeSetShadeSmooth"); Lk.new(join.outputs[0], sm.inputs["Mesh"])
    sm2 = N.new("GeometryNodeSetMaterial"); sm2.inputs["Material"].default_value = material
    Lk.new(sm.outputs[0], sm2.inputs["Geometry"]); Lk.new(sm2.outputs[0], go.inputs[0])
    return ng


def build_kitchen(col, assets, catcher):
    g = np.load(assets / "surf.npz"); H, keep, rgb, lo, c = g["H"], g["keep"], g["rgb"], g["lo"], float(g["c"])
    nx, ny = H.shape
    X, Y = np.meshgrid(lo[0] + (np.arange(nx) + 0.5) * c, lo[1] + (np.arange(ny) + 0.5) * c, indexing="ij")
    V = np.stack([X, Y, H], -1).reshape(-1, 3)
    idx = np.arange(nx * ny).reshape(nx, ny)
    kq = keep[:-1, :-1] & keep[1:, :-1] & keep[1:, 1:] & keep[:-1, 1:]
    F = np.stack([idx[:-1, :-1][kq], idx[1:, :-1][kq], idx[1:, 1:][kq], idx[:-1, 1:][kq]], 1)
    me = bpy.data.meshes.new("kitchen"); me.from_pydata(V.tolist(), [], F.tolist())
    uv = me.uv_layers.new(name="UVMap")
    UV = np.stack([(X + 0 - lo[0]) / (nx * c), (Y - lo[1]) / (ny * c)], -1).reshape(-1, 2)
    li = np.zeros(len(me.loops), np.int64); me.loops.foreach_get("vertex_index", li)
    uv.data.foreach_set("uv", UV[li].ravel().astype(np.float32))
    for p in me.polygons: p.use_smooth = True
    ob = bpy.data.objects.new("kitchen", me); col.objects.link(ob)
    img_path = assets / "surf_rgb.png"
    if not img_path.exists():
        im = bpy.data.images.new("surf_rgb", nx, ny, alpha=False)
        px = np.ones((ny, nx, 4), np.float32); px[..., :3] = rgb.transpose(1, 0, 2)
        im.pixels.foreach_set(px.ravel()); im.filepath_raw = str(img_path); im.file_format = "PNG"; im.save()
    im = bpy.data.images.load(str(img_path))
    m = bpy.data.materials.new("kitchen"); m.use_nodes = True; nt = m.node_tree
    tex = nt.nodes.new("ShaderNodeTexImage"); tex.image = im; tex.interpolation = "Linear"
    p = nt.nodes["Principled BSDF"]; p.inputs["Roughness"].default_value = 0.8
    nt.links.new(tex.outputs["Color"], p.inputs["Base Color"])
    me.materials.append(m)
    ob.is_shadow_catcher = catcher
    return ob


def build_world(assets, strength):
    w = bpy.data.worlds.new("kitchen_env"); bpy.context.scene.world = w; w.use_nodes = True; nt = w.node_tree
    env = nt.nodes.new("ShaderNodeTexEnvironment"); env.image = bpy.data.images.load(str(assets / "env.hdr"))
    tc = nt.nodes.new("ShaderNodeTexCoord"); mp = nt.nodes.new("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (1, -1, 1)  # scen_assets 방위 방향 = Blender 반대
    nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"]); nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
    bg = nt.nodes["Background"]; bg.inputs["Strength"].default_value = strength
    nt.links.new(env.outputs["Color"], bg.inputs["Color"])


def build_camera(view):
    cam = bpy.data.cameras.new("cam"); cam.sensor_fit = "VERTICAL"; cam.angle_y = math.radians(view["vfov"])
    ob = bpy.data.objects.new("cam", cam); bpy.context.scene.collection.objects.link(ob)
    eye, tgt = Vector(view["eye"]), Vector(view["target"])
    ob.location = eye; ob.rotation_mode = "QUATERNION"; ob.rotation_quaternion = (tgt - eye).to_track_quat("-Z", "Y")
    bpy.context.scene.camera = ob
    return ob


def gpu_setup(spp):
    sc = bpy.context.scene; sc.render.engine = "CYCLES"
    pr = bpy.context.preferences.addons["cycles"].preferences
    pr.compute_device_type = "METAL"; pr.get_devices()
    for d in pr.devices: d.use = d.type == "METAL"
    sc.cycles.device = "GPU"; sc.cycles.samples = spp; sc.cycles.use_denoising = True
    sc.cycles.use_adaptive_sampling = True; sc.cycles.max_bounces = int(os.environ.get("SCEN_BOUNCES", "4"))
    sc.view_settings.view_transform = "Standard"; sc.view_settings.look = "None"
    sc.render.film_transparent = True; sc.render.use_persistent_data = True   # 움직이지 않는 부엌 · 로봇 메쉬는 프레임마다 다시 안 올림


# ---------------------------------------------------------------- 렌즈 시점(탑 · 손목): 핀홀로 넓게 그리고 실제 렌즈 왜곡으로 폄(콘솔 lensFor 와 같은 방식)
FLIP = Matrix.Diagonal((1, -1, -1, 1))                                     # OpenCV 카메라(z 앞, y 아래) ↔ Blender 카메라(−z 앞, y 위)


def undistort(u, v, K, dist, model):
    fx, fy, cx, cy = K[0][0], K[1][1], K[0][2], K[1][2]
    xd, yd = (u - cx) / fx, (v - cy) / fy
    if model == "fisheye":
        k = list(dist) + [0, 0, 0, 0]; rd = np.hypot(xd, yd); th = rd.copy()
        for _ in range(30):
            t2 = th * th; f = th * (1 + k[0] * t2 + k[1] * t2 ** 2 + k[2] * t2 ** 3 + k[3] * t2 ** 4) - rd
            df = 1 + 3 * k[0] * t2 + 5 * k[1] * t2 ** 2 + 7 * k[2] * t2 ** 3 + 9 * k[3] * t2 ** 4; th = th - f / df
        sc = np.where(rd > 1e-9, np.tan(th) / np.maximum(rd, 1e-9), 1.0)
        return xd * sc, yd * sc
    k1, k2, p1, p2, k3 = (list(dist) + [0] * 5)[:5]; x, y = xd.copy(), yd.copy()
    for _ in range(30):
        r2 = x * x + y * y; rad = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
        x = (xd - (2 * p1 * x * y + p2 * (r2 + 2 * x * x))) / rad; y = (yd - (p1 * (r2 + 2 * y * y) + 2 * p2 * x * y)) / rad
    return x, y


def lens_setup(v, res):
    s = res / 100; ow, oh = round(v["w"] * s), round(v["h"] * s)
    K = [[v["K"][0][0] * s, 0, v["K"][0][2] * s], [0, v["K"][1][1] * s, v["K"][1][2] * s], [0, 0, 1]]
    uu, vv = np.meshgrid(np.arange(ow) + 0.5, np.arange(oh) + 0.5)
    x, y = undistort(uu, vv, K, v["dist"], v["model"])
    xm, ym = np.abs(x).max() * 1.01, np.abs(y).max() * 1.01
    fp = K[0][0]
    if 2 * xm * fp > 2400: fp = 2400 / (2 * xm)                            # 핀홀 판이 너무 커지면 가운데 해상도를 조금 낮춤
    Wp, Hp = int(math.ceil(2 * xm * fp)), int(math.ceil(2 * ym * fp))
    return dict(ow=ow, oh=oh, fp=fp, Wp=Wp, Hp=Hp, mapx=x * fp + Wp / 2, mapy=y * fp + Hp / 2)


def write_pgm16(path, a):
    a = np.clip(np.round(a), 0, 65535).astype(">u2")
    with open(path, "wb") as f: f.write(f"P5\n{a.shape[1]} {a.shape[0]}\n65535\n".encode()); f.write(a.tobytes())


def build_lens_camera(v, L, links):
    cam = bpy.data.cameras.new("cam"); cam.sensor_fit = "HORIZONTAL"; cam.angle_x = 2 * math.atan(L["Wp"] / 2 / L["fp"]); cam.clip_start = 0.004
    ob = bpy.data.objects.new("cam", cam); bpy.context.scene.collection.objects.link(ob)
    if "T_link_cam" in v:
        ob.parent = links[v["link"]]; ob.matrix_parent_inverse = Matrix(); ob.matrix_basis = Matrix(v["T_link_cam"]) @ FLIP
    else:
        ob.matrix_world = Matrix(v["T_base_cam"]) @ FLIP
    bpy.context.scene.camera = ob
    return ob


# ---------------------------------------------------------------- 주
def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(); ap.add_argument("--scen", required=True); ap.add_argument("--assets", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="test", choices=["video", "usdz", "test", "poses"]); ap.add_argument("--view", default="oblique")
    ap.add_argument("--spp", type=int, default=16); ap.add_argument("--frames", default=None); ap.add_argument("--env", type=float, default=1.25)
    ap.add_argument("--voxel", type=float, default=0.001); ap.add_argument("--usd_ratio", type=float, default=0.12)
    ap.add_argument("--res", type=int, default=75, help="해상도 %% (100 = 1280×720)")
    ap.add_argument("--urdf", default=None, help="ElRobot URDF (기본 $ELROBOT_URDF)"); ap.add_argument("--knife", default=None, help="칼 glb (기본 $KNIFE_GLB)")
    a = ap.parse_args(argv)
    global URDF, KNIFE_GLB
    if a.urdf: URDF = Path(a.urdf)
    if a.knife: KNIFE_GLB = Path(a.knife)
    URDF, KNIFE_GLB = URDF.resolve(), KNIFE_GLB.resolve()
    scen, assets, out = Path(a.scen).resolve(), Path(a.assets).resolve(), Path(a.out).resolve()
    sid = scen.name; idx = json.load(open(scen.parent / "index.json")); kn = idx["knife"]
    tr = json.load(open(scen / "traj.json")); Q = np.array(tr["Q"]); r = load_trp(scen / "parts.trp")
    spacing = tr["rec"]["spacing_m"]
    usd = a.mode == "usdz"; step = 2 if usd else 1                          # USDZ 15 fps, 영상 30 fps
    ks = list(range(0, r["nf"], step))
    if a.frames:
        f0, f1 = [int(x) for x in a.frames.split("-")]; ks = ks[f0 - 1:f1]

    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene; sc.unit_settings.system = "METRIC"
    col = bpy.data.collections.new("scene"); sc.collection.children.link(col)
    links, joints = build_robot(col)
    knife, _ = build_knife(col, links["Gripper_Base_v1_1"], kn)
    for o in col.all_objects:
        if o.type == "MESH": o.visible_shadow = True
    build_kitchen(col, assets, catcher=not usd)
    views = json.load(open(assets / "views.json")); v = views[a.view]; lens = v.get("type") == "lens"
    L = lens_setup(v, a.res) if lens else None
    camo = build_lens_camera(v, L, links) if lens else build_camera(v)
    build_world(assets, a.env)

    # 두부: N 점 메쉬 + 조각 번호 → 프레임마다 위치 · 조각 갈아 끼움
    N = r["N"]; me = bpy.data.meshes.new("tofu_pts"); me.vertices.add(N)
    me.attributes.new("piece", "INT", "POINT")
    tofu = bpy.data.objects.new("tofu", me); col.objects.link(tofu)
    tm = mat("tofu", (0.95, 0.91, 0.74), rough=0.55, sss=0.0 if usd else 0.35)
    mod = tofu.modifiers.new("surface", "NODES"); mod.node_group = tofu_nodes(spacing, a.voxel * (2 if usd else 1), tm)
    if usd:                                                                 # USDZ: 프레임마다 겉면이 통째로 들어감 → 줄임(조각은 거의 상자)
        dm = tofu.modifiers.new("decimate", "DECIMATE"); dm.ratio = a.usd_ratio
    cache = {}

    def frame_k(fr):
        return ks[min(len(ks) - 1, max(0, fr - 1))]

    def get(k):
        c = k // r["chunk"]
        if c not in cache:
            if len(cache) > 3: cache.pop(next(iter(cache)))
            cache[c] = decode_chunk(r, c)
        P, pc = cache[c]; f = k - c * r["chunk"]
        return P[f], pc[f]

    def on_frame(scene, depsgraph=None):
        P, pc = get(frame_k(scene.frame_current))
        me.vertices.foreach_set("co", P.ravel()); me.attributes["piece"].data.foreach_set("value", pc.astype(np.int32)); me.update()
    bpy.app.handlers.frame_change_pre.append(on_frame)

    sc.frame_start = 1; sc.frame_end = len(ks); sc.render.fps = 15 if usd else 30
    for i, k in enumerate(ks):
        qi = max(0, min(len(Q) - 1, round(k / r["fps"] * 60) - 1))           # 콘솔 recFrame 과 같은 짝
        set_joints(joints, Q[qi], i + 1)
    for o in col.all_objects:
        if o.animation_data and o.animation_data.action:
            for fc in o.animation_data.action.fcurves if hasattr(o.animation_data.action, "fcurves") else []:
                for kp in fc.keyframe_points: kp.interpolation = "CONSTANT"
    sc.render.use_lock_interface = True

    if a.mode == "poses":                                                   # 손목 시점: 프레임마다 카메라(베이스 → OpenCV 카메라) → super 가 배경 렌더
        bpy.app.handlers.frame_change_pre.remove(on_frame); Vs = []
        for fr in (range(1, len(ks) + 1) if "T_link_cam" in v else [1]):     # 탑: 카메라가 안 움직임 → 1장
            sc.frame_set(fr); Vs.append([list(r_) for r_ in (camo.matrix_world @ FLIP).inverted()])
        (out / "_bg").mkdir(parents=True, exist_ok=True)
        json.dump({"f": L["fp"], "w": L["Wp"], "h": L["Hp"], "V": Vs}, open(out / "_bg" / f"poses_{a.view}.json", "w"))
        print("POSES", len(Vs), L["Wp"], L["Hp"], round(L["fp"], 1)); return
    if usd:
        (out / "3d").mkdir(parents=True, exist_ok=True)
        sc.frame_set(1)
        bpy.ops.wm.usd_export(filepath=str(out / "3d" / f"{sid}.usdz"), export_animation=True, evaluation_mode="RENDER",
                              export_materials=True, generate_preview_surface=True, relative_paths=True)
        print("USDZ", out / "3d" / f"{sid}.usdz", os.path.getsize(out / "3d" / f"{sid}.usdz") / 1e6, "MB")
        return

    gpu_setup(a.spp)
    if lens: sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = L["Wp"], L["Hp"], 100
    else: sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = v["w"], v["h"], a.res
    sc.render.image_settings.file_format = "PNG"; sc.render.image_settings.color_mode = "RGBA"
    fr_dir = out / "_frames" / a.view; fr_dir.mkdir(parents=True, exist_ok=True)
    sc.render.filepath = str(fr_dir / "f_####")
    if a.mode == "test":
        sc.frame_set(1); on_frame(sc)
        for fr in sorted({1, len(ks) // 2, len(ks)}):
            sc.frame_set(fr); sc.render.filepath = str(fr_dir / f"test_{fr:04d}"); bpy.ops.render.render(write_still=True)
        return
    if a.frames: sc.frame_start, sc.frame_end = 1, len(ks)
    bpy.ops.render.render(animation=True)
    if a.frames: return
    (out / "video").mkdir(parents=True, exist_ok=True)
    mp4 = out / "video" / f"{sid}_{a.view}.mp4"
    enc = ["-c:v", "libx264", "-crf", "18", "-preset", "slow", "-movflags", "+faststart", "-frames:v", str(len(ks)), str(mp4)]
    if not lens:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-framerate", "30", "-i", str(assets / f"bg_{a.view}.png"),
                        "-framerate", "30", "-i", str(fr_dir / "f_%04d.png"), "-filter_complex", f"[0]scale={sc.render.resolution_x * a.res // 100}:{sc.render.resolution_y * a.res // 100}[b];[b][1]overlay=shortest=1,format=yuv420p"] + enc, check=True)
    else:                                                                   # 배경(고정 1장 또는 프레임마다) + 물체 → 실제 렌즈로 폄
        write_pgm16(fr_dir / "mapx.pgm", L["mapx"]); write_pgm16(fr_dir / "mapy.pgm", L["mapy"])
        seq = out / "_bg" / a.view
        bg = ["-framerate", "30", "-i", str(seq / "bg_%04d.jpg")] if seq.exists() else ["-loop", "1", "-framerate", "30", "-i", str(assets / f"bg_{a.view}_pin.jpg")]
        subprocess.run(["ffmpeg", "-v", "error", "-y"] + bg + ["-framerate", "30", "-i", str(fr_dir / "f_%04d.png"),
                        "-loop", "1", "-i", str(fr_dir / "mapx.pgm"), "-loop", "1", "-i", str(fr_dir / "mapy.pgm"),
                        "-filter_complex", "[0][1]overlay=shortest=1[c];[c][2][3]remap=fill=black,format=yuv420p"] + enc, check=True)
    print("VIDEO", mp4, os.path.getsize(mp4) / 1e6, "MB")
    import shutil; shutil.rmtree(fr_dir, ignore_errors=True)                 # 중간 PNG(약 350 MB) 지움 (이 시점 것만)


main()
