"""OmniGibson(Isaac Sim) 장면에서 채소를 '메쉬'로 다시 그린다 — 물리는 이미 끝난 실행(og_veg_cut.py)의 기록을 쓴다 (11-13, reports/36).

  OMNIGIBSON_HEADLESS=1 OMNIGIBSON_DATA_PATH=$SIMFOUNDRY_ROOT/deps/BEHAVIOR-1K/datasets \\
  PYTHONPATH=$SIMFOUNDRY_ROOT $PYB scripts/cutting/food/og_mesh_render.py \\
      <실행폴더> [--mesh <실행폴더>/mesh] [--out <실행폴더>/og_mesh]

- 입력: <실행폴더>/frames.npz·metrics.json(og_veg_cut.py), <mesh>/mesh.npz·mesh.json·tex/(mesh_export.py).
- 장면: og_veg_cut.py 와 같은 탁자·도마(나무 질감)·칼(팀원 write_knife_usd, 실행의 칼 치수)·카메라 3대.
- 채소: 조각마다 껍질(옆면·끝면 질감)과 단면(과육·씨 질감) 메쉬. 프레임마다 그 조각 입자에 강체 맞춤 + 남는 변형(--residual 비율)으로
  꼭짓점을 옮긴다(scripts/render_surface.py MeshPiece.deform 과 같은 식). 메쉬 모양(위상)은 처음부터 끝까지 같다(칼질 평면으로 미리 나눔).
- 결과: <out>/<cam>.mp4(프레임 = 물리 기록 0.04초마다 → 25 fps), <out>/frames/*.png(2초마다).
- 12-10(reports/93): --bg_scene(팀원 SimFoundry 장면 JSON) + --place(도마 자리) + --cam_json(팀원 카메라)·--cam_def 로 주방 위에 그린다.
  옵션이 없으면 예전과 같다.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--mesh", default=None)
ap.add_argument("--out", default=None)
ap.add_argument("--width", type=int, default=960)
ap.add_argument("--height", type=int, default=720)
ap.add_argument("--residual", type=float, default=0.6, help="강체 맞춤에서 남는 변형을 겉면에 옮기는 비율(0 = 조각마다 강체)")
ap.add_argument("--cams", default="persp,side,face")
ap.add_argument("--zoom", type=float, default=1.0, help="11-20: 카메라를 목표 쪽으로 이 배만큼 가까이(작은 재료 — 마늘 쪽 등)")
ap.add_argument("--aim", default="0,0,0", help="11-20: 카메라 목표·자리를 함께 옮길 거리 x,y,z [m](작은 재료는 목표 높이를 낮춤)")
ap.add_argument("--max_frames", type=int, default=0)
ap.add_argument("--skin_rough", type=float, default=0.38)
ap.add_argument("--flesh_rough", type=float, default=0.30)
ap.add_argument("--skin_coat", type=float, default=0.0,
                help="11-20 저녁(reports/58): 겉(꼭짓점 색 재질 UsdPreviewSurface)에 투명 코팅층(clearcoat) 세기 0~1 — 촉촉한·기름진 윤기. 0 = 예전과 같음")
ap.add_argument("--skin_coat_rough", type=float, default=0.08, help="투명 코팅층 거칠기(작을수록 또렷한 반사)")
ap.add_argument("--flesh_spec", type=float, default=0.5, help="11-20 저녁: 단면(OmniPBR 질감 재질) 반사 세기 specular_level(기본 0.5 = 예전과 같음)")
ap.add_argument("--warmup", type=int, default=60, help="첫 장면 전에 그리는 횟수(질감 불러오기 기다림)")
ap.add_argument("--fill", type=float, default=2500.0, help="채움 조명 세기(위 앞쪽 큰 원판 조명, 0 = 없음). 머리 위 조명의 검은 그림자를 부드럽게")
# 12-10 reports/93: 팀원 SimFoundry 장면(주방 등) 위에 그리기. 옵션을 안 주면 예전과 똑같다(흰 탁자 + 도마).
ap.add_argument("--bg_scene", default="", help="SimFoundry 장면 JSON(…/s14_og/reconstructed_og_scene.json 꼴, 쉼표로 여럿). "
                "init_info 의 물체를 registry 자세로 '보이기만 하는' USD 로 놓는다. 주면 흰 탁자·바닥 평면은 안 그림")
ap.add_argument("--bg_root", default="", help="USD 를 찾을 폴더(쉼표). 기본 = 장면 JSON 의 위 두 폴더")
ap.add_argument("--bg_keep_units", action="store_true", help="배경 메시 축 보정(unitsResolve)을 그대로 둠(기본은 없앰 — reports/23)")
ap.add_argument("--bg_skip", default="robot*", help="안 놓을 물체 이름(fnmatch, 쉼표) — 예: 장면 도마 iter_1(우리 도마로 바꿈)")
ap.add_argument("--place", default="", help="우리 장면(도마 윗면 한가운데 = 원점)을 세계로 옮기는 x,y,윗면z,돌림° — 도마·재료·칼·카메라·채움 조명을 함께. "
                "기본 = 0,0,0.778,0(예전 탁자)")
ap.add_argument("--board_size", default="0.34,0.24,0.018", help="그리는 도마 크기 가로,세로,두께 [m](재료·물리와 무관)")
ap.add_argument("--cam_json", default="", help="팀원 카메라 JSON(setup.json 이면 top_camera.content, 아니면 position·orientation(xyzw, 카메라→세계)·hfov_deg·"
                "image_width/height). 이름 'top' 으로 붙음 — --cams 에 top 을 넣을 것")
ap.add_argument("--cam_json_width", type=int, default=960, help="--cam_json 카메라 가로 화소(세로는 원래 화면비)")
ap.add_argument("--cam_def", action="append", default=[], help="카메라 더하기 이름=ex,ey,ez@tx,ty,tz[@hfov°] (우리 장면 좌표: 도마 윗면 한가운데 원점)")
ap.add_argument("--arm", default="", help="12-10: scripts/kitchen10/arm_track.py 결과 npz — ElRobot 링크 메시를 프레임마다 그 자세로 그림(그림만). "
                "--cams 에 wrist 를 넣으면 손목 카메라(실물 보정 자세)")
ap.add_argument("--pedestal_bottom", type=float, default=-0.0105, help="--arm 받침대 아래 끝 높이(우리 장면 좌표 z) — 한빈 주방 조리대 = −0.0105")
ap.add_argument("--orbit", default="0.03,0.0,0.03,0.45,0.40,60,-90,270", help="도는 카메라(--cams 에 orbit): 가운데 x,y,z · 반지름 · 높이 · 화각° · 시작·끝 각도°"
                " (우리 장면 좌표, −90° = 앞(−y), 영상 길이 동안 시작→끝. 기본 한 바퀴. 벽에 막히면 호로 줄임)")
args = ap.parse_args()
run = Path(args.run).resolve()
mdir = Path(args.mesh).resolve() if args.mesh else run / "mesh"
out = Path(args.out).resolve() if args.out else run / "og_mesh"
out.mkdir(parents=True, exist_ok=True)
info = json.loads((mdir / "mesh.json").read_text())
A = np.load(mdir / "mesh.npz")
X, Q, T = A["X"], A["Q"], A["T"]
n_frames = len(X) if not args.max_frames else min(len(X), args.max_frames)
fps = 1.0 / float(np.median(np.diff(T)))
t_wall = time.time()

os.environ.setdefault("OMNIGIBSON_HEADLESS", "1")
os.environ.setdefault("OMNIGIBSON_DATA_PATH", str(Path.home() / "innerinner/deps/BEHAVIOR-1K/datasets"))
import omnigibson as og  # noqa: E402
from omnigibson.macros import gm  # noqa: E402

from simfoundry.utils.og_utils import apply_teleop_omnigibson_macros  # noqa: E402

apply_teleop_omnigibson_macros(enable_tr=False)
gm.ENABLE_OBJECT_STATES = False
gm.ENABLE_TRANSITION_RULES = False
dt = 1.0 / 60.0
og.launch(physics_dt=dt, rendering_dt=dt, sim_step_dt=dt, device="cpu")
import imageio.v2 as imageio  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt  # noqa: E402

from simfoundry.cutting.cosim import matrix_to_quat_xyzw  # noqa: E402
from simfoundry.cutting.knife import KnifeGeometry, KnifePose  # noqa: E402
from simfoundry.cutting.og_cosim import write_knife_usd  # noqa: E402

TABLE_H = 0.76
BW, BD, BOARD_T = (float(v) for v in args.board_size.split(","))
ZB = TABLE_H + 0.018
# 12-10: 우리 장면 좌표 L(도마 윗면 한가운데 = 원점, z 위) → 세계: p_w = R_PL p_L + T_PL. 기본은 예전과 같음(R = I, T = (0, 0, ZB)).
_pl = [float(v) for v in args.place.split(",")] if args.place else [0.0, 0.0, ZB, 0.0]
_c, _s = math.cos(math.radians(_pl[3])), math.sin(math.radians(_pl[3]))
R_PL = np.array([[_c, -_s, 0.0], [_s, _c, 0.0], [0.0, 0.0, 1.0]])
T_PL = np.array(_pl[:3])


def to_w(P):
    return np.asarray(P, float) @ R_PL.T + T_PL


k = info["knife"]
ROLL = math.radians(float(info.get("knife_roll_deg", 0.0)))
knife_geo = KnifeGeometry(half_length=k["length"] / 2, height=k["height"], edge_thickness=k["edge_width"],
                          spine_thickness=k["thickness"], bevel_height=k["bevel_height"], handle_length=0.11)
knife_usd = write_knife_usd(out / "knife" / "knife.usd", knife_geo)


def look_at(eye, target):
    f = np.asarray(target, float) - np.asarray(eye, float)
    f /= np.linalg.norm(f)
    right = np.cross(f, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, f)
    return matrix_to_quat_xyzw(np.stack([right, up, -f], axis=1))


cam_defs = {}  # 12-10: 이름 → (eye_L, tgt_L, hfov 또는 None)
for d in args.cam_def:
    nm, rest = d.split("=", 1)
    parts = rest.split("@")
    cam_defs[nm] = (np.array([float(v) for v in parts[0].split(",")]), np.array([float(v) for v in parts[1].split(",")]),
                    float(parts[2]) if len(parts) > 2 else None)
cam_json = None
if args.cam_json:
    cj = json.loads(Path(args.cam_json).read_text())
    cam_json = cj["top_camera"]["content"] if "top_camera" in cj else cj
hfov_of = {}
sensors = []
for cam in args.cams.split(","):
    if cam == "top" and cam_json is not None:  # 팀원 카메라: 세계 좌표 그대로(--place 와 무관)
        w = args.cam_json_width
        h = int(round(w * cam_json["image_height"] / cam_json["image_width"]))
        hfov_of[cam] = float(cam_json["hfov_deg"])
        sensors.append({"sensor_type": "VisionSensor", "name": cam, "modalities": ["rgb"],
                        "sensor_kwargs": {"image_height": h, "image_width": w, "clipping_range": [0.01, 20.0]},
                        "position": [float(v) for v in cam_json["position"]], "orientation": [float(v) for v in cam_json["orientation"]]})
        continue
    if cam in ("wrist", "orbit") and cam not in cam_defs:  # 12-10: 프레임마다 자리를 바꾸는 카메라(처음 자리는 아무 데나)
        eye, tgt = np.array([0.3, -0.3, 0.3]), np.zeros(3)
    elif cam in cam_defs:
        eye, tgt, hf = cam_defs[cam]
        if hf:
            hfov_of[cam] = hf
    else:
        c = info["cams"][cam]
        eye, tgt = np.array(c["pos"], float), np.array(c["lookat"], float)
        _aim = np.array([float(v) for v in args.aim.split(",")])
        tgt = tgt + _aim
        eye = tgt + (eye + _aim - tgt) / args.zoom
    eye, tgt = to_w(eye), to_w(tgt)
    sensors.append({"sensor_type": "VisionSensor", "name": cam, "modalities": ["rgb"],
                    "sensor_kwargs": {"image_height": args.height, "image_width": args.width, "clipping_range": [0.01, 20.0]},
                    "position": [float(v) for v in eye], "orientation": [float(v) for v in look_at(eye, tgt)]})
objects = [
    dict(type="USDObject", name="knife", usd_path=str(knife_usd), category="knife", visual_only=True, fixed_base=True,
         position=[float(v) for v in to_w([0.0, 0.0, 0.06])]),
]
if not args.bg_scene:
    objects.insert(0, dict(type="PrimitiveObject", name="table", primitive_type="Cube", fixed_base=True, visual_only=True,
                           rgba=[0.86, 0.85, 0.82, 1.0], scale=[0.9, 0.7, TABLE_H], position=[0.0, 0.0, TABLE_H / 2]))


def bg_objects():
    """12-10 reports/93: SimFoundry 장면 JSON(OmniGibson scene state) → 보이기만 하는 USDObject 설정 목록.
    DatasetObject(복원 소품) 는 <root>/**/objects/<범주>/<모델>/usd/<모델>.usd 를, USDObject(배경 메시 등) 는 usd_path 를
    (상대 경로면 JSON 폴더 기준, 없으면 파일 이름으로) 찾는다. 자세 = state.registry.object_registry.<이름>.root_link(pos·ori xyzw), 크기 = args.scale."""
    import fnmatch

    skip = [s for s in args.bg_skip.split(",") if s]
    out_objs, used = [], []
    for sp in args.bg_scene.split(","):
        sp = Path(sp).resolve()
        S = json.loads(sp.read_text())
        roots = [Path(r).resolve() for r in args.bg_root.split(",") if r] or [sp.parent, sp.parent.parent]
        init = S["objects_info"]["init_info"]
        reg = S["state"]["registry"]["object_registry"]
        for nm, ii in init.items():
            a = ii.get("args", {})
            if any(fnmatch.fnmatch(nm, s) for s in skip) or "robots" in ii.get("class_module", "") or nm not in reg:
                continue
            usd = None
            if ii["class_name"] == "USDObject":
                p = Path(a["usd_path"])
                cands = [p] if p.is_absolute() else [sp.parent / p]
                usd = next((c for c in cands if c.exists()), None)
                if usd is None:
                    for r in roots:
                        usd = next(iter(sorted(r.rglob(p.name))), None)
                        if usd:
                            break
            elif ii["class_name"] == "DatasetObject":
                cat, mdl = a["category"], a["model"]
                for r in roots:
                    hits = sorted(r.rglob(f"objects/{cat}/{mdl}/usd/{mdl}*.usd"))
                    if hits:
                        usd = hits[0]
                        break
            if usd is None:
                print(f"BG_MISS {nm} {ii['class_name']} {a.get('category')} {a.get('model', a.get('usd_path'))}", flush=True)
                continue
            rl = reg[nm]["root_link"]
            cat = a.get("category", "object")
            o = dict(type="USDObject", name=f"bg_{nm}", usd_path=str(usd), category=cat, visual_only=True, fixed_base=True,
                     position=[float(v) for v in rl["pos"]], orientation=[float(v) for v in rl["ori"]],
                     encrypted=str(usd).endswith(".encrypted.usd"))
            if "scale" in a:
                o["scale"] = [float(v) for v in a["scale"]]
            out_objs.append(o)
            used.append({"name": nm, "category": cat, "usd": str(usd), "pos": rl["pos"], "ori": rl["ori"]})
    (out / "bg_objects.json").write_text(json.dumps(used, indent=1, ensure_ascii=False))
    print(f"BG_OBJECTS {len(out_objs)}: " + ", ".join(u["name"] for u in used), flush=True)
    return out_objs


if args.bg_scene:
    objects += bg_objects()
env = og.Environment(configs=dict(
    env=dict(action_frequency=60, rendering_frequency=60, physics_frequency=60, external_sensors=sensors),
    scene=dict(type="Scene", use_floor_plane=True, floor_plane_visible=not args.bg_scene, use_skybox=True),
    objects=objects))
env.reset()
cams = {s["name"]: env.external_sensors[s["name"]] for s in sensors}
ARM = dict(np.load(args.arm)) if args.arm else None  # 미리 다 읽음(npz 는 꺼낼 때마다 압축을 풂)
if ARM is not None and "wrist" in cams:
    hfov_of["wrist"] = float(ARM["wrist_hfov"])
if "orbit" in cams:
    hfov_of["orbit"] = float(args.orbit.split(",")[5])
for c, hf in hfov_of.items():  # 12-10: 화각 맞추기(가로 화각 → 초점 거리, 조리개 그대로)
    cams[c].focal_length = float(cams[c].horizontal_aperture) / (2.0 * math.tan(math.radians(hf) / 2.0))
if args.bg_scene:  # 배경 메시: 축 보정(unitsResolve) 없애기·양면 그리기 — reports/23 fruit_og.fix_background 와 같음
    for o in env.scene.objects:
        if o.name.startswith("bg_") and o.category == "mesh_background":
            for prim in Usd.PrimRange(o.prim):
                if prim.IsA(UsdGeom.Xformable):
                    for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
                        if "unitsResolve" in op.GetOpName() and not args.bg_keep_units:
                            print("BG_RESET", str(prim.GetPath()), op.GetOpName(), op.Get(), flush=True)
                            op.Set(Gf.Vec3f(1, 1, 1) if op.GetOpType() == UsdGeom.XformOp.TypeScale else 0.0)
                if prim.IsA(UsdGeom.Mesh):
                    UsdGeom.Mesh(prim).CreateDoubleSidedAttr(True)
            bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(o.prim).ComputeAlignedRange()
            print("BG_BOUND", o.name, [round(v, 3) for v in bb.GetMin()], [round(v, 3) for v in bb.GetMax()], flush=True)
knife_obj = env.scene.object_registry("name", "knife")
stage = og.sim.stage
if args.fill > 0:  # 채움 조명: 도마 위 앞쪽에서 비스듬히 내려 비추는 큰 원판 조명(부드러운 그림자)
    from pxr import UsdLux

    lt = UsdLux.DiskLight.Define(stage, "/World/fill_light")
    lt.CreateRadiusAttr(0.35)
    lt.CreateIntensityAttr(float(args.fill))
    lt.CreateColorAttr(Gf.Vec3f(1.0, 0.97, 0.92))
    xf = UsdGeom.Xformable(lt.GetPrim())
    eye, tgt = to_w([0.25, -0.45, 0.55]), to_w([0.0, 0.0, 0.0])
    xf.AddTranslateOp().Set(Gf.Vec3d(*eye.tolist()))
    qx = look_at(eye, tgt)  # 원판 조명은 자기 −z 쪽을 비춘다(카메라와 같은 꼴)
    xf.AddOrientOp().Set(Gf.Quatf(float(qx[3]), float(qx[0]), float(qx[1]), float(qx[2])))


def omni_pbr_tex(path, tex, rough, spec=0.5):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
    sh.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
    sh.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    sh.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(tex)))
    sh.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(float(rough))
    sh.CreateInput("specular_level", Sdf.ValueTypeNames.Float).Set(float(spec))
    o = sh.CreateOutput("out", Sdf.ValueTypeNames.Token)
    for so in (mat.CreateSurfaceOutput("mdl"), mat.CreateDisplacementOutput("mdl"), mat.CreateVolumeOutput("mdl")):
        so.ConnectToSource(o)
    return mat


def vc_material(path, rough):
    """꼭짓점 색(displayColor) 껍질 재질: UsdPreviewSurface + primvar 읽기(팀원 FoodPoints 와 같은 방식, RTX 에서 됨)."""
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    rd = UsdShade.Shader.Define(stage, f"{path}/color")
    rd.CreateIdAttr("UsdPrimvarReader_float3")
    rd.CreateInput("varname", Sdf.ValueTypeNames.String).Set("displayColor")
    res_ = rd.CreateOutput("result", Sdf.ValueTypeNames.Float3)
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(res_)
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(rough))
    if args.skin_coat > 0:  # 11-20 저녁: 투명 코팅층(UsdPreviewSurface clearcoat)
        sh.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(float(args.skin_coat))
        sh.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(float(args.skin_coat_rough))
    mat.CreateSurfaceOutput().ConnectToSource(sh.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    return mat


def make_mesh(path, V, F, uv, mat, colors=None):
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(V, np.float32)))
    m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(F), 3, np.int32)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(F, np.int32).reshape(-1)))
    m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    m.CreateDoubleSidedAttr(False)
    if uv is not None:
        st = UsdGeom.PrimvarsAPI(m.GetPrim()).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
        st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv, np.float32)))
    if colors is not None:  # sRGB → 선형
        lin = np.where(colors <= 0.04045, colors / 12.92, ((colors + 0.055) / 1.055) ** 2.4).astype(np.float32)
        pv = UsdGeom.PrimvarsAPI(m.GetPrim()).CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex)
        pv.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(lin)))
    m.CreateNormalsAttr()
    m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    m.CreateExtentAttr()
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
    return m


def vertex_normals(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N = np.zeros_like(V)
    for c in range(3):
        np.add.at(N, F[:, c], fn)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


def kabsch(Pa, Pb):
    ca, cb = Pa.mean(0), Pb.mean(0)
    U, _, Vt_ = np.linalg.svd((Pa - ca).T @ (Pb - cb))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt_.T @ U.T))])
    R = Vt_.T @ D @ U.T
    return R, cb - ca @ R.T


# 도마: 나무 질감 상자(윗면 uv)
wood = mdir / "tex" / "wood.png"
bw, bd = BW, BD
Vb = np.array([[x, y, z] for z in (-BOARD_T, 0.0) for y in (-bd / 2, bd / 2) for x in (-bw / 2, bw / 2)], float)  # 우리 장면 좌표
Fb = np.array([[4, 5, 7], [4, 7, 6], [0, 2, 3], [0, 3, 1], [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3], [0, 4, 6], [0, 6, 2],
               [1, 3, 7], [1, 7, 5]])
uvb = np.stack([(Vb[Fb][..., 0] / bw + 0.5), (Vb[Fb][..., 1] / bd + 0.5) + Vb[Fb][..., 2] * 4], -1).reshape(-1, 2)
Vb = to_w(Vb)
board = make_mesh("/World/board_mesh", Vb, Fb, uvb, omni_pbr_tex("/World/Looks/wood", wood, 0.55, 0.3) if wood.exists()
                  else omni_pbr_tex("/World/Looks/wood", mdir / "tex" / "skin_side.png", 0.6))
board.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(vertex_normals(Vb, Fb).astype(np.float32)))

# 채소 조각 메쉬
pieces = []
mats = {}
for i, parts in enumerate(info["pieces"]):
    idx, Xr, nb, w = A[f"p{i}_idx"], A[f"p{i}_Xr"].astype(float), A[f"p{i}_nb"], A[f"p{i}_w"].astype(float)
    subs = []
    for pt in parts:
        V0 = A[f"{pt['name']}_V"].astype(float)
        for sb in pt["sub"]:
            nm = sb["name"]
            if len(A[f"{nm}_F"] if f"{nm}_F" in A.files else A[f"{pt['name']}_F"]) == 0:
                continue  # 삼각형 0개인 빈 부분(아주 작은 단면) — 채썰기처럼 조각이 많으면 생김(11-13, 범위 계산 오류로 렌더가 죽었음)
            if pt["kind"] == "skin_vc":  # 11-13: 실제 모양 껍질 = 꼭짓점 색
                F, uv, cols = A[f"{nm}_F"], None, A[f"{nm}_C"].astype(np.float32)
                if "skin_vc" not in mats:
                    mats["skin_vc"] = vc_material("/World/Looks/skin_vc", args.skin_rough)
                prim = make_mesh(f"/World/food/{nm}", to_w(V0), F, None, mats["skin_vc"], colors=cols)
                subs.append((prim, F, pt["v0"], pt["n"]))
                continue
            F = A[f"{nm}_F"] if pt["kind"] == "skin" else A[f"{pt['name']}_F"]
            uv = A[f"{nm}_uv"] if pt["kind"] == "skin" else A[f"{pt['name']}_uv"]
            key = sb["tex"]
            if key not in mats:
                rough = args.skin_rough if pt["kind"] == "skin" else args.flesh_rough
                spec = 0.5 if pt["kind"] == "skin" else args.flesh_spec
                mats[key] = omni_pbr_tex(f"/World/Looks/{Path(key).stem}", mdir / "tex" / key, rough, spec)
            prim = make_mesh(f"/World/food/{nm}", to_w(V0), F, uv, mats[key])
            subs.append((prim, F, pt["v0"], pt["n"]))
    # 이웃 가중치는 조각 전체 꼭짓점(부분을 이은 순서) 기준
    V0all = np.concatenate([A[f"{pt['name']}_V"].astype(float) for pt in parts])
    pieces.append(dict(idx=idx, Xr=Xr, nb=nb, w=w, V0=V0all, subs=subs))


def torn_off(Xr, P, r_link=0.003, tear=0.005):
    """11-22(reports/61 대파): 조각 입자가 찢겨 멀리 갈라졌으면(솔버 라벨은 그대로 한 조각) 가장 큰 덩어리와 따로 움직인 덩어리를 표시.
    입자 전체에 강체 맞춤을 하면 메쉬가 두 덩어리 사이 공중에 그려진다(대파 78입자 조각이 칼 면 47 + 쌓은 편 위 24 로 갈라져
    칼 아래 40 mm 높이에 떠 보임). 덩어리 = 3 mm 안 입자끼리 이은 것, '따로 움직임' = 큰 덩어리 맞춤으로 옮긴 처음 자리와 평균 5 mm 넘게 다름
    (대파처럼 처음부터 떨어진 겹은 함께 움직이므로 안 걸림). 없으면 None."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    pr = cKDTree(P).query_pairs(r_link, output_type="ndarray")
    cl = connected_components(coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(P), len(P))), directed=False)[1]
    sz = np.bincount(cl)
    if len(sz) < 2:
        return None
    c0 = int(np.argmax(sz))
    R, t = kabsch(Xr[cl == c0], P[cl == c0])
    off = np.zeros(len(P), bool)
    for c in range(len(sz)):
        m = cl == c
        if c != c0 and np.linalg.norm((P[m] - (Xr[m] @ R.T + t)).mean(0)) > tear:
            off |= m
    return off if off.any() else None


def deform(pc, Xf, r_max=0.004):
    P = Xf[pc["idx"]]
    R, t = kabsch(pc["Xr"], P)
    keep = None
    if len(P) >= 8 and np.mean(np.linalg.norm(P - (pc["Xr"] @ R.T + t), axis=1) >= r_max) > 0.1:
        off = torn_off(pc["Xr"], P)  # 11-22: 찢겨 갈라진 덩어리는 맞춤에서 뺌(그 덩어리 자리는 안 그려짐 — 작은 조각에서만 생김)
        if off is not None:
            keep = ~off
            R, t = kabsch(pc["Xr"][keep], P[keep])
    V = pc["V0"] @ R.T + t
    if args.residual > 0:
        res = P - (pc["Xr"] @ R.T + t)
        ok = np.linalg.norm(res, axis=1) < r_max
        if keep is not None:
            ok &= keep
        ww = pc["w"] * ok[pc["nb"]]
        V = V + args.residual * (ww[..., None] * res[pc["nb"]]).sum(1) / np.maximum(ww.sum(1, keepdims=True), 1e-9)
    if keep is not None:
        V = fold_torn(V, pc["nb"], pc["w"], keep, P)
    return V


def fold_torn(V, nb, w, keep, P):
    """11-22: 찢겨 나간 덩어리 쪽 꼭짓점(이웃 가중치 절반 넘게가 뺀 입자)을 남은 입자 중 가장 가까운 것 자리로 접어 넣는다.
    큰 덩어리 맞춤만 쓰면 찢기기 전 모양 그대로 그 부분이 칼날 아래 공중에 매달려 그려졌다(대파 꼭짓점 1326/2954, 날 끝 아래 2~10 mm).
    접힌 삼각형은 넓이 0 이라 안 보이고, 찢겨 나간 작은 덩어리 자리는 그리지 않는다."""
    wk = (w * keep[nb]).sum(1) / np.maximum(w.sum(1), 1e-12)
    torn = wk < 0.5
    if not torn.any():
        return V
    j = np.where(keep[nb[torn]], np.arange(nb.shape[1])[None, :], nb.shape[1]).min(1)  # 이웃 목록(가까운 순)에서 첫 남은 입자
    has = j < nb.shape[1]
    tgt = np.empty((int(torn.sum()), 3))
    tgt[has] = P[nb[torn][has, j[has]]]
    if (~has).any():  # 이웃 안에 남은 입자가 없으면 남은 입자 전체에서 가장 가까운 것
        from scipy.spatial import cKDTree
        kp = np.flatnonzero(keep)
        if kp.size:
            tgt[~has] = P[kp[cKDTree(P[kp]).query(V[torn][~has])[1]]]
        else:  # 11-28 reports/87 시험 2: 남은 입자가 하나도 없으면(조각 전체가 찢긴 쪽) 접지 않고 그 자리 — 빈 cKDTree 질의가 IndexError 로 실행을 멈췄음
            tgt[~has] = V[torn][~has]
    V = V.copy()
    V[torn] = tgt
    return V


# 12-10: ElRobot 팔(그림만) — 링크 메시(MuJoCo 컴파일된 꼭짓점)를 한 번 만들고 프레임마다 변환만 바꾼다
W4 = np.eye(4)
W4[:3, :3], W4[:3, 3] = R_PL, T_PL
arm_ops = []
if ARM is not None:
    arm_mats = {}
    for i in range(int(ARM["n_geoms"])):
        rgba = ARM[f"g{i}_rgba"]
        key = tuple(np.round(rgba[:3], 3))
        if key not in arm_mats:
            mpath = f"/World/Looks/arm_{len(arm_mats)}"
            mat = UsdShade.Material.Define(stage, mpath)
            sh = UsdShade.Shader.Define(stage, f"{mpath}/surface")
            sh.CreateIdAttr("UsdPreviewSurface")
            col = [0.82, 0.82, 0.80] if key[0] > 0.5 else [0.05, 0.05, 0.055]  # 모형 색: 회색 틀 → 밝은 회색, 서보 → 검정
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*col))
            sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.45 if key[0] > 0.5 else 0.35)
            mat.CreateSurfaceOutput().ConnectToSource(sh.CreateOutput("surface", Sdf.ValueTypeNames.Token))
            arm_mats[key] = mat
        Va, Fa = ARM[f"g{i}_V"].astype(float), ARM[f"g{i}_F"]
        mesh = make_mesh(f"/World/arm/g{i}", Va, Fa, None, arm_mats[key])
        mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(vertex_normals(Va, Fa).astype(np.float32)))
        arm_ops.append(UsdGeom.Xformable(mesh.GetPrim()).AddTransformOp())
    # 받침대(한빈 pedestal_onearm 대신 단순 상자): 받침 원점 아래로 조리대까지
    bL = ARM["base_L"].astype(float)
    ztop, zbot = bL[2, 3], args.pedestal_bottom
    hx, hy = 0.05, 0.05
    Vp = np.array([[x, y, z] for z in (zbot, ztop) for y in (-hy, hy) for x in (-hx, hx)], float)
    Vp = (Vp @ bL[:3, :3].T + np.array([bL[0, 3], bL[1, 3], 0.0]))
    pmat = UsdShade.Material.Define(stage, "/World/Looks/pedestal")
    psh = UsdShade.Shader.Define(stage, "/World/Looks/pedestal/surface")
    psh.CreateIdAttr("UsdPreviewSurface")
    psh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.25, 0.25, 0.27))
    psh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)
    pmat.CreateSurfaceOutput().ConnectToSource(psh.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    Vpw = to_w(Vp)
    pm = make_mesh("/World/arm_pedestal", Vpw, Fb, None, pmat)
    pm.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(vertex_normals(Vpw, Fb).astype(np.float32)))


def mat_to_pos_quat(M):
    return [float(v) for v in M[:3, 3]], [float(v) for v in matrix_to_quat_xyzw(M[:3, :3])]


def set_frame(f):
    Xf = X[f].astype(float)
    for pc in pieces:
        V = to_w(deform(pc, Xf))
        for prim, F, v0, n in pc["subs"]:
            Vp = V[v0:v0 + n].astype(np.float32)
            prim.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(Vp)))
            prim.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(vertex_normals(Vp, F).astype(np.float32)))
            used = Vp[np.unique(F)]
            prim.GetExtentAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*used.min(0).tolist()), Gf.Vec3f(*used.max(0).tolist())]))
    q = Q[f].astype(float)
    p = KnifePose(origin=np.array(q[:3]), yaw=float(q[3]) - math.pi / 2, roll=ROLL)
    knife_obj.set_position_orientation(position=to_w(p.origin).tolist(),
                                       orientation=[float(v) for v in matrix_to_quat_xyzw(R_PL @ np.stack(p.axes(), axis=1))])
    if ARM is not None:
        fa = min(f, len(ARM["geom_T"]) - 1)
        for i, op in enumerate(arm_ops):
            op.Set(Gf.Matrix4d(*(W4 @ ARM["geom_T"][fa, i].astype(float)).T.reshape(-1).tolist()))
        if "wrist" in cams:
            pos, quat = mat_to_pos_quat(W4 @ ARM["wrist_T"][fa].astype(float))
            cams["wrist"].set_position_orientation(position=pos, orientation=quat)
    if "orbit" in cams:
        ob = [float(v) for v in args.orbit.split(",")] + [-90.0, 270.0][len(args.orbit.split(",")) - 6:]
        cx, cy, cz, rad, hgt, _, a0, a1 = ob[:8]
        th = math.radians(a0 + (a1 - a0) * f / max(n_frames - 1, 1))
        eye = to_w([cx + rad * math.cos(th), cy + rad * math.sin(th), hgt])
        tgt = to_w([cx, cy, cz])
        cams["orbit"].set_position_orientation(position=[float(v) for v in eye], orientation=[float(v) for v in look_at(eye, tgt)])


set_frame(0)
for _ in range(args.warmup):  # 질감(png)은 비동기로 올라온다: 첫 장면 전에 충분히 그려 둔다(6번이면 첫 프레임이 검게 나왔다)
    og.sim.render()
writers = {c: imageio.get_writer(str(out / f"{c}.mp4"), fps=fps, codec="libx264", quality=8, macro_block_size=8) for c in cams}
(out / "frames").mkdir(exist_ok=True)
t_r = time.time()
for f in range(n_frames):
    set_frame(f)
    og.sim.render()
    for c, cam in cams.items():
        rgb = cam.get_obs()[0]["rgb"]
        rgb = (rgb.cpu().numpy() if hasattr(rgb, "cpu") else np.asarray(rgb))[:, :, :3].astype(np.uint8)
        writers[c].append_data(rgb)
        if f == 0 or f % int(round(2 * fps)) == 0:
            imageio.imwrite(out / "frames" / f"{c}_{f:04d}.png", rgb)
    if f % 50 == 0:
        print(f"  frame {f}/{n_frames} {time.time() - t_wall:.0f}s", flush=True)
for wtr in writers.values():
    wtr.close()
res = dict(run=str(run), frames=n_frames, fps=fps, wall_s=round(time.time() - t_wall, 1), render_s=round(time.time() - t_r, 1),
           residual=args.residual, pieces=len(pieces))
(out / "render.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
print(json.dumps(res, ensure_ascii=False), flush=True)
os._exit(0)
