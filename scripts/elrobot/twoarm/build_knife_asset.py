# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Builds the ElRobot asset with the wrist knife as a dynamic body fixed to Gripper_Base (coder 2, 2026-11-13). CPU only; not in the repo.

The v3 asset is copied to a new folder. The knife (repo knife asset, 0.18 kg) is referenced under /elrobot/knife_wrist
with its rigid body renamed knife_wrist_link (the arm's root link is already base_link), and a fixed joint attaches it to
Gripper_Base_v1_1 at the transform T_G_knife measured in the kinematic P1 pose (probe_twoarm.py, NO_GRAVITY=1). The knife
therefore carries its 0.18 kg into the arm's dynamics. Verification: the knife's world pose equals Gripper_Base's world
pose times T_G_knife at the zero pose, and the knife's centre of mass in the Gripper_Base frame is reported.

argv: src asset dir (the v3 final, which holds objects/), out asset dir (must not exist), knife usd (repo knife), T json.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation as Rot

SRC, OUT, KNIFE, TJSON = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
ROBOT_REL = Path("objects/robot/elrobot/usd/elrobot.usda")
KNIFE_NAME = "knife_wrist.usda"
T = np.array(json.load(open(TJSON))["T_G_knife"])

out = Path(OUT)
assert not out.exists(), out
shutil.copytree(SRC, out)
usd_dir = out / ROBOT_REL.parent

# 1. the knife file, its rigid body renamed (the file is text USD)
text = Path(KNIFE).read_text(encoding="utf-8")
assert text.count('def Xform "base_link"') == 1, "knife file layout changed"
# the material bindings point at /knife/Looks, outside the referenced rigid body; they are visual only, so they are removed
import re
text = re.sub(r'\n[ \t]*rel material:binding\s*=\s*</knife/Looks/[^>]*>', '', text)
(usd_dir / KNIFE_NAME).write_text(text.replace('def Xform "base_link"', 'def Xform "knife_wrist_link"'), encoding="utf-8")

# 2. the robot stage: reference the knife, add the fixed joint
stage = Usd.Stage.Open(str(out / ROBOT_REL))
assert stage.GetPrimAtPath("/elrobot/Gripper_Base_v1_1").IsValid()
assert stage.GetPrimAtPath("/elrobot/joints").IsValid()
# the rigid body itself is the direct child of the robot prim (OmniGibson takes links from there; a wrapper Xform
# makes a second root and the robot fails to load)
knife = stage.DefinePrim("/elrobot/knife_wrist_link", "Xform")
knife.GetReferences().AddReference("./" + KNIFE_NAME, Sdf.Path("/knife/knife_wrist_link"))
# the knife body starts at Gripper_Base x T in the robot frame: PhysX takes the starting pose from the body's transform,
# so a joint alone would snap it into place on the first step
_tc = Usd.TimeCode.Default()


def _mat(m):
    return np.array([[m[i][j] for j in range(4)] for i in range(4)]).T


_P = _mat(UsdGeom.Xformable(stage.GetPrimAtPath("/elrobot")).ComputeLocalToWorldTransform(_tc))
_G = _mat(UsdGeom.Xformable(stage.GetPrimAtPath("/elrobot/Gripper_Base_v1_1")).ComputeLocalToWorldTransform(_tc))
_local = np.linalg.inv(_P) @ _G @ T
_xf = UsdGeom.Xformable(knife)
_xf.ClearXformOpOrder()
_xf.AddTranslateOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*[float(v) for v in _local[:3, 3]]))
_q = Rot.from_matrix(_local[:3, :3]).as_quat()
_xf.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(float(_q[3]), float(_q[0]), float(_q[1]), float(_q[2])))
joint = UsdPhysics.FixedJoint.Define(stage, "/elrobot/joints/knife_wrist_joint")
joint.CreateBody0Rel().SetTargets([Sdf.Path("/elrobot/Gripper_Base_v1_1")])
joint.CreateBody1Rel().SetTargets([Sdf.Path("/elrobot/knife_wrist_link")])
quat = Rot.from_matrix(T[:3, :3]).as_quat()  # xyzw
joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*[float(v) for v in T[:3, 3]]))
joint.CreateLocalRot0Attr().Set(Gf.Quatf(float(quat[3]), float(quat[0]), float(quat[1]), float(quat[2])))
joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0, 0, 0))
joint.CreateLocalRot1Attr().Set(Gf.Quatf(1, 0, 0, 0))
stage.GetRootLayer().Save()

# 3. verification on the saved file
st = Usd.Stage.Open(str(out / ROBOT_REL))
tc = Usd.TimeCode.Default()


def mat(m):
    return np.array([[m[i][j] for j in range(4)] for i in range(4)]).T


G = mat(UsdGeom.Xformable(st.GetPrimAtPath("/elrobot/Gripper_Base_v1_1")).ComputeLocalToWorldTransform(tc))
K = mat(UsdGeom.Xformable(st.GetPrimAtPath("/elrobot/knife_wrist_link")).ComputeLocalToWorldTransform(tc))
G_knife_world = G @ T
err_mm = float(np.linalg.norm(K[:3, 3] - G_knife_world[:3, 3])) * 1000
rot_err = float(np.degrees(np.linalg.norm(Rot.from_matrix(K[:3, :3].T @ G_knife_world[:3, :3]).as_rotvec())))
mass = st.GetPrimAtPath("/elrobot/knife_wrist_link").GetAttribute("physics:mass").Get()
# the file leaves physics:centerOfMass unset, so PhysX takes the centre of mass from the colliders: the volume centroid of
# the convex colliders (uniform density), in the knife frame
from scipy.spatial import ConvexHull
_vols, _cents = [], []
_kl = st.GetPrimAtPath("/elrobot/knife_wrist_link")
for _c in Usd.PrimRange(_kl):
    if _c.IsA(UsdGeom.Mesh) and _c.HasAPI(UsdPhysics.CollisionAPI):
        _pts = np.array(UsdGeom.Mesh(_c).GetPointsAttr().Get(_tc), dtype=float)
        _Wc = _mat(UsdGeom.Xformable(_c).ComputeLocalToWorldTransform(_tc))
        _pts = (np.linalg.inv(_mat(UsdGeom.Xformable(_kl).ComputeLocalToWorldTransform(_tc))) @ _Wc @ np.c_[_pts, np.ones(len(_pts))].T).T[:, :3]
        _h = ConvexHull(_pts)
        _ctr = _pts.mean(0)
        for _sf in _h.simplices:
            _a, _b, _cc = _pts[_sf[0]] - _ctr, _pts[_sf[1]] - _ctr, _pts[_sf[2]] - _ctr
            _v = abs(np.dot(_a, np.cross(_b, _cc))) / 6.0
            _vols.append(_v)
            _cents.append((_ctr + _pts[_sf[0]] + _pts[_sf[1]] + _pts[_sf[2]]) / 4.0)
_vols = np.array(_vols)
com = (np.array(_cents) * _vols[:, None]).sum(0) / _vols.sum()
com_G = T[:3, :3] @ com + T[:3, 3]
summary = {"knife_origin_error_mm": round(err_mm, 4), "knife_rotation_error_deg": round(rot_err, 4),
           "knife_mass_kg": mass, "knife_com_collider_volume_in_knife_frame_m": [round(float(v), 4) for v in com],
           "design_note_com_in_knife_frame_m": [-0.047, 0.0, 0.032],
           "knife_com_in_gripper_base_m": [round(float(v), 5) for v in com_G],
           "research_knife_centroid_gripper_base_m": [0.000334, 0.115668, -0.09779],
           "asset": str(out / ROBOT_REL), "knife_prim": "/elrobot/knife_wrist_link"}
(out.parent / (out.name + "_knife_build.json")).write_text(json.dumps(summary, indent=1), encoding="utf-8")
print(json.dumps(summary, indent=1))
