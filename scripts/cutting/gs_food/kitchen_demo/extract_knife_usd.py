# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Triangles, UVs and material of the sim knife's visual meshes (knife_wrist_v5b_visual.usda), in the knife link
frame, for the demo's knife Gaussians. Runs in the simfoundry-editor env (standalone usd-core).

usage: extract_knife_usd.py <usda> <out.npz>
"""
import json, sys
import numpy as np
from pxr import Usd, UsdGeom, UsdShade

stage = Usd.Stage.Open(sys.argv[1])
link = stage.GetPrimAtPath("/knife/knife_wrist_link")
cache = UsdGeom.XformCache()
T_link_inv = np.linalg.inv(np.array(cache.GetLocalToWorldTransform(link)).T)
out, info = {}, {}
for prim in stage.Traverse():
    if not prim.IsA(UsdGeom.Mesh) or "/visuals/" not in str(prim.GetPath()):
        continue
    name = prim.GetName(); m = UsdGeom.Mesh(prim)
    M = T_link_inv @ np.array(cache.GetLocalToWorldTransform(prim)).T          # mesh -> link (column vectors)
    P = np.array(m.GetPointsAttr().Get(), float); P = P @ M[:3, :3].T + M[:3, 3]
    cnt = np.array(m.GetFaceVertexCountsAttr().Get()); idx = np.array(m.GetFaceVertexIndicesAttr().Get())
    st = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
    uv = np.array(st.Get(), float) if st and st.Get() is not None else None
    interp = st.GetInterpolation() if st else None
    stidx = np.array(st.GetIndices()) if st and st.IsIndexed() else None
    tris, tri_uv = [], []
    off = 0
    for c in cnt:                                   # fan triangulation
        fv = idx[off:off + c]; fvi = np.arange(off, off + c)
        for j in range(1, c - 1):
            tris.append([fv[0], fv[j], fv[j + 1]])
            if uv is not None:
                sel = [fvi[0], fvi[j], fvi[j + 1]] if interp == "faceVarying" else [fv[0], fv[j], fv[j + 1]]
                if stidx is not None: sel = stidx[sel]
                tri_uv.append(uv[sel])
        off += c
    mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    tex, const = None, None
    if mat:
        for sh in mat.GetPrim().GetChildren():
            s = UsdShade.Shader(sh)
            t = s.GetInput("diffuse_texture"); c_ = s.GetInput("diffuse_color_constant")
            if t and t.Get() is not None: tex = str(t.Get().resolvedPath or t.Get().path)
            if c_ and c_.Get() is not None: const = list(map(float, c_.Get()))
    out[f"{name}_P"] = P; out[f"{name}_T"] = np.array(tris, int)
    if tri_uv: out[f"{name}_UV"] = np.array(tri_uv, float)
    info[name] = dict(material=str(mat.GetPath()) if mat else None, texture=tex, constant=const, interp=interp,
                      n_tri=len(tris), bbox=[P.min(0).round(4).tolist(), P.max(0).round(4).tolist()])
np.savez(sys.argv[2], info=json.dumps(info), **out)
print(json.dumps(info, indent=1))
