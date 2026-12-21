"""[ours] Fix one region of a trained 3DGS model by hand-picked boxes (robot base frame), e.g. the textureless cutting board
that the SfM-pose model (k1207ba) learned as an opaque dome 5–10 cm above the board: right from above, fog from low views.

  --drop  box   : Gaussians of <ply> inside are removed (the dome)
  --swap  box   : Gaussians of <ply> inside are removed and those of --donor inside are added (the board surface from a model
                  that has it flat), SH coefficients kept; both models must share the frame (ARKit; k1207ba poses were Sim3-aligned
                  back to ARKit by arkit_sfm.py)
  box = xmin,xmax,ymin,ymax,zmin,zmax in metres, base frame = T_ark_base⁻¹ · x_ARKit + (0, 0, --zshift) (as export_base3.sh)

Input : <ply> (gs_train save_ply layout, ARKit frame), --tlevel locate/T_level.json, optional --donor <ply> (same layout)
Output: <out.ply> (same layout, ARKit frame); prints counts
"""
import argparse, json
import numpy as np
from plyfile import PlyData, PlyElement

ap = argparse.ArgumentParser(); ap.add_argument("ply"); ap.add_argument("out")
ap.add_argument("--tlevel", required=True); ap.add_argument("--zshift", type=float, default=0.143)
ap.add_argument("--drop", action="append", default=[]); ap.add_argument("--swap", action="append", default=[])
ap.add_argument("--donor", default=None)
a = ap.parse_args()
Ti = np.linalg.inv(np.array(json.load(open(a.tlevel))["T_ark_base"]))


def inside(v, boxes):
    x = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64); b = x @ Ti[:3, :3].T + Ti[:3, 3]; b[:, 2] += a.zshift
    m = np.zeros(len(x), bool)
    for s in boxes:
        x0, x1, y0, y1, z0, z1 = map(float, s.split(","))
        m |= (b[:, 0] >= x0) & (b[:, 0] < x1) & (b[:, 1] >= y0) & (b[:, 1] < y1) & (b[:, 2] >= z0) & (b[:, 2] < z1)
    return m


v = PlyData.read(a.ply)["vertex"].data
rm = inside(v, a.drop + a.swap); keep = v[~rm]; add = None
if a.swap:
    d = PlyData.read(a.donor)["vertex"].data
    assert d.dtype.names == v.dtype.names, "donor ply layout differs (SH degree?)"
    add = d[inside(d, a.swap)]; keep = np.concatenate([keep, add])
PlyData([PlyElement.describe(keep, "vertex")]).write(a.out)
print(f"{len(v)} − {rm.sum()} + {0 if add is None else len(add)} = {len(keep)}")
