"""[ours, using Difix3D+ (Wu et al., CVPR 2025) — nvidia/difix_ref] Clean novel-view splat renders with the single-step
diffusion model, each guided by the nearest real training photo. Runs on super in ~/tofu_gs/difix_venv.

Input : <views dir> (gs_views.py output: top/behind/left/right.png), <scan dir> (samples.jsonl, cams.json, images)
Output: <out dir>/<view>.png (Difix output, 1024×576), <view>_ref.jpg (the reference photo, undistorted)
Note  : the output is the model's guess where the render is broken — not a measurement; nothing from it goes into
        the obstacle map.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path.home() / "tofu_gs/Difix3D/src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_difix import DifixPipeline  # noqa: E402
from gs_views import VIEWS, c2w  # noqa: E402


def nearest(S, T):
    p, z = T[:3, 3], T[:3, 2]
    best = min(S, key=lambda s: np.linalg.norm(np.array(s["T_base_link"])[:3, 3] - p)
               + 0.25 * (1 - np.array(s["T_base_link"])[:3, 2] @ z))
    return best


def main():
    vd, scan, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
    S = [json.loads(l) for l in open(scan / "samples.jsonl")]
    C = json.load(open(scan / "cams.json"))
    pipe = DifixPipeline.from_pretrained("nvidia/difix_ref", trust_remote_code=True, torch_dtype=torch.float16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    for name, (cam, tgt) in VIEWS.items():
        s = nearest(S, c2w(cam, tgt)); c = C[s.get("cam", "wrist")]
        ref = cv2.undistort(cv2.imread(str(scan / s["files"]["wrist"])), np.array(c["K"]), np.array(c["dist"]))
        cv2.imwrite(str(out / f"{name}_ref.jpg"), ref)
        img = Image.open(vd / f"{name}.png").convert("RGB").resize((1024, 576))
        r = Image.fromarray(ref[:, :, ::-1]).resize((1024, 576))
        with torch.no_grad():
            o = pipe("remove degradation", image=img, ref_image=r, num_inference_steps=1, timesteps=[199], guidance_scale=0.0,
                     height=576, width=1024).images[0]
        o.save(out / f"{name}.png")
        print(name, "ref", s["name"], flush=True)


if __name__ == "__main__":
    main()
