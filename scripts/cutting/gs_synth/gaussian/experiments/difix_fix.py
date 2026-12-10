"""[ours, using Difix3D+ (Wu et al., CVPR 2025) — nvidia/difix_ref] Fix the renders of pseudo_views.py with the
single-step diffusion model, each guided by its nearest real training photo. Runs on super in ~/tofu_gs/difix_venv.

Input : <views dir> (views.json, <name>.png), <scan> (the reference photos, cams.json for undistortion)
        --lora <difix_tune.py lora.pt>: the scene-adapted LoRA on top of difix_ref
Output: <views dir>/<name>_fix.jpg  (1280×720)
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path.home() / "tofu_gs/Difix3D/src"))
from pipeline_difix import DifixPipeline  # noqa: E402


def main():
    vd, scan = Path(sys.argv[1]), Path(sys.argv[2]); V = json.load(open(vd / "views.json"))
    lora = sys.argv[sys.argv.index("--lora") + 1] if "--lora" in sys.argv else None
    c = json.load(open(scan / "cams.json"))["wrist"]; K, D = np.array(c["K"]), np.array(c["dist"])
    res = [int(x) for x in sys.argv[sys.argv.index("--res") + 1:sys.argv.index("--res") + 3]] if "--res" in sys.argv else [1024, 576]
    osz = [int(x) for x in sys.argv[sys.argv.index("--outsize") + 1:sys.argv.index("--outsize") + 3]] if "--outsize" in sys.argv else [1280, 720]
    pipe = DifixPipeline.from_pretrained("nvidia/difix_ref", trust_remote_code=True, torch_dtype=torch.float16)
    pipe = pipe.to("cuda") if "--lowmem" not in sys.argv else pipe       # --lowmem: modules go to the GPU one at a time (below)
    pipe.set_progress_bar_config(disable=True)
    if "--lowmem" in sys.argv:                             # shared 12 GB card: model CPU offload (text encoder / UNet / VAE in turn), sliced attention
        pipe.enable_model_cpu_offload()
        try: pipe.enable_attention_slicing()
        except Exception: pass
        try: pipe.vae.enable_slicing()
        except Exception: pass
    if lora:
        from difix_tune import add_lora
        L = torch.load(lora); add_lora(pipe.unet, L["rank"], L["state"], L["targets"]); pipe.unet.half().eval()
    for v in V["views"]:
        ref = cv2.undistort(cv2.imread(str(scan / v["ref"])), K, D)
        img = Image.open(vd / f"{v['name']}.png").convert("RGB").resize(tuple(res))
        r = Image.fromarray(ref[:, :, ::-1]).resize(tuple(res))
        with torch.no_grad():
            o = pipe("remove degradation", image=img, ref_image=r, num_inference_steps=1, timesteps=[199], guidance_scale=0.0,
                     height=res[1], width=res[0]).images[0]
        o.resize(tuple(osz), Image.BICUBIC).save(vd / f"{v['name']}_fix.jpg", quality=95)
    print(f"{len(V['views'])} views fixed → {vd}")


if __name__ == "__main__":
    main()
