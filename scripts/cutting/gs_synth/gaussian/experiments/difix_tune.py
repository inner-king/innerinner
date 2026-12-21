"""[ours, on Difix3D+ (Wu et al., CVPR 2025) — nvidia/difix_ref; scene adaptation as in GSFix3D (2025)] LoRA fine-tune
of the single-step Difix UNet on this kitchen: splat renders of views the splat never saw → the real photos.
Runs on super in ~/tofu_gs/difix_venv.

Input : <pair dirs>… (render_pairs.py: pairs.json, <i>_in.png, <i>_gt.jpg, <i>_ref.jpg, mask.png), --out dir
        --steps, --lr, --rank, --res W H (1024 576 = inference size)
Train : pairs with i % 10 != 0. Base UNet/VAE frozen (bf16), LoRA (rank r) on UNet attention + conv layers (fp32).
        Same forward as DifixPipeline: VAE-encode [render, ref] → UNet at t = 199 → DDPM step → decode frame 0.
        Loss = L2 between the predicted clean latent and the VAE latent of the photo, on latent cells fully outside
        the gripper mask (the gripper is in the photos, not in the splat). Pixel loss + LPIPS would need the decoder in
        the backward pass, which does not fit in the 12 GB card. Validation is in pixels (PSNR, LPIPS).
Output: <out>/lora.pt (peft state dict + config), <out>/val.json (PSNR / LPIPS on the i % 10 == 0 pairs: render,
        base Difix, tuned Difix), <out>/val.jpg (rows: render | base | tuned | photo)
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.utils.checkpoint
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path.home() / "tofu_gs/Difix3D/src"))
from pipeline_difix import DifixPipeline  # noqa: E402
import lpips  # noqa: E402
from peft import LoraConfig, inject_adapter_in_model, get_peft_model_state_dict, set_peft_model_state_dict  # noqa: E402

TARGETS = ["to_q", "to_k", "to_v", "to_out.0", "conv1", "conv2", "proj_in", "proj_out", "ff.net.2"]


def load_pipe():
    pipe = DifixPipeline.from_pretrained("nvidia/difix_ref", trust_remote_code=True, torch_dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe


def add_lora(unet, rank, state=None, targets=None):
    cfg = LoraConfig(r=rank, lora_alpha=rank, init_lora_weights="gaussian", target_modules=targets or TARGETS)
    inject_adapter_in_model(cfg, unet)
    for n, p in unet.named_parameters():
        p.requires_grad = "lora_" in n
        if "lora_" in n: p.data = p.data.float()
    if state is not None: set_peft_model_state_dict(unet, state)


class Net:
    def __init__(self, pipe, W, H):
        self.p, self.W, self.H = pipe, W, H
        ids = pipe.tokenizer("remove degradation", max_length=pipe.tokenizer.model_max_length, padding="max_length",
                             truncation=True, return_tensors="pt").input_ids.cuda()
        with torch.no_grad():
            self.emb = pipe.text_encoder(ids)[0].repeat(2, 1, 1)
        pipe.text_encoder.to("cpu"); torch.cuda.empty_cache()
        pipe.scheduler.set_timesteps(timesteps=[199], device="cuda"); self.t = pipe.scheduler.timesteps[0]

    def latent(self, x, ref):
        """training path: predicted clean latent of frame 0 (no decoder: it does not fit next to the UNet in 12 GB)"""
        p = self.p
        with torch.autocast("cuda", dtype=torch.bfloat16):
            with torch.no_grad():
                z = p.vae.encode(torch.cat([x, ref]).to(torch.bfloat16)).latent_dist.mean * p.vae.config.scaling_factor
            pred = p.unet(z, self.t, encoder_hidden_states=self.emb, return_dict=False)[0]
            return p.scheduler.step(pred.float(), self.t, z.float(), return_dict=False)[0].chunk(2)[0]

    def target(self, g):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            return (self.p.vae.encode(g.to(torch.bfloat16)).latent_dist.mean * self.p.vae.config.scaling_factor).float()

    def __call__(self, x, ref):
        """x, ref: 1×3×H×W in [-1, 1] → 1×3×H×W in [-1, 1]"""
        p = self.p
        with torch.autocast("cuda", dtype=torch.bfloat16):
            with torch.no_grad():
                z = p.vae.encode(torch.cat([x, ref]).to(torch.bfloat16)).latent_dist.sample() * p.vae.config.scaling_factor
            pred = p.unet(z, self.t, encoder_hidden_states=self.emb, return_dict=False)[0]
            z0 = p.scheduler.step(pred.float(), self.t, z.float(), return_dict=False)[0].chunk(2)[0]
            skips = p.vae.encoder.current_down_blocks

            def dec(z_):                                  # recomputed in backward: UNet and decoder activations never coexist
                p.vae.decoder.incoming_skip_acts = skips
                return p.vae.decode(z_, return_dict=False)[0][:1]
            z_ = (z0 / p.vae.config.scaling_factor).to(torch.bfloat16)
            out = torch.utils.checkpoint.checkpoint(dec, z_, use_reentrant=False) if torch.is_grad_enabled() else dec(z_)
        return out.float().clamp(-1, 1)


def img(path, W, H):
    a = np.asarray(Image.open(path).convert("RGB").resize((W, H), Image.BICUBIC), np.float32) / 127.5 - 1
    return torch.tensor(a).permute(2, 0, 1)[None].cuda()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("pairs", nargs="+"); ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=1500); ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16); ap.add_argument("--attn-only", action="store_true"); ap.add_argument("--res", type=int, nargs=2, default=[1024, 576])
    a = ap.parse_args(); W, H = a.res; out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    P = [dict(q, d=Path(d)) for d in a.pairs for q in json.load(open(Path(d) / "pairs.json"))]
    tr = [q for q in P if q["i"] % 10 != 0]; va = [q for q in P if q["i"] % 10 == 0]
    M = {d: (img(Path(d) / "mask.png", W, H)[:, :1] < 0).float() for d in a.pairs}            # 1 = use the pixel
    M = {Path(k): v for k, v in M.items()}
    pipe = load_pipe(); net = Net(pipe, W, H)
    lp = lpips.LPIPS(net="vgg").cuda().eval().requires_grad_(False)

    def evaluate(tag, rows=None):
        ps, lps = [], []
        for k, q in enumerate(va):
            x, r, g, m = img(q["d"] / q["in"], W, H), img(q["d"] / q["ref"], W, H), img(q["d"] / q["gt"], W, H), M[q["d"]]
            with torch.no_grad():
                y = x if tag == "render" else net(x, r)
                yc = y * m + g * (1 - m)
                ps.append(float(10 * torch.log10(4 / (((y - g) ** 2 * m).sum() / (m.sum() * 3)))))
                lps.append(float(lp(yc, g).mean()))
            if rows is not None and k < 5: rows.setdefault(k, []).append(((y[0].permute(1, 2, 0).cpu().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8))
        return {"psnr": round(float(np.mean(ps)), 2), "lpips": round(float(np.mean(lps)), 4)}

    rows = {}; res = {"pairs_train": len(tr), "pairs_val": len(va)}
    res["render"] = evaluate("render", rows); res["base_difix"] = evaluate("base", rows)
    print("val render", res["render"], "base Difix", res["base_difix"], flush=True)
    tg = ["to_q", "to_k", "to_v", "to_out.0"] if a.attn_only else TARGETS
    add_lora(pipe.unet, a.rank, targets=tg); pipe.unet.enable_gradient_checkpointing(); pipe.unet.train()
    params = [p for p in pipe.unet.parameters() if p.requires_grad]
    print(f"LoRA params {sum(p.numel() for p in params) / 1e6:.2f} M", flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0); t0 = time.time()
    for s in range(a.steps):
        q = random.choice(tr); x, r, g, m = img(q["d"] / q["in"], W, H), img(q["d"] / q["ref"], W, H), img(q["d"] / q["gt"], W, H), M[q["d"]]
        if random.random() < 0.5: x, r, g, m = x.flip(-1), r.flip(-1), g.flip(-1), m.flip(-1)
        zl = net.latent(x, r); zt = net.target(g); ml = (F.avg_pool2d(m, 8) > 0.99).float()
        loss = ((zl - zt) ** 2 * ml).sum() / (ml.sum() * 4)
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        if s % 100 == 0: print(f"step {s} loss {loss.item():.4f} {(time.time() - t0) / 60:.1f} min, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
    pipe.unet.eval()
    res["tuned_difix"] = evaluate("tuned", rows); res["steps"] = a.steps; res["minutes"] = round((time.time() - t0) / 60, 1)
    print("val tuned Difix", res["tuned_difix"], flush=True)
    torch.save({"rank": a.rank, "targets": tg, "state": get_peft_model_state_dict(pipe.unet)}, out / "lora.pt")
    json.dump(res, open(out / "val.json", "w"), indent=1)
    for k in rows: rows[k].append(((img(va[k]["d"] / va[k]["gt"], W, H)[0].permute(1, 2, 0).cpu().numpy() + 1) * 127.5).astype(np.uint8))
    G = np.vstack([np.hstack([np.asarray(Image.fromarray(c).resize((480, 270))) for c in rows[k]]) for k in sorted(rows)])
    Image.fromarray(G).save(out / "val.jpg", quality=88)


if __name__ == "__main__":
    main()
