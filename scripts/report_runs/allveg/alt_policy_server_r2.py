#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""alt_policy_server_r1.py (12-10) plus BF16 inference, for the all-vegetable policies (allveg/PLAN_policy_r1_ko.md §3, 2cdfe3fe; teammate).

r1 is left as it is. Everything r1 does is kept word for word (the worktree's own policy_server.py, unedited, with the two narrow patches:
diffusion top-frame resize to 224 x 224, smolvla rename_map cameras and the normalizer's state width). Three things are added, nothing else:
  1. torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32 are set True at start (FP32 work left outside autocast is TF32).
  2. Every select_action_reply call runs inside torch.autocast(<policy device>, dtype=torch.bfloat16). The reply is still converted to
     float32 numpy by policy_server.select_action_reply before it is sent (the client and the simulator are not the policy).
  3. During the first reply in which the model runs, forward hooks count the output dtype of every nn.Linear and nn.Conv2d call; the record
     (autocast state and dtype, TF32 flags, dtype counts, device, GPU, reply dtype) is written once to the json named by SERVER_PRECISION_JSON
     (never overwritten) and printed as "SERVER-PRECISION {...}". "ok" is True only when autocast was on in bfloat16 and every counted Linear
     output was bfloat16. The evaluation chain reads this file and does not count a cell's episodes without ok and a cuda device.
usage: SERVER_PRECISION_JSON=<out.json> alt_policy_server_r2.py <worktree> <policy_server.py arguments ...>"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROOF = os.environ.get("SERVER_PRECISION_JSON")
if not PROOF:
    sys.exit("usage: SERVER_PRECISION_JSON=<out.json> alt_policy_server_r2.py <worktree> <policy_server.py arguments ...>")
if os.path.exists(PROOF):
    sys.exit(f"refused: {PROOF} exists (a proof is never overwritten)")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dp224_resize_r1 as R  # noqa: E402

wt = Path(sys.argv[1]).resolve()
argv = sys.argv[2:]
sys.path[:0] = [str(wt / "scripts" / "cutting" / "policy"), str(wt / "scripts" / "cutting"), str(wt)]
import policy_server as PS  # noqa: E402

ck = Path(argv[argv.index("--ckpt") + 1])
cfg_type = json.loads((ck / "config.json").read_text())["type"]
if cfg_type not in ("diffusion", "smolvla"):
    sys.exit(f"refused: alt_policy_server_r2 serves diffusion and smolvla checkpoints only, not {cfg_type!r} (use policy_server.py)")
TOP = "observation.images.top"

# ---- r1's two patches, unchanged ----
if cfg_type == "diffusion":
    _orig_reply = PS.select_action_reply

    def _reply(policy, pre, post, obs, **kw):
        t = obs.get(TOP)
        if t is not None and tuple(t.shape[-2:]) != R.TOP_HW:
            img = (t.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)  # the client's uint8 frame, exactly (it was x / 255)
            obs = dict(obs)
            obs[TOP] = torch.from_numpy(R.resize_top(img)).permute(2, 0, 1).float() / 255.0
        return _orig_reply(policy, pre, post, obs, **kw)

    PS.select_action_reply = _reply
else:
    rename = json.loads((ck / "train_config.json").read_text()).get("rename_map") or {}
    if not rename:
        sys.exit("refused: a smolvla checkpoint without the training's rename_map")
    inverse = {v: k for k, v in rename.items()}
    _orig_cams = PS.checkpoint_cameras

    def _cams(input_features):  # the client's names of the cameras the training fed (the renamed ones); camera3 was never fed
        fed = [inverse[k] for k in input_features if k in inverse]
        return sorted(k[len("observation.images."):] for k in fed)

    PS.checkpoint_cameras = _cams

    # smolvla_base's config.json says a 6-wide state; the training fed the dataset's 7-wide state (SmolVLA pads it to max_state_dim) and the saved
    # normalizer holds 7-wide stats. The server slices the state to the config's width, so the width is taken from the saved normalizer instead.
    from safetensors.torch import load_file  # noqa: E402

    stats = next(ck.glob("policy_preprocessor_step_*_normalizer_processor.safetensors"))
    state_w = int(load_file(str(stats))["observation.state.mean"].shape[-1])
    _orig_load = PS.load_policy_checked

    def _load(policy_cls, source, cfg, **kw):
        import dataclasses
        policy = _orig_load(policy_cls, source, cfg, **kw)
        ft = policy.config.input_features["observation.state"]
        if tuple(ft.shape) != (state_w,):
            print(f"alt_policy_server_r2: state width {tuple(ft.shape)} in config.json -> {state_w} (the saved normalizer's)", flush=True)
            policy.config.input_features["observation.state"] = dataclasses.replace(ft, shape=(state_w,))
        return policy

    PS.load_policy_checked = _load

# ---- r2: BF16 autocast around every reply, and the one-time proof ----
_inner_reply = PS.select_action_reply
_proof = {"written": False}


def _bf16_reply(policy, pre, post, obs, **kw):
    dev = next(policy.parameters()).device.type
    counts, hooks = {}, []
    if not _proof["written"]:
        def hook(mod, inp, out):
            if torch.is_tensor(out):
                k = f"{type(mod).__name__}:{str(out.dtype).replace('torch.', '')}"
                counts[k] = counts.get(k, 0) + 1
                counts.setdefault("_autocast", (torch.is_autocast_enabled(dev), str(torch.get_autocast_dtype(dev)).replace("torch.", "")))

        hooks = [m.register_forward_hook(hook) for m in policy.modules() if isinstance(m, (torch.nn.Linear, torch.nn.Conv2d))]
    try:
        with torch.autocast(dev, dtype=torch.bfloat16):
            r = _inner_reply(policy, pre, post, obs, **kw)
    finally:
        for h in hooks:
            h.remove()
    if not _proof["written"] and any(k.startswith("Linear:") for k in counts):  # the first reply in which the model actually ran
        ac_on, ac_dtype = counts.pop("_autocast")
        lin = {k: v for k, v in counts.items() if k.startswith("Linear:")}
        rec = {"written": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "policy_type": cfg_type, "ckpt": str(ck), "device": dev,
               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
               "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32, "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
               "autocast_enabled": ac_on, "autocast_dtype": ac_dtype, "module_out_dtype_counts": counts,
               "reply_dtype": str(np.asarray(r).dtype), "torch": torch.__version__, "argv": argv,
               # the server shares the 12 GB card with the runner (about 3 GB): its own peak after the first model run, in MiB
               "cuda_max_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1) if dev == "cuda" else None,
               "cuda_max_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1) if dev == "cuda" else None}
        rec["ok"] = bool(ac_on and ac_dtype == "bfloat16" and lin and set(lin) == {"Linear:bfloat16"}
                         and rec["matmul_allow_tf32"] and rec["cudnn_allow_tf32"])
        with open(PROOF, "x") as f:
            json.dump(rec, f, indent=1)
        print("SERVER-PRECISION " + json.dumps(rec), flush=True)
        _proof["written"] = True
    return r


PS.select_action_reply = _bf16_reply

print(f"alt_policy_server_r2: {cfg_type} checkpoint {ck} (BF16 autocast, TF32 on, proof -> {PROOF})", flush=True)
sys.argv = [str(wt / "scripts" / "cutting" / "policy" / "policy_server.py")] + argv
PS.main()
