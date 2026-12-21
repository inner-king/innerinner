#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""The policy server of the two candidates of POLICY_ALT_DP_SMOLVLA_r1 (8b4113aa; teammate, 12-10): the worktree's own policy_server.py, unedited,
imported and run with two narrow patches that apply ONLY to these checkpoint types (an ACT or any other checkpoint is refused here: those keep the
plain server, byte for byte):
  diffusion  the top frame the client sends (224 x 304) goes through dp224_resize_r1.resize_top (PIL BILINEAR to 224 x 224) before the policy's
             preprocessor, the same function the DP dataset copy used (dp224_convert_r1.py); the wrist and the state are untouched.
  smolvla    the checkpoint was trained with --rename_map (top -> camera1, wrist -> camera2) and its saved preprocessor renames the observation keys
             itself; the server is told the cameras the client sends (the rename map's keys) instead of the checkpoint's own names (camera1..3).
usage: alt_policy_server_r1.py <worktree> <policy_server.py arguments ...>   (the same arguments as policy_server.py: --ckpt --port --device --task ...)"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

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
    sys.exit(f"refused: alt_policy_server_r1 serves diffusion and smolvla checkpoints only, not {cfg_type!r} (use policy_server.py)")
TOP = "observation.images.top"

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
            print(f"alt_policy_server_r1: state width {tuple(ft.shape)} in config.json -> {state_w} (the saved normalizer's)", flush=True)
            policy.config.input_features["observation.state"] = dataclasses.replace(ft, shape=(state_w,))
        return policy

    PS.load_policy_checked = _load

print(f"alt_policy_server_r1: {cfg_type} checkpoint {ck}", flush=True)
sys.argv = [str(wt / "scripts" / "cutting" / "policy" / "policy_server.py")] + argv
PS.main()
