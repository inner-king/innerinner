#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""lerobot-train (LeRobot 0.6.1) with BF16 autocast and a one-time precision proof (PLAN_policy_r1_ko.md §3, 2cdfe3fe).

Why an environment variable and not --policy.use_amp: DiffusionConfig and SmolVLAConfig have no `dtype` field, so lerobot_train.py:246-260
turns use_amp=true into torch.get_autocast_dtype(device) = float16 on CUDA. With use_amp=false the Accelerator gets mixed_precision=None and
reads ACCELERATE_MIXED_PRECISION (accelerate/state.py:927); "bf16" wraps every training step in torch.autocast(dtype=bfloat16)
(lerobot_train.py:151). TF32 for the FP32 matmuls left outside autocast is already set by lerobot_train.py:292.

The first training step is run with forward hooks that record what actually happened (autocast state and dtype seen inside the model, the
output dtype of the first nn.Linear and nn.Conv2d to fire, the loss dtype, parameter dtypes, TF32 flags, GPU). The record goes to the json named
by PRECISION_PROOF_JSON and one line "PRECISION-PROOF {...}" in the log. The run stops (exit 3) after that step unless the Accelerator's mixed
precision is bf16, the first Linear's output is bfloat16 and matmul TF32 is on (§3 stop rule). Arguments are passed to lerobot-train unchanged;
--policy.use_amp=true is refused (it would mean FP16).

usage: PRECISION_PROOF_JSON=<out.json> train_bf16_r1.py <lerobot-train arguments ...>"""
import json
import os
import sys
import time

import torch  # noqa: E402
from lerobot.scripts import lerobot_train as LT  # noqa: E402

# Everything that acts runs only in the main process: with --num_workers > 0 the dataloader workers start with "spawn" and re-import this file as
# a module, where the argument checks, the proof-exists check and LT.main() must not run again.
PROOF = None
_orig_update = LT.update_policy
_done = False


def _count_params(model):
    all_, train = {}, {}
    for p in model.parameters():
        k = str(p.dtype).replace("torch.", "")
        all_[k] = all_.get(k, 0) + p.numel()
        if p.requires_grad:
            train[k] = train.get(k, 0) + p.numel()
    return all_, train


def _probe_update(train_metrics, policy, batch, optimizer, grad_clip_norm, accelerator, **kw):
    global _done
    if _done:
        return _orig_update(train_metrics, policy, batch, optimizer, grad_clip_norm, accelerator, **kw)
    dev = accelerator.device.type
    model = accelerator.unwrap_model(policy)
    seen, hooks = {}, []

    def watch(kind):
        def hook(mod, inp, out):
            t = out[0] if isinstance(out, (tuple, list)) else out
            if kind not in seen and torch.is_tensor(t):
                seen[kind] = {"module": type(mod).__name__, "out_dtype": str(t.dtype).replace("torch.", ""),
                              "autocast_enabled": torch.is_autocast_enabled(dev),
                              "autocast_dtype": str(torch.get_autocast_dtype(dev)).replace("torch.", "")}
        return hook

    for m in model.modules():
        if isinstance(m, torch.nn.Linear):
            hooks.append(m.register_forward_hook(watch("first_linear")))
        elif isinstance(m, torch.nn.Conv2d):
            hooks.append(m.register_forward_hook(watch("first_conv2d")))
    # update_policy calls policy.forward(batch) directly, which skips module hooks: the loss dtype is read by wrapping forward for this one step.
    orig_forward = policy.forward

    def forward_probe(*a, **k):
        r = orig_forward(*a, **k)
        watch("policy_forward_loss")(policy, a, r)
        return r

    policy.forward = forward_probe
    t0 = time.time()
    try:
        out = _orig_update(train_metrics, policy, batch, optimizer, grad_clip_norm, accelerator, **kw)
    finally:
        for h in hooks:
            h.remove()
        del policy.forward  # back to the class method
    all_p, train_p = _count_params(model)
    rec = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "first_step_s": round(time.time() - t0, 3),
        "policy_type": getattr(getattr(model, "config", None), "type", type(model).__name__),
        "accelerator_mixed_precision": accelerator.mixed_precision, "accelerator_native_amp": bool(getattr(accelerator, "native_amp", False)),
        "env_ACCELERATE_MIXED_PRECISION": os.environ.get("ACCELERATE_MIXED_PRECISION"),
        "device": str(accelerator.device),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "bf16_supported": bool(torch.cuda.is_bf16_supported()) if torch.cuda.is_available() else None,
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32, "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "seen": seen, "param_numel_by_dtype": all_p, "trainable_numel_by_dtype": train_p,
        "torch": torch.__version__, "argv": sys.argv[1:],
    }
    lin = seen.get("first_linear", {})
    rec["ok"] = (accelerator.mixed_precision == "bf16" and lin.get("out_dtype") == "bfloat16"
                 and rec["matmul_allow_tf32"] is True)
    with open(PROOF, "x") as f:
        json.dump(rec, f, indent=1)
    print("PRECISION-PROOF " + json.dumps(rec), flush=True)
    if not rec["ok"]:
        print("PRECISION-PROOF-FAIL: not BF16 autocast with TF32 (PLAN §3 stop rule); stopping", flush=True)
        sys.exit(3)
    _done = True
    return out


def main():
    global PROOF
    if any(a.replace(" ", "").lower() in ("--policy.use_amp=true", "--policy.use_amp=1") for a in sys.argv[1:]):
        sys.exit("refused: --policy.use_amp=true gives FP16 for diffusion/smolvla in LeRobot 0.6.1; this wrapper sets BF16 itself")
    if os.environ.get("ACCELERATE_MIXED_PRECISION", "bf16") != "bf16":
        sys.exit(f"refused: ACCELERATE_MIXED_PRECISION={os.environ['ACCELERATE_MIXED_PRECISION']!r} (this wrapper is BF16 only)")
    os.environ["ACCELERATE_MIXED_PRECISION"] = "bf16"  # before anything creates the Accelerator (train() makes it)
    PROOF = os.environ.get("PRECISION_PROOF_JSON")
    if not PROOF:
        sys.exit("usage: PRECISION_PROOF_JSON=<out.json> train_bf16_r1.py <lerobot-train arguments ...>")
    if os.path.exists(PROOF):
        sys.exit(f"refused: {PROOF} exists (a proof is never overwritten)")
    LT.update_policy = _probe_update
    sys.argv = ["lerobot-train"] + sys.argv[1:]
    return LT.main()


if __name__ == "__main__":
    sys.exit(main())
