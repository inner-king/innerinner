#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Paired before/after evaluation + 1-chunk inference benchmark for Colab L4 π0.5 LoRA smoke runs.

Loads pi05_base (pinned revision, Blocker A log verified) and the trained LoRA adapter once in a single
process, evaluates 128 fixed ds_main frames with fixed pre-generated (noise, time) tensors across:
  - P0a: disable_adapter() -> L_before
  - P0b: disable_adapter() -> L_repeat
  - P1:  adapter enabled   -> L_after
  - (optional record-only) r6 adapter -> L_r6 (never affects verdict; skipped on error)
and then runs the 1-chunk L4 inference benchmark in the same process to avoid a second model load.

Pre-registered judgement criteria (DECISIONS_ko.md 2026-12-06 23:28):
  (c1) All 3*N (384) evaluation losses are finite.
  (c2) mean(d) < 0 and t <= -1.66, where d = L_after - L_before and t = mean(d) / (sd(d) / sqrt(N)).
  (c3) mean(|r|) < |mean(d)| / 10, where r = L_repeat - L_before; failure yields INCONCLUSIVE.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch

DEFAULT_SEED = 20261206  # [hand] DECISIONS_ko.md 2026-12-06 23:28
DEFAULT_N_SAMPLES = 128  # [hand]
DEFAULT_BATCH_SIZE = 8
T_THRESHOLD = -1.66  # [hand] one-sided ~5% for df=127
REPEAT_NOISE_RATIO = 10.0  # [hand] mean|r| < |mean(d)| / 10


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def select_sample_indices(total_frames: int, n_samples: int = DEFAULT_N_SAMPLES, seed: int = DEFAULT_SEED) -> list[int]:
    if n_samples <= 0 or n_samples > total_frames:
        raise ValueError(f"n_samples={n_samples} out of range for total_frames={total_frames}")
    rng = np.random.default_rng(seed)
    return sorted(int(x) for x in rng.choice(total_frames, size=n_samples, replace=False))


def pregenerate_noise_and_time(
    n_samples: int,
    chunk_size: int,
    max_action_dim: int,
    *,
    beta_alpha: float = 1.5,
    beta_beta: float = 1.0,
    scale: float = 0.999,
    offset: float = 0.001,
    seed: int = DEFAULT_SEED,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pre-generate deterministic float32 (noise, time) matching flow_matching.sample_noise/sample_time_beta."""
    rng = np.random.default_rng(seed + 1)
    noise = torch.from_numpy(rng.standard_normal((n_samples, chunk_size, max_action_dim)).astype(np.float32))
    t_beta = rng.beta(beta_alpha, beta_beta, size=(n_samples,))
    t = torch.from_numpy((t_beta * scale + offset).astype(np.float32))
    return noise, t


def judge_paired_eval(
    l_before: Sequence[float],
    l_repeat: Sequence[float],
    l_after: Sequence[float],
) -> dict[str, Any]:
    """Apply fixed pre-registered paired-evaluation criteria (c1)/(c2)/(c3)."""
    n = len(l_before)
    if n < 2 or len(l_repeat) != n or len(l_after) != n:
        raise ValueError(f"mismatched/short loss arrays: {len(l_before)}, {len(l_repeat)}, {len(l_after)}")

    all_vals = list(l_before) + list(l_repeat) + list(l_after)
    c1_all_finite = all(isinstance(v, (int, float, np.floating)) and math.isfinite(float(v)) for v in all_vals)
    if not c1_all_finite:
        return {
            "overall": "FAIL",
            "reason": "non_finite_loss",
            "c1_all_finite": False,
            "c2_improved": False,
            "c3_repeat_valid": False,
            "n_samples": n,
            "d_stats": {"mean": None, "sd": None, "t": None, "n_neg": None},
            "r_stats": {"mean_abs": None, "max_abs": None},
        }

    lb = np.asarray(l_before, dtype=np.float64)
    lr = np.asarray(l_repeat, dtype=np.float64)
    la = np.asarray(l_after, dtype=np.float64)
    d = la - lb
    r = lr - lb

    mean_d = float(np.mean(d))
    sd_d = float(np.std(d, ddof=1))
    se_d = sd_d / math.sqrt(n)
    if se_d == 0.0:
        t_stat = float("-inf") if mean_d < 0.0 else (float("inf") if mean_d > 0.0 else 0.0)
    else:
        t_stat = float(mean_d / se_d)
    n_neg = int(np.sum(d < 0.0))

    abs_r = np.abs(r)
    mean_abs_r = float(np.mean(abs_r))
    max_abs_r = float(np.max(abs_r))

    c3_repeat_valid = bool(mean_abs_r < (abs(mean_d) / REPEAT_NOISE_RATIO))
    c2_improved = bool((mean_d < 0.0) and (t_stat <= T_THRESHOLD))

    if not c3_repeat_valid:
        overall = "INCONCLUSIVE"
        reason = f"repeat_noise_too_large(mean_abs_r={mean_abs_r:.6g} >= |mean_d|/10={abs(mean_d)/REPEAT_NOISE_RATIO:.6g})"
    elif c2_improved:
        overall = "PASS"
        reason = f"paired_loss_decreased(mean_d={mean_d:.6g}, t={t_stat:.4f} <= {T_THRESHOLD})"
    else:
        overall = "FAIL"
        reason = f"no_significant_decrease(mean_d={mean_d:.6g}, t={t_stat:.4f})"

    return {
        "overall": overall,
        "reason": reason,
        "c1_all_finite": True,
        "c2_improved": c2_improved,
        "c3_repeat_valid": c3_repeat_valid,
        "n_samples": n,
        "d_stats": {
            "mean": mean_d,
            "sd": sd_d,
            "t": t_stat if math.isfinite(t_stat) else str(t_stat),
            "n_neg": n_neg,
        },
        "r_stats": {
            "mean_abs": mean_abs_r,
            "max_abs": max_abs_r,
        },
    }


def eval_batches_with_fixed_noise(
    policy: Any,
    core_model: Any,
    batches: Sequence[dict[str, Any]],
    noise_all: torch.Tensor,
    time_all: torch.Tensor,
    *,
    prepare_batch: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    autocast_ctx: Callable[[], contextlib.AbstractContextManager] = contextlib.nullcontext,
) -> list[float]:
    """Evaluate per-sample losses with fixed pre-generated (noise, time) injected into core_model."""
    orig_noise = core_model.sample_noise
    orig_time = core_model.sample_time
    offset = 0
    losses_out: list[float] = []

    def _fixed_noise(shape, device):
        bsize = int(shape[0])
        sl = noise_all[offset : offset + bsize]
        if tuple(sl.shape) != tuple(shape):
            raise RuntimeError(f"noise shape mismatch: expected {tuple(shape)}, got {tuple(sl.shape)}")
        return sl.to(device=device, dtype=torch.float32)

    def _fixed_time(bsize, device):
        b = int(bsize)
        return time_all[offset : offset + b].to(device=device, dtype=torch.float32)

    core_model.sample_noise = _fixed_noise
    core_model.sample_time = _fixed_time
    policy.eval()
    try:
        with torch.no_grad():
            for raw_batch in batches:
                batch = prepare_batch(raw_batch) if prepare_batch is not None else raw_batch
                with autocast_ctx():
                    per_sample, _ = policy.forward(batch, reduction="none")
                vals = [float(x) for x in per_sample.detach().float().cpu().tolist()]
                losses_out.extend(vals)
                offset += len(vals)
    finally:
        core_model.sample_noise = orig_noise
        core_model.sample_time = orig_time

    if offset != int(noise_all.shape[0]):
        raise RuntimeError(f"evaluated {offset} samples, expected {int(noise_all.shape[0])}")
    return losses_out


def run_paired_eval_passes(
    peft_policy: Any,
    core_model: Any,
    batches: Sequence[dict[str, Any]],
    noise_all: torch.Tensor,
    time_all: torch.Tensor,
    *,
    prepare_batch: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    autocast_ctx: Callable[[], contextlib.AbstractContextManager] = contextlib.nullcontext,
    r6_eval_fn: Callable[[], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run P0a (adapter off), P0b (adapter off), P1 (adapter on), optional record-only r6, and judge."""
    with peft_policy.disable_adapter():
        l_before = eval_batches_with_fixed_noise(
            peft_policy, core_model, batches, noise_all, time_all,
            prepare_batch=prepare_batch, autocast_ctx=autocast_ctx,
        )
    with peft_policy.disable_adapter():
        l_repeat = eval_batches_with_fixed_noise(
            peft_policy, core_model, batches, noise_all, time_all,
            prepare_batch=prepare_batch, autocast_ctx=autocast_ctx,
        )
    l_after = eval_batches_with_fixed_noise(
        peft_policy, core_model, batches, noise_all, time_all,
        prepare_batch=prepare_batch, autocast_ctx=autocast_ctx,
    )

    verdict = judge_paired_eval(l_before, l_repeat, l_after)

    r6_record: dict[str, Any] = {"status": "skipped", "error": None}
    if r6_eval_fn is not None:
        try:
            r6_res = r6_eval_fn()
            l_r6 = [float(x) for x in r6_res["L_r6"]]
            d_r6 = np.asarray(l_r6, dtype=np.float64) - np.asarray(l_before, dtype=np.float64)
            r6_record = {
                "status": "ok",
                "adapter_sha256": r6_res.get("adapter_sha256"),
                "lora_alpha": r6_res.get("lora_alpha"),
                "L_r6": l_r6,
                "d_r6_vs_before": {
                    "mean": float(np.mean(d_r6)),
                    "sd": float(np.std(d_r6, ddof=1)),
                    "n_neg": int(np.sum(d_r6 < 0.0)),
                },
                "error": None,
            }
        except Exception as exc:  # record-only: never affects verdict
            r6_record = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

    return {
        "L_before": l_before,
        "L_repeat": l_repeat,
        "L_after": l_after,
        "verdict": verdict,
        "d_stats": verdict["d_stats"],
        "r_stats": verdict["r_stats"],
        "r6_record_only": r6_record,
    }


def _load_base_with_blocker_a_check(policy_cls: Any, snap_dir: Path, cfg: Any) -> Any:
    """Load pi05_base from local snapshot and assert Blocker A weight-loading confirmation."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        base = policy_cls.from_pretrained(str(snap_dir), config=cfg)
    captured = buf.getvalue()
    if captured:
        sys.stdout.write(captured)
        sys.stdout.flush()
    if "Returning model without loading pretrained weights" in captured or "Could not load state dict" in captured:
        raise RuntimeError("Blocker A: pi05_base reported unloaded pretrained weights during paired eval")
    if "Loaded state dict from model.safetensors" not in captured:
        raise RuntimeError("Blocker A: pi05_base load missing 'Loaded state dict from model.safetensors'")
    return base


def _run_vm_cli(args: argparse.Namespace) -> int:
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    from peft import PeftConfig, PeftModel
    from torch.utils.data import DataLoader, Subset

    ckpt = Path(args.ckpt)
    snap = Path(args.hf_cache) / "models--lerobot--pi05_base" / "snapshots" / args.base_rev
    if not snap.is_dir():
        raise FileNotFoundError(f"missing local pi05_base snapshot: {snap}")

    cfg = PreTrainedConfig.from_pretrained(str(ckpt))
    cfg.device = "cuda"
    cfg.n_action_steps = 20
    pc = PeftConfig.from_pretrained(str(ckpt))

    # Load pi05_base ONCE and wrap with PeftModel (keeping PeftModel so disable_adapter() works)
    base = _load_base_with_blocker_a_check(get_policy_class(cfg.type), snap, cfg)
    peft_policy = PeftModel.from_pretrained(base, str(ckpt), config=pc, is_trainable=False)
    peft_policy.to("cuda").eval()
    core_model = peft_policy.base_model.model.model

    pre, post = make_pre_post_processors(
        peft_policy.base_model.model.config,
        pretrained_path=str(ckpt),
        preprocessor_overrides={"device_processor": {"device": "cuda"}},
    )

    ds_meta = LeRobotDatasetMetadata(args.repo_id, root=args.dataset_root)
    delta_ts = resolve_delta_timestamps(peft_policy.base_model.model.config, ds_meta)
    ds = LeRobotDataset(args.repo_id, root=args.dataset_root, delta_timestamps=delta_ts)
    indices = select_sample_indices(len(ds), n_samples=args.n_samples, seed=args.seed)

    # Record episode/frame indices from dataset metadata table
    ep_indices: list[int] = []
    frame_indices: list[int] = []
    for idx in indices:
        row = ds.hf_dataset[idx]
        ep_val = row.get("episode_index")
        fr_val = row.get("frame_index")
        ep_indices.append(int(ep_val.item() if hasattr(ep_val, "item") else ep_val))
        frame_indices.append(int(fr_val.item() if hasattr(fr_val, "item") else fr_val))

    loader = DataLoader(Subset(ds, indices), batch_size=args.batch_size, shuffle=False, num_workers=0)
    batches = list(loader)

    mcfg = core_model.config
    noise_all, time_all = pregenerate_noise_and_time(
        len(indices),
        int(mcfg.chunk_size),
        int(mcfg.max_action_dim),
        beta_alpha=float(mcfg.time_sampling_beta_alpha),
        beta_beta=float(mcfg.time_sampling_beta_beta),
        scale=float(mcfg.time_sampling_scale),
        offset=float(mcfg.time_sampling_offset),
        seed=args.seed,
    )

    autocast_bf16 = lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16)

    r6_eval_fn = None
    if args.r6_adapter_dir and Path(args.r6_adapter_dir).is_dir():
        r6_dir = Path(args.r6_adapter_dir)

        def _eval_r6() -> dict[str, Any]:
            r6_w = r6_dir / "adapter_model.safetensors"
            r6_cfg_p = r6_dir / "adapter_config.json"
            r6_alpha = json.loads(r6_cfg_p.read_text(encoding="utf-8")).get("lora_alpha") if r6_cfg_p.is_file() else None
            r6_sha = sha256_file(r6_w) if r6_w.is_file() else None
            peft_policy.load_adapter(str(r6_dir), adapter_name="r6", is_trainable=False)
            try:
                peft_policy.set_adapter("r6")
                peft_policy.to("cuda").eval()
                l_r6 = eval_batches_with_fixed_noise(
                    peft_policy, core_model, batches, noise_all, time_all,
                    prepare_batch=pre, autocast_ctx=autocast_bf16,
                )
                return {"L_r6": l_r6, "adapter_sha256": r6_sha, "lora_alpha": r6_alpha}
            finally:
                peft_policy.set_adapter("default")
                if hasattr(peft_policy, "delete_adapter"):
                    peft_policy.delete_adapter("r6")

        r6_eval_fn = _eval_r6

    res = run_paired_eval_passes(
        peft_policy,
        core_model,
        batches,
        noise_all,
        time_all,
        prepare_batch=pre,
        autocast_ctx=autocast_bf16,
        r6_eval_fn=r6_eval_fn,
    )

    ac_p = ckpt / "adapter_config.json"
    ac = json.loads(ac_p.read_text(encoding="utf-8")) if ac_p.is_file() else {}
    aw_p = ckpt / "adapter_model.safetensors"
    out_doc = {
        "schema": "elrobot_pi05_paired_eval/v1",
        "seed": args.seed,
        "n_samples": len(indices),
        "batch_size": args.batch_size,
        "dtype": "bfloat16",
        "indices": indices,
        "episode_indices": ep_indices,
        "frame_indices": frame_indices,
        "adapter_path": str(ckpt),
        "adapter_sha256": sha256_file(aw_p) if aw_p.is_file() else None,
        "lora_r": ac.get("r"),
        "lora_alpha": ac.get("lora_alpha"),
        **res,
    }
    out_p = Path(args.out_json)
    out_p.write_text(json.dumps(out_doc, indent=2) + "\n", encoding="utf-8")
    print("[pi05] paired_eval:", json.dumps({
        "verdict": out_doc["verdict"],
        "lora_alpha": out_doc["lora_alpha"],
        "adapter_sha256": out_doc["adapter_sha256"],
        "r6_status": out_doc["r6_record_only"]["status"],
    }))

    # Run 1-chunk L4 inference benchmark in the SAME process (reusing loaded model)
    if args.bench_json:
        peft_policy.set_adapter("default")
        policy_for_infer = peft_policy.base_model.model
        policy_for_infer.eval()
        torch.cuda.reset_peak_memory_stats()
        obs = {
            "task": "dice the tofu on the board into a grid of cubes",
            "observation.state": torch.zeros(7, dtype=torch.float32),
            "observation.images.top": torch.zeros(3, 224, 304, dtype=torch.float32),
            "observation.images.wrist": torch.zeros(3, 224, 224, dtype=torch.float32),
        }
        with torch.inference_mode():
            policy_for_infer.reset()
            _ = post(policy_for_infer.select_action(pre(obs)))
            torch.cuda.synchronize()
            policy_for_infer.reset()
            t0 = time.perf_counter()
            act = post(policy_for_infer.select_action(pre(obs)))
            torch.cuda.synchronize()
            dt_ms = 1e3 * (time.perf_counter() - t0)
        peak_alloc_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
        peak_res_mib = torch.cuda.max_memory_reserved() / (1024 ** 2)
        bench = {
            "ckpt": str(ckpt),
            "n_action_steps": 20,
            "action_shape": list(act.shape),
            "chunk_latency_ms": round(dt_ms, 2),
            "peak_allocated_mib": round(peak_alloc_mib, 1),
            "peak_reserved_mib": round(peak_res_mib, 1),
            "rtx3060_coexist_hint": "feasible_test_local" if peak_res_mib <= 8192.0 else "use_colab_l4_tunnel",
        }
        Path(args.bench_json).write_text(json.dumps(bench, indent=2) + "\n", encoding="utf-8")
        print("[pi05] inference_bench:", json.dumps(bench, indent=2))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--hf-cache", required=True)
    ap.add_argument("--base-rev", required=True)
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--bench-json", default="")
    ap.add_argument("--r6-adapter-dir", default="")
    ap.add_argument("--n-samples", type=int, default=DEFAULT_N_SAMPLES)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args(argv)
    return _run_vm_cli(args)


if __name__ == "__main__":
    raise SystemExit(main())
