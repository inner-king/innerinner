# SPDX-License-Identifier: Apache-2.0
"""Serves a trained LeRobot policy to tofu_policy_episodes.py --mode policy over a local socket.

Messages (multiprocessing.connection, authkey b"tofu"): {"cmd": "reset"} -> "ok"; {"cmd": "act", "state",
"env_state", "front", "wrist"} -> the next action. A camera is named by its key (``"top"`` for the top camera), and
``"cameras"`` names the list only when the cameras sent are not front and wrist (policy_wire.py). The cameras must be the
checkpoint's set, or the reply is ("error", text) and nothing is substituted. Arrays travel as (dtype, shape, bytes), so
the two environments' numpy versions never meet in a pickle. Run in the lerobot env:
    python policy_server.py --ckpt <output_dir>/checkpoints/last/pretrained_model --port 6000
"""
import argparse
import io
import os
import sys
import time
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np
import torch

from policy_wire import CameraError, checkpoint_cameras, error_reply, pack, select_cameras, unpack

TASK = "cut the tofu on the board into two pieces"
DICE_TASK = "dice the tofu on the board into a grid of cubes"
UNLOADED_WEIGHTS_MARKERS = (
    "Returning model without loading pretrained weights",
    "Could not load state dict",
)
LOADED_WEIGHTS_MARKER = "Loaded state dict from model.safetensors"


def resolve_task(dice_variant, task_override=None):
    """Task prompt sent to the policy: explicit --task if given, else existing dice_variant behavior."""
    if task_override is not None:
        return task_override
    return DICE_TASK if dice_variant != "none" else TASK


def _has_weights_file(folder: Path) -> bool:
    return (folder / "model.safetensors").is_file() or (folder / "model.safetensors.index.json").is_file()


def resolve_peft_base_source(base_model_name_or_path, revision=None, *, base_model_path=None, hf_cache=None, offline=False):
    """Resolve the base model path/revision for PEFT loading and guard against LeRobot 0.6.1's offline revision bug.

    LeRobot 0.6.1 modeling_pi05.py:758,798,806 reads ``kwargs.get("revision")`` (always None), so under
    ``HF_HUB_OFFLINE=1`` a repo ID without ``refs/main`` silently falls back to uninitialized weights. When offline,
    this resolves the cached snapshot directory directly (reading ``refs/main`` if ``revision`` is None) and verifies
    a weights file exists, or fails fast.
    """
    if base_model_path is not None:
        p = Path(base_model_path)
        if not p.is_dir() or not _has_weights_file(p):
            raise RuntimeError(f"refused: --base-model-path {p} does not contain model.safetensors")
        return str(p), None

    local = Path(str(base_model_name_or_path))
    if local.is_dir():
        if not _has_weights_file(local):
            raise RuntimeError(f"refused: local base model dir {local} does not contain model.safetensors")
        return str(local), None

    if offline:
        cache_root = Path(hf_cache) if hf_cache else Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
        repo_dir = cache_root / ("models--" + str(base_model_name_or_path).replace("/", "--"))
        rev = revision
        if not rev:
            refs_main = repo_dir / "refs" / "main"
            if not refs_main.is_file():
                raise RuntimeError(
                    f"refused: offline PEFT load has revision=None and missing {refs_main} "
                    f"(set HF_HUB_CACHE or pass --base-model-path)"
                )
            rev = refs_main.read_text(encoding="utf-8").strip()
            if not rev:
                raise RuntimeError(f"refused: offline PEFT load found empty {refs_main}")
        snap = repo_dir / "snapshots" / str(rev)
        if snap.is_dir() and _has_weights_file(snap):
            return str(snap), None
        raise RuntimeError(
            f"refused: offline PEFT load cannot find cached base weights at {snap} "
            f"(set HF_HUB_CACHE or pass --base-model-path)"
        )
    return base_model_name_or_path, revision


class _TeeStream:
    """Tees writes to both the original stream and an in-memory buffer so print() output is captured."""

    def __init__(self, orig, buf):
        self._orig = orig
        self._buf = buf

    def write(self, data):
        self._buf.write(data)
        return self._orig.write(data)

    def flush(self):
        return self._orig.flush()

    def __getattr__(self, name):
        return getattr(self._orig, name)


def load_policy_checked(policy_cls, source, cfg, *, revision=None):
    """Load policy via from_pretrained; for pi05, tee stdout/stderr and refuse unloaded/unverified weights.

    ACT and other non-pi05 policy types call ``from_pretrained`` unchanged.
    """
    load_kw = {"config": cfg} if revision is None else {"revision": revision, "config": cfg}
    if getattr(cfg, "type", None) != "pi05":
        return policy_cls.from_pretrained(source, **load_kw)

    buf = io.StringIO()
    orig_out, orig_err = sys.stdout, sys.stderr
    sys.stdout = _TeeStream(orig_out, buf)
    sys.stderr = _TeeStream(orig_err, buf)
    try:
        model = policy_cls.from_pretrained(source, **load_kw)
    finally:
        sys.stdout, sys.stderr = orig_out, orig_err

    captured = buf.getvalue()
    for bad in UNLOADED_WEIGHTS_MARKERS:
        if bad in captured:
            raise RuntimeError(f"refused: pi05 pretrained weights did not load (matched {bad!r})")
    if LOADED_WEIGHTS_MARKER not in captured:
        raise RuntimeError(f"refused: pi05 load did not emit {LOADED_WEIGHTS_MARKER!r}")
    return model


CHUNK_SAFE_POLICY_TYPES = ("pi05", "act")
STATELESS_POST_STEPS = ("UnnormalizerProcessorStep", "DeviceProcessorStep", "IdentityProcessorStep")


def chunk_transfer_allowed(policy, post, *, temporal_ensemble_arg=None, dice_variant="none") -> bool:
    """Return True only when draining policy._action_queue through post(...) is bit-equivalent to K single-step RPCs.

    Requires:
      - No CLI temporal ensembling and no dice_variant A/B history state.
      - Policy type in CHUNK_SAFE_POLICY_TYPES (verified pure _action_queue.popleft() when queue non-empty).
      - Checkpoint config has temporal_ensemble_coeff is None and use_relative_actions is falsy.
      - post.steps is a sequence containing only stateless steps (or disabled AbsoluteActionsProcessorStep).
    """
    if temporal_ensemble_arg is not None or dice_variant != "none":
        return False
    cfg = getattr(policy, "config", None)
    if cfg is None:
        return False
    if getattr(cfg, "type", None) not in CHUNK_SAFE_POLICY_TYPES:
        return False
    if getattr(cfg, "temporal_ensemble_coeff", None) is not None:
        return False
    if bool(getattr(cfg, "use_relative_actions", False)):
        return False
    steps = getattr(post, "steps", None)
    if not isinstance(steps, (list, tuple)):
        return False
    for step in steps:
        cls_name = type(step).__name__
        if cls_name in STATELESS_POST_STEPS:
            continue
        if cls_name == "AbsoluteActionsProcessorStep" and getattr(step, "enabled", True) is False:
            continue
        return False
    return True


def select_action_reply(policy, pre, post, obs, *, want_chunk=False, allow_chunk=False):
    """Run policy.select_action(pre(obs)) and return packed (D,) or (K, D) float32 numpy array.

    When ``want_chunk`` and ``allow_chunk`` are both True (no temporal ensemble, no dice variant A/B)
    and ``policy._action_queue`` holds the remaining actions of the just-predicted chunk, drains them
    through the exact same ``post(...)`` call and returns ``(K, D)`` so the client avoids K-1 redundant
    image RPCs while producing bit-for-bit identical actions.
    """
    with torch.inference_mode():
        act0 = post(policy.select_action(pre(obs))).reshape(-1).float().cpu().numpy()
        if want_chunk and allow_chunk:
            q = getattr(policy, "_action_queue", None)
            if q is not None and len(q) > 0:
                acts = [act0]
                while len(q) > 0:
                    acts.append(post(q.popleft()).reshape(-1).float().cpu().numpy())
                return np.stack(acts, axis=0)
    return act0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--port", type=int, default=6000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--temporal-ensemble", type=float, default=None,
                    help="ACT: predict a chunk every tick and average the overlapping ones with this weight (ACT paper 0.01)")
    ap.add_argument("--dice-variant", choices=["none", "A", "B"], default="none",
                    help="dicing policies (dice_to_lerobot.py): A adds the finished-cut count to the state; B adds the "
                         "hand's state 0.5 s and 1 s ago and the wrist frame 1 s ago (ACT takes one observation step, so "
                         "the history goes in as inputs), kept here per episode")
    ap.add_argument("--n-action-steps", type=int, default=None,
                    help="ACT/π0.5: actions executed from each predicted chunk before predicting again (1 = re-plan every tick)")
    ap.add_argument("--task", default=None,
                    help="override the task prompt string (default: DICE_TASK when --dice-variant != none, else TASK; "
                         "for ElRobot dice_base π0.5 pass DICE_TASK explicitly)")
    ap.add_argument("--base-model-path", default=None,
                    help="optional local directory of the PEFT base model snapshot (bypasses HF repo lookup when offline)")
    args = ap.parse_args()
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    cfg = PreTrainedConfig.from_pretrained(args.ckpt)
    cfg.device = args.device
    if args.temporal_ensemble is not None:  # an inference-time choice of ACT; the weights are the same
        cfg.n_action_steps = 1
        cfg.temporal_ensemble_coeff = args.temporal_ensemble
    if args.n_action_steps is not None:  # also inference-time only; the chunk the model predicts stays the same
        cfg.n_action_steps = args.n_action_steps
    policy_cls = get_policy_class(cfg.type)
    if getattr(cfg, "use_peft", False):
        # A LoRA checkpoint (π0.5 option B) holds the adapter only: load the base policy it names, then the adapter,
        # as lerobot's make_policy does. PEFT injects the adapter into the base's own modules, so the unwrapped policy
        # is served (its select_action/reset/config are the policy's, with the adapter active).
        from peft import PeftConfig, PeftModel

        pc = PeftConfig.from_pretrained(args.ckpt)
        offline = os.environ.get("HF_HUB_OFFLINE", "0") == "1"
        base_src, base_rev = resolve_peft_base_source(
            pc.base_model_name_or_path, pc.revision,
            base_model_path=args.base_model_path,
            hf_cache=os.environ.get("HF_HUB_CACHE"),
            offline=offline,
        )
        base = load_policy_checked(policy_cls, base_src, cfg, revision=base_rev)
        policy = PeftModel.from_pretrained(base, args.ckpt, config=pc, is_trainable=False).base_model.model
        print("adapter on", base_src, base_rev, flush=True)
    else:
        policy = load_policy_checked(policy_cls, args.ckpt, cfg)
    print("type", cfg.type, "chunk_size", getattr(cfg, "chunk_size", None), "n_action_steps", cfg.n_action_steps,
          "temporal_ensemble", getattr(cfg, "temporal_ensemble_coeff", None), flush=True)
    policy.to(args.device).eval()
    # The saved pipeline names the device it was trained on; serve on the one asked for.
    pre, post = make_pre_post_processors(policy.config, pretrained_path=args.ckpt,
                                         preprocessor_overrides={"device_processor": {"device": args.device}})
    allow_chunk = chunk_transfer_allowed(
        policy, post,
        temporal_ensemble_arg=args.temporal_ensemble,
        dice_variant=args.dice_variant,
    )
    feats = set(policy.config.input_features)
    expected = checkpoint_cameras(policy.config.input_features)
    task = resolve_task(args.dice_variant, args.task)
    print("inputs:", sorted(feats), "cameras:", expected, "task:", repr(task), "allow_chunk:", allow_chunk, flush=True)
    hist = []
    with Listener(("127.0.0.1", args.port), authkey=b"tofu") as listener:
        print("ready", flush=True)
        while True:
            conn = listener.accept()
            n, t_inf = 0, 0.0
            while True:
                try:
                    msg = conn.recv()
                except (EOFError, ConnectionResetError):
                    break
                if msg["cmd"] == "reset":
                    policy.reset()
                    hist = []
                    conn.send("ok")
                    continue
                try:
                    cams = select_cameras(msg, expected, args.dice_variant)
                except CameraError as err:
                    print(f"refused: {err}", flush=True)
                    conn.send(error_reply(err))
                    continue
                obs = {"task": task}
                if "observation.state" in feats:
                    st = unpack(msg["state"])
                    state_len = policy.config.input_features["observation.state"].shape[0]  # not n: n counts the actions served
                    if args.dice_variant == "A":  # the hand (last 9) and the finished cuts
                        st = np.append(st[-9:], float(msg["cuts_done"]))
                    elif args.dice_variant == "B":  # the hand now, 0.5 s and 1 s ago (the episode's first tick before that)
                        hist.append((st[-9:].copy(), unpack(msg["wrist"])))
                        past = [hist[max(0, len(hist) - 1 - k)][0] for k in (0, 5, 10)]
                        st = np.concatenate(past)
                        obs["observation.images.wrist_past"] = torch.from_numpy(
                            hist[max(0, len(hist) - 11)][1]).permute(2, 0, 1).float() / 255.0
                    # the last n entries: the hand, and the support plane last when the policy was trained with it
                    obs["observation.state"] = torch.from_numpy(st[len(st) - state_len:]).float()
                if "observation.environment_state" in feats:
                    obs["observation.environment_state"] = torch.from_numpy(unpack(msg["env_state"])).float()
                for cam in cams:
                    obs[f"observation.images.{cam}"] = torch.from_numpy(unpack(msg[cam])).permute(2, 0, 1).float() / 255.0
                t0 = time.perf_counter()
                reply_arr = select_action_reply(
                    policy, pre, post, obs,
                    want_chunk=bool(msg.get("want_chunk", False)),
                    allow_chunk=allow_chunk,
                )
                t_inf += time.perf_counter() - t0
                n += 1 if reply_arr.ndim == 1 else int(reply_arr.shape[0])
                conn.send(pack(reply_arr))
            print(f"client gone after {n} actions, mean inference {1e3 * t_inf / max(n, 1):.1f} ms", flush=True)


if __name__ == "__main__":
    main()
