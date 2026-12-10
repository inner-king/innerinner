#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Local loopback smoke client for a tunneled Colab π0.5 policy_server.py.

Connects to 127.0.0.1:<port> over the existing multiprocessing.connection protocol (authkey=b"tofu")
and policy_wire.py framing, runs 1 warmup full-chunk + 5 timed full-chunks + 19 cached steps
(25 total actions of shape [7]), verifies every action is finite, and records both the 80-episode
total time estimate (including all 1,200 remote chunk RPCs + 22,800 cached steps) and the 10-episode
chunk time estimate (< 75 min). Supports real top/wrist frames from a demo .npz so SSH compression
and payload transfer reflect realistic camera frames rather than all-zero images.
Never substitutes fallback actions on connection or server error.
"""
from __future__ import annotations

import argparse
from collections import deque
import json
import statistics
import sys
import time
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from policy_wire import pack, unpack


def _load_frame_samples(
    npz_path: Path | None,
    n_needed: int,
    *,
    allow_synthetic_zeros: bool = False,
) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray]], str]:
    if npz_path is not None:
        if not npz_path.is_file():
            raise FileNotFoundError(f"real frames npz not found: {npz_path}")
        d = np.load(npz_path, allow_pickle=True)
        tops = d["images_top"]
        wrists = d["images_wrist"]
        states = d["state"]
        if len(tops) == 0 or len(wrists) != len(tops) or len(states) != len(tops):
            raise ValueError(
                f"invalid real frames npz {npz_path}: lengths top={len(tops)} wrist={len(wrists)} state={len(states)}"
            )
        idxs = np.linspace(0, len(tops) - 1, n_needed, dtype=int)
        samples = [
            (
                np.asarray(states[i][:7], dtype=np.float32),
                np.asarray(tops[i], dtype=np.uint8),
                np.asarray(wrists[i], dtype=np.uint8),
            )
            for i in idxs
        ]
        return samples, f"real_npz:{npz_path}"
    if not allow_synthetic_zeros:
        raise ValueError("real_frames_npz is required for operational tunnel smoke (no silent synthetic fallback)")
    z_st = np.zeros(7, dtype=np.float32)
    z_top = np.zeros((224, 304, 3), dtype=np.uint8)
    z_wr = np.zeros((224, 224, 3), dtype=np.uint8)
    return [(z_st, z_top, z_wr) for _ in range(n_needed)], "synthetic_zeros"


def run_tunnel_smoke(
    port: int,
    *,
    warmup: int = 1,
    timed_chunks: int = 5,
    cached_steps: int = 19,
    host: str = "127.0.0.1",
    want_chunk: bool = True,
    real_frames_npz: Path | None = None,
    allow_synthetic_zeros: bool = False,
) -> dict:
    if host != "127.0.0.1":
        raise ValueError(f"refused non-loopback host: {host}")

    samples, frame_source = _load_frame_samples(
        real_frames_npz,
        warmup + timed_chunks,
        allow_synthetic_zeros=allow_synthetic_zeros,
    )

    conn = Client((host, port), authkey=b"tofu")
    try:
        def _build_msg(sample_idx: int) -> dict:
            st, top, wrist = samples[sample_idx % len(samples)]
            msg = {
                "cmd": "act",
                "cameras": ["top", "wrist"],
                "state": pack(st),
                "top": pack(top),
                "wrist": pack(wrist),
            }
            if want_chunk:
                msg["want_chunk"] = True
            return msg

        def _send_reset() -> None:
            conn.send({"cmd": "reset"})
            rep = conn.recv()
            if rep != "ok":
                raise RuntimeError(f"unexpected reset reply: {rep!r}")

        def _send_act(sample_idx: int) -> list[np.ndarray]:
            conn.send(_build_msg(sample_idx))
            rep = conn.recv()
            if isinstance(rep, tuple) and len(rep) == 2 and rep[0] == "error":
                raise RuntimeError(f"policy server error: {rep[1]}")
            arr = unpack(rep)
            if arr.ndim == 1:
                if arr.shape != (7,) or not bool(np.all(np.isfinite(arr))):
                    raise RuntimeError(f"invalid or non-finite action: shape={arr.shape}")
                return [arr]
            if arr.ndim == 2 and arr.shape[0] >= 1 and arr.shape[1] == 7 and bool(np.all(np.isfinite(arr))):
                return [arr[i].copy() for i in range(arr.shape[0])]
            raise RuntimeError(f"invalid or non-finite chunk: shape={arr.shape}")

        warmup_s: list[float] = []
        actions: list[np.ndarray] = []
        remote_rpcs = 0
        returned_chunk_len = 1
        local_q: deque[np.ndarray] = deque()

        for wi in range(warmup):
            _send_reset()
            local_q.clear()
            t0 = time.perf_counter()
            got = _send_act(wi)
            warmup_s.append(round(time.perf_counter() - t0, 4))
            remote_rpcs += 1
            returned_chunk_len = len(got)
            actions.append(got[0])

        chunk_latencies_s: list[float] = []
        for ti in range(timed_chunks):
            _send_reset()
            local_q.clear()
            t0 = time.perf_counter()
            got = _send_act(warmup + ti)
            chunk_latencies_s.append(round(time.perf_counter() - t0, 4))
            remote_rpcs += 1
            returned_chunk_len = len(got)
            local_q.extend(got)
            actions.append(local_q.popleft())

        cached_ms: list[float] = []
        for _ in range(cached_steps):
            t0 = time.perf_counter()
            if local_q:
                act = local_q.popleft()
            else:
                got = _send_act(warmup + timed_chunks - 1)
                remote_rpcs += 1
                local_q.extend(got)
                act = local_q.popleft()
            cached_ms.append(round(1e3 * (time.perf_counter() - t0), 3))
            actions.append(act)
    finally:
        conn.close()

    med_s = statistics.median(chunk_latencies_s)
    cached_med_ms = statistics.median(cached_ms) if cached_ms else 0.0
    all_vals = np.concatenate(actions)
    # Full 80-ep budget: 4.2 h sim + 1,200 full-chunk RPCs + 22,800 cached steps
    est_80ep_h = 4.2 + (1200.0 * med_s + 22800.0 * (cached_med_ms / 1000.0)) / 3600.0
    # 10-ep chunk budget (PER_CHUNK_MIN=75): 31.5 min sim + 150 full-chunk RPCs + 2,850 cached steps
    est_10ep_min = 31.5 + (150.0 * med_s + 2850.0 * (cached_med_ms / 1000.0)) / 60.0
    return {
        "schema": "elrobot_pi05_eval_tunnel_smoke/v2",
        "host": host,
        "port": port,
        "frame_source": frame_source,
        "want_chunk": want_chunk,
        "returned_chunk_len": returned_chunk_len,
        "remote_rpcs_sent": remote_rpcs,
        "cameras": ["top", "wrist"],
        "input_shapes": {
            "observation.state": [7],
            "observation.images.top": [3, 224, 304],
            "observation.images.wrist": [3, 224, 224],
        },
        "output_shape": [7],
        "warmup_chunks": warmup,
        "timed_chunks": timed_chunks,
        "cached_steps": cached_steps,
        "total_actions_checked": len(actions),
        "all_actions_finite": True,
        "action_min": round(float(np.min(all_vals)), 6),
        "action_max": round(float(np.max(all_vals)), 6),
        "action_sample_0": [round(float(x), 6) for x in actions[0].tolist()],
        "warmup_s": warmup_s,
        "chunk_latencies_s": chunk_latencies_s,
        "chunk_median_s": round(med_s, 4),
        "chunk_max_s": round(max(chunk_latencies_s), 4),
        "cached_step_median_ms": round(cached_med_ms, 3),
        "eval_est_hours_formula_4p2_plus_1200x": round(4.2 + (1200.0 * med_s) / 3600.0, 3),
        "eval_est_hours_total_incl_cached": round(est_80ep_h, 3),
        "chunk_10ep_est_min_incl_cached": round(est_10ep_min, 2),
        "pass_80ep_le_12h": bool(est_80ep_h <= 12.0),
        "pass_10ep_lt_75m": bool(est_10ep_min < 75.0),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--timed-chunks", type=int, default=5)
    ap.add_argument("--cached-steps", type=int, default=19)
    ap.add_argument("--no-want-chunk", action="store_true")
    ap.add_argument("--real-frames-npz", type=Path, required=True)
    args = ap.parse_args(argv)

    res = run_tunnel_smoke(
        args.port,
        warmup=args.warmup,
        timed_chunks=args.timed_chunks,
        cached_steps=args.cached_steps,
        want_chunk=not args.no_want_chunk,
        real_frames_npz=args.real_frames_npz,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
