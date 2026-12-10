"""[12-09] 두부 v2 SmolVLA 오프라인 시험 — 떼어 둔 16판(split_v2.json 의 heldout)의 프레임을 정책에 보여 주고,
낸 행동 묶음(50 틱 = 5 초)을 데이터 행동(다음 프레임들의 계획 관절)과 비교한다. 시뮬은 없다.

같은 프레임을 두 번 넣는다: ① 원래 지시문, ② 다른 과제 지시문(두껍게 ↔ 얇게). 확산(흐름 맞춤) 잡음은 두 번 다 같게
(torch.manual_seed 를 같은 값으로) 둬서, 행동 차이는 지시문 탓만 남게 한다 → 정책이 지시문을 보고 써는 자리를 바꾸는지.
두부 장면은 두 과제가 같은 분포라 첫 칼질 전에는 지시문만이 '어디를 썰지'의 단서다.

Colab(lerobot venv, GPU):
  /content/venv/bin/python offline_eval_tofu.py --ckpt <run>/checkpoints/010000/pretrained_model \
      --root /content/tofu_data/tofu_gs_v2 --split /content/tofu_code/split_v2.json --stride 3 --out <폴더>/<이름>.npz
로컬 확인(CPU, 2 스텝짜리 체크포인트): --device cpu --max_frames 8
나오는 것(npz): ds_ep(데이터셋 판 번호)·frame(판 안 프레임)·kind(0 두껍게·1 얇게)·state(N, 8)·gt(N, 50, 8)·gt_pad(N, 50)·
               pred(N, 50, 8)·pred_swap(N, 50, 8) (모두 도), info(JSON 문자열). 분석(FK·국면)은 로컬 analyze_offline_tofu.py.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

TASKS = {"thick": "Cut the tofu into three thick pieces.", "thin": "Cut two thin slices off the end of the tofu."}
KIND = {v: k for k, v in TASKS.items()}


def load_policy(ckpt, dev):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    cfg = PreTrainedConfig.from_pretrained(ckpt)
    cfg.device = dev
    pol = get_policy_class(cfg.type).from_pretrained(ckpt, config=cfg)
    pol.to(dev).eval()
    pre, post = make_pre_post_processors(pol.config, pretrained_path=ckpt,
                                         preprocessor_overrides={"device_processor": {"device": dev}})
    return pol, pre, post


@torch.inference_mode()
def predict(pol, pre, post, batch, tasks, seed):
    """batch: 데이터셋 키(observation.images.top/wrist (B,3,H,W) 0~1, observation.state (B,8)) — 이름 바꾸기(top→camera1)는
    체크포인트의 전처리 단계가 한다. 돌려주는 것: (B, 50, 8) 도."""
    obs = {k: v for k, v in batch.items() if k.startswith("observation.")}
    obs["task"] = list(tasks)
    pol.reset()
    torch.manual_seed(int(seed))
    a = pol.predict_action_chunk(pre(obs))
    a = post(a)
    return a.float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--repo_id", default="local/elrobot_tofu_gs_v2")
    ap.add_argument("--split", required=True)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max_frames", type=int, default=0, help="확인용: 처음 몇 프레임만")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    split = json.loads(Path(a.split).read_text())
    held = [int(h["ds_index"]) for h in split["heldout_info"]]
    t0 = time.time()
    pol, pre, post = load_policy(a.ckpt, a.device)
    H = int(pol.config.chunk_size)
    fps = 10
    ds = LeRobotDataset(a.repo_id, root=a.root, episodes=held, delta_timestamps={"action": [i / fps for i in range(H)]})
    epi = np.asarray(ds.hf_dataset["episode_index"])
    fr = np.asarray(ds.hf_dataset["frame_index"])
    idx = np.where(fr % a.stride == 0)[0]
    if a.max_frames:
        idx = idx[: a.max_frames]
    print(f"정책 {time.time() - t0:.0f}초, 판 {len(held)} · 프레임 {len(ds)} 중 {len(idx)} (간격 {a.stride}), 묶음 {H}", flush=True)
    dl = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, idx.tolist()), batch_size=a.batch, shuffle=False,
                                     num_workers=a.workers)
    out = {k: [] for k in ("ds_ep", "frame", "kind", "state", "gt", "gt_pad", "pred", "pred_swap")}
    t1 = time.time()
    for bi, b in enumerate(dl):
        tasks = list(b["task"])
        swap = [TASKS["thin"] if KIND[t] == "thick" else TASKS["thick"] for t in tasks]
        seed = 1000 + bi
        out["pred"].append(predict(pol, pre, post, b, tasks, seed))
        out["pred_swap"].append(predict(pol, pre, post, b, swap, seed))
        out["ds_ep"].append(b["episode_index"].numpy())
        out["frame"].append(b["frame_index"].numpy())
        out["kind"].append(np.array([KIND[t] == "thin" for t in tasks], np.int8))
        out["state"].append(b["observation.state"].numpy())
        out["gt"].append(b["action"].numpy())
        out["gt_pad"].append(b["action_is_pad"].numpy())
        if bi % 20 == 0:
            print(f"  묶음 {bi + 1}/{len(dl)} ({time.time() - t1:.0f}초)", flush=True)
    res = {k: np.concatenate(v) for k, v in out.items()}
    # 바로 보는 요약: 관절 오차(도, 7 관절 평균, 집게 뺌) — 지평 1·10·25·50 틱, 가만히 있기(지금 상태 그대로) 기준선
    ok = ~res["gt_pad"]
    summ = {}
    for name, p in (("pred", res["pred"]), ("pred_swap", res["pred_swap"]),
                    ("hold", np.repeat(res["state"][:, None], H, 1))):
        e = np.abs(p[..., :7] - res["gt"][..., :7]).mean(-1)
        summ[name] = {f"h{h}": round(float(e[:, h - 1][ok[:, h - 1]].mean()), 3) for h in (1, 10, 25, 50)}
    info = {"ckpt": str(a.ckpt), "heldout": held, "stride": a.stride, "frames": int(len(idx)), "chunk": H,
            "wall_s": round(time.time() - t0, 1), "joint_err_deg_mean7": summ,
            "note": "pred_swap = 다른 과제 지시문, 같은 잡음. hold = 지금 관절 그대로(기준선)"}
    print(json.dumps(info, ensure_ascii=False), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, info=json.dumps(info, ensure_ascii=False), **res)
    print(f"저장 {a.out}", flush=True)


if __name__ == "__main__":
    main()
