"""[12-09] 변환한 LeRobot 데이터셋(to_lerobot.py 결과)을 실제로 읽어 형식을 점검한다 (lerobot 환경).

  들어가는 것: --root(LeRobot v3 폴더), 그 안 source_episodes.json(원본 에피소드 폴더 목록)
  하는 일   : ① LeRobotDataset 으로 열기(판 수·프레임 수·fps) ② 판마다 첫·가운데·끝 프레임 영상을 풀어 원본 JPEG(줄인 것)와
              PSNR 비교 ③ state/action 이 원본 states.jsonl 의 관절(도)과 같은지, action = 다음 프레임 계획 관절인지
              ④ 관절 범위를 실제 녹화(tofu9_real_20261208_part2)와 비교 ⑤ 풀어낸 프레임 모음 그림 저장
  나오는 것 : 표준 출력 점검 결과, --sheet 그림
  ${LEROBOT_PY:-python3} scripts/cutting/tofu_gs/check_lerobot.py --root data/lerobot/tofu_gs_v1 --repo_id local/elrobot_tofu_gs_v1 --sheet /tmp/x.jpg
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from lerobot.datasets.lerobot_dataset import LeRobotDataset

REAL = Path(__file__).resolve().parents[3] / "data/team_drive/8DoF_tofu_cut_20261208/recordings/tofu9_real_20261208_part2/states.jsonl"


def psnr(a, b):
    m = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return 99.0 if m == 0 else 10 * np.log10(255.0 ** 2 / m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--repo_id", required=True)
    ap.add_argument("--n_check", type=int, default=6, help="영상·관절을 원본과 비교할 판 수")
    ap.add_argument("--sheet", default=None)
    a = ap.parse_args()
    ds = LeRobotDataset(a.repo_id, root=a.root)
    print(f"열기 OK: 판 {ds.num_episodes}, 프레임 {ds.num_frames}, fps {ds.fps}, 특징 {list(ds.features)}")
    srcs = json.load(open(Path(a.root) / "source_episodes.json"))["episodes"]      # [{"src": 원본 판 폴더, "task", "frames"}, …]
    eps = ds.meta.episodes
    tasks = {}
    for i in range(ds.num_episodes):
        t = eps[i]["tasks"]
        tasks[str(t)] = tasks.get(str(t), 0) + 1
    print("지시문:", tasks)
    tiles, ps, dq_state, dq_act, act_next = [], [], [], [], []
    pick = np.linspace(0, ds.num_episodes - 1, min(a.n_check, ds.num_episodes)).round().astype(int)
    for ei in pick:
        s0, s1 = int(eps[ei]["dataset_from_index"]), int(eps[ei]["dataset_to_index"])
        ep_dir = Path(srcs[ei]["src"])
        rows = [json.loads(l) for l in open(ep_dir / "states.jsonl")]
        assert len(rows) == s1 - s0, f"판 {ei}: 프레임 수 {s1 - s0} vs 원본 {len(rows)}"
        key = "q_cmd_deg" if "q_cmd_deg" in rows[0] else "q_deg"
        st = np.array([r["q_deg"] for r in rows], np.float32)
        cmd = np.array([r[key] for r in rows], np.float32)
        S = np.stack([ds.hf_dataset[j]["observation.state"].numpy() for j in range(s0, s1)])
        A = np.stack([ds.hf_dataset[j]["action"].numpy() for j in range(s0, s1)])
        dq_state.append(float(np.abs(S - st[:, :S.shape[1]]).max()))
        nxt = np.vstack([cmd[1:], cmd[-1:]])[:, :A.shape[1]]
        act_next.append(float(np.abs(A - nxt).max()))
        dq_act.append(float(np.abs(np.diff(A[:, :7], axis=0)).max()))
        for fi in (0, (s1 - s0) // 2, s1 - s0 - 1):
            item = ds[s0 + fi]
            row = []
            for cam in ("top", "wrist"):
                im = (item[f"observation.images.{cam}"].permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
                ref = np.asarray(Image.open(ep_dir / cam / f"{fi:04d}.jpg").convert("RGB").resize((im.shape[1], im.shape[0]), Image.BILINEAR))
                ps.append(psnr(im, ref))
                row.append(im)
            if len(tiles) < 18:
                tiles.append(np.hstack(row))
        print(f"  판 {ei} ({ep_dir.name}, {s1 - s0} 프레임): state−원본 최대 {dq_state[-1]:.4f}°, action−다음 {key} 최대 {act_next[-1]:.4f}°, "
              f"action 프레임 사이 최대 변화 {dq_act[-1]:.2f}°")
    print(f"영상 PSNR(원본 JPEG 줄인 것 대비): 가운데 {np.median(ps):.1f} dB, 최소 {min(ps):.1f} dB")
    allS = np.stack([ds.hf_dataset[j]["observation.state"].numpy() for j in range(0, ds.num_frames, 5)])
    lo, hi = allS.min(0), allS.max(0)
    if REAL.exists():
        rq = np.array([json.loads(l)["q_deg"] for l in open(REAL)])
        rlo, rhi = rq.min(0), rq.max(0)
        print("관절 범위(도)  합성 [최소, 최대] / 실제 녹화 2부 [최소, 최대]")
        for j in range(len(lo)):
            print(f"  관절 {j + 1}: [{lo[j]:7.1f}, {hi[j]:7.1f}] / [{rlo[j]:7.1f}, {rhi[j]:7.1f}]")
    if a.sheet and tiles:                                   # 판 하나 = 한 줄(첫·가운데·끝 프레임의 탑뷰|손목)
        rows_ = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles) - len(tiles) % 3, 3)]
        im = Image.fromarray(np.vstack(rows_))
        im.resize((1800, int(1800 * im.height / im.width))).save(a.sheet, quality=85)
        print("모음 그림", a.sheet)


if __name__ == "__main__":
    main()
