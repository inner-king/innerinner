"""닫힌 고리 실사 화면 점검(10-25): 닫힌 고리와 같은 방식(결정 프레임마다 직전 25프레임 → 짧은 영상 → 마지막 프레임)으로 녹화 시연에서 만든
화면이, 데이터셋 화면(시연 전체를 한 번에 만든 Cosmos 영상 — B2 가 학습하고 열린 고리 cos 칸에 쓴 화면)과 정책에게 같게 보이는지 잰다.
왜: 닫힌 고리에서는 미래 프레임이 없고 영상이 1초뿐이다. 이 차이로 화면이 달라지면 닫힌 고리의 실사 칸이 학습·열린 고리와 다른 시험이 된다.
  1) gen(Colab 다리 필요): 시연마다 결정 프레임 0, 10, 20, …(열린 고리 --stride 10 의 프레임과 같음) 화면 → <out>/cl_epNNN.npz.
     입력은 데이터셋 입력 rgb.mp4(CRF 12) 를 풀어 다시 CRF 12 로 묶는다 — 닫힌 고리(렌더 원본을 한 번 묶음)보다 압축이 한 번 더.
  2) screens: 열린 고리용 화면 배열 <out>/screen_epNNN.npz(front: 시연 길이, 결정 프레임 사이는 앞 결정 화면 — --stride 10 이면 안 쓰임)
  3) compare: 같은 프레임 화소 비교(닫힌 고리 방식 vs 데이터셋, 기준 = 시뮬 vs 데이터셋)·밝기·선명도 + 그림 → <out>/compare.md, sheet.jpg
  4) 열린 고리(lerobot 환경, GPU): compare 가 끝에 찍는 eval_2x2.py 명령(--stride 10, 화면 sim·cos·cl, report --ref_screen cos).
     B2 에게 cl 이 cos 와 같다면 정답 거리 차이가 0 근처이고 칼 위치 변화가 잡음 바닥(같은 화면에서 잡음만 바꾼 차이) 수준이어야 한다.
  ~/miniconda3/envs/cutsim/bin/python scripts/cutting/cosmos/cl_validate.py gen      (그다음 screens, compare)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import cl_client as CL  # noqa: E402
import cosmos_dataset as DS  # noqa: E402

OUT = ROOT / "reports/20_midterm_2x2/nh/cl_check"
SRC = ROOT / "data/sim_demos/elrobot_cucumber_v2nh"
STRIDE, K = 10, 10


def rel(p):
    p = Path(p).resolve()
    return p.relative_to(ROOT) if p.is_relative_to(ROOT) else p


def decision_frames(T):
    return list(range(0, T - K + 1, STRIDE))                     # eval_2x2.run 의 frames 와 같은 자리(--stride 10, --k 10)


def load_cl(out, ep):
    f = Path(out) / f"cl_ep{ep:03d}.npz"
    if not f.exists():
        return {}, [], {}
    z = np.load(f)
    return {int(t): im for t, im in zip(z["t"], z["front"])}, json.loads(str(z["meta"])), json.loads(str(z["job"]))


def cmd_gen(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    br = CL.FakeBridge(a.bridge_root) if a.bridge == "fake" else CL.Bridge(a.bridge)
    sc = CL.Screen(br, "assigned", tag="clchk")
    for ep in [int(x) for x in a.episodes.split(",")]:
        job = sc.start(ep)
        T = sc.cur["frames"]
        frames, metas, _ = load_cl(out, ep)
        todo = [t for t in decision_frames(T) if t not in frames]
        print(f"ep{ep:03d} {job['look']}: 결정 프레임 {len(decision_frames(T))}개 중 남은 것 {len(todo)}", flush=True)
        if not todo:
            continue
        allf, _ = DS.read_frames(ROOT / f"data/cosmos_nh/ep{ep:03d}/rgb.mp4")
        for t in todo:
            img, m = sc.frame(allf[max(0, t + 1 - sc.n):t + 1], t)
            frames[t], metas = img, metas + [m]
            ts = sorted(frames)
            np.savez_compressed(out / f"cl_ep{ep:03d}.npz", t=np.array(ts), front=np.stack([frames[x] for x in ts]),
                                meta=json.dumps(metas, ensure_ascii=False), job=json.dumps(job | {"frames": T}, ensure_ascii=False))
            print(f"  t={t}: 생성 {m['gen_s']}s, 왕복 {m['rt_s']}s, 윤곽 {m['r3']}", flush=True)


def cmd_screens(a):
    out = Path(a.out)
    for f in sorted(out.glob("cl_ep*.npz")):
        ep = int(f.stem[5:8])
        frames, _, job = load_cl(out, ep)
        T = job["frames"]
        ts = sorted(frames)
        idx = np.searchsorted(ts, np.arange(T), side="right") - 1          # 프레임마다 그때까지의 마지막 결정 화면
        np.savez_compressed(out / f"screen_ep{ep:03d}.npz", front=np.stack([frames[ts[max(i, 0)]] for i in idx]))
        print(f"{out / f'screen_ep{ep:03d}.npz'}: {T}프레임(결정 화면 {len(ts)}장)")


def sharp(img):
    import cv2
    return float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())


def cmd_compare(a):
    import build_lerobot_cosmos as B
    out = Path(a.out)
    rows, sheet, eps = [], [], []
    for f in sorted(out.glob("cl_ep*.npz")):
        ep = int(f.stem[5:8])
        frames, metas, job = load_cl(out, ep)
        T, ts = job["frames"], sorted(frames)
        cos = B.cosmos_front(CL.GEN / "videos" / f"{job['job']}.mp4", T)
        sim = np.load(SRC / f"ep{ep:03d}.npz")["front"][:T]
        d_cl = [np.abs(frames[t].astype(float) - cos[t]).mean() for t in ts]
        d_sim = [np.abs(sim[t].astype(float) - cos[t]).mean() for t in ts]
        shift = np.mean([frames[t].reshape(-1, 3).mean(0) - cos[t].reshape(-1, 3).mean(0) for t in ts], 0)
        sh = np.mean([sharp(frames[t]) / max(sharp(cos[t]), 1e-6) for t in ts])
        rows.append({"ep": ep, "look": job["look"], "n": len(ts), "mad_cl_cos": float(np.mean(d_cl)), "mad_sim_cos": float(np.mean(d_sim)),
                     "rgb_shift": [round(float(x), 1) for x in shift], "sharp_ratio": round(float(sh), 2),
                     "gen_s": float(np.median([m["gen_s"] for m in metas])), "rt_s": float(np.median([m["rt_s"] for m in metas])),
                     "r3": float(np.median([m["r3"] for m in metas]))})
        eps.append(ep)
        for t in [ts[0], ts[len(ts) // 2], ts[-1]]:
            diff = np.clip(np.abs(frames[t].astype(int) - cos[t].astype(int)) * 3, 0, 255).astype(np.uint8)
            sheet.append(np.concatenate([sim[t], cos[t], frames[t], diff], 1))
    Image.fromarray(np.concatenate(sheet, 0)).save(out / "sheet.jpg", quality=88)
    L = ["# 닫힌 고리 방식 실사 화면 vs 데이터셋 화면 (cl_validate.py compare)", "",
         "같은 시연·같은 프레임(결정 프레임 0, 10, 20, …)의 정책 화면 320×240 비교. 화소 차이 = 평균 절댓값(0~255).",
         "기준: 시뮬 화면과 데이터셋 화면의 차이(실사화가 바꾸는 크기). 밝기 차이 = 닫힌 고리 방식 − 데이터셋(RGB 평균).",
         "선명도 비 = 라플라시안 분산 비(1 = 같음, 짧은 영상이 흐리거나 날카로우면 1 에서 멀어짐).", "",
         "| 시연 | 주방 | 프레임 | 닫힌 고리 방식 − 데이터셋 | 시뮬 − 데이터셋(기준) | 밝기 차이 RGB | 선명도 비 | 윤곽 재현 r3 | 생성 s | 왕복 s |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {r['ep']} | {r['look']} | {r['n']} | {r['mad_cl_cos']:.1f} | {r['mad_sim_cos']:.1f} | {r['rgb_shift']} | {r['sharp_ratio']} | "
          f"{r['r3']:.3f} | {r['gen_s']:.1f} | {r['rt_s']:.1f} |" for r in rows]
    L += ["", "그림 `sheet.jpg`: 시연마다 처음·가운데·끝 결정 프레임, 열 = 시뮬 | 데이터셋 Cosmos(시연 전체를 한 번에) | 닫힌 고리 방식(직전 25프레임) | 차이×3."]
    (out / "compare.md").write_text("\n".join(L) + "\n")
    (out / "compare.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    print("\n".join(L))
    e = ",".join(map(str, eps))
    print("\n열린 고리(lerobot 환경, GPU):\n"
          f"  ~/miniconda3/envs/lerobot/bin/python scripts/vla/eval_2x2.py run --out {rel(out)}/openloop "
          "--ckpt A2=outputs/smolvla_v2nh_A2/checkpoints/008000/pretrained_model --ckpt B2=outputs/smolvla_v2nh_B2/checkpoints/008000/pretrained_model "
          f"--src data/sim_demos/elrobot_cucumber_v2nh --subset data/cosmos_nh/subset.json --screen sim --screen cos=gen:{rel(CL.GEN)}:assigned "
          f"--screen cl=npz:{rel(out)}/screen_ep{{ep:03d}}.npz --episodes {e} --stride {STRIDE} --k {K}\n"
          f"  ~/miniconda3/envs/cutsim/bin/python scripts/vla/eval_2x2.py report --out {rel(out)}/openloop "
          "--src data/sim_demos/elrobot_cucumber_v2nh --subset data/cosmos_nh/subset.json --ref_screen cos --ref_ckpt A2")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--episodes", default="3,31,104,122")
    g.add_argument("--bridge", default=str(CL.BRIDGE))
    g.add_argument("--bridge_root", default="")
    for s in (g, sub.add_parser("screens"), sub.add_parser("compare")):
        s.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    {"gen": cmd_gen, "screens": cmd_screens, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
