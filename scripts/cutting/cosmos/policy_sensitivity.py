"""2판 SmolVLA 정책에 Cosmos 화면을 넣으면 동작이 얼마나 달라지나 — 열린 고리 확인(10-15).

무엇: 시연 하나(기본 ep011 = 학습에 쓴 시연)의 매 프레임에서 front 화면만 여러 가지로 바꿔 넣고(wrist 화면·관절 상태·지시문은 그대로),
정책이 내놓는 앞 10개 동작(0.4초)을 비교한다. 정책은 매번 무작위 잡음에서 동작을 만들기 때문에 모든 조건에 **같은 잡음**을 넣어
화면 차이만 남긴다. 잡음만 바꾼 차이(같은 시뮬 화면, 씨드 0 vs 1)가 바닥값.
열린 고리 = 시연 화면을 그대로 넣고 다음 동작만 본다(로봇이 실제로 움직이지 않으므로 오차가 쌓이는 효과는 없다).

조건(front 화면)
- sim: 시연 원본 화면(무손실 npz) — 기준
- train_av1: 학습 때 실제로 본 화면(LeRobot 데이터셋의 AV1 압축 영상) — 아주 작은 변화의 예
- --fronts 이름=경로[@칸]: 영상을 320×240 으로 줄여 넣는다. @칸 = 가로로 이어 붙인 영상의 윗줄 칸 번호(14번 looks5_ep011.mp4 용)
- jitter: 색 흔들기(밝기·대비 0.8~1.2, 채도 0.5~1.5, 색조 ±0.05 = LeRobot 기본 범위, 프레임마다 새로)
- other: 같은 지시·같은 오이 길이의 다른 시연에서 같은 프레임(로봇 자리·칼 궤적이 다른 '틀린 장면')
- gray: 회색 한 장(front 정보 없음)

  run (lerobot 환경, GPU 약 8분):
    ~/miniconda3/envs/lerobot/bin/python scripts/cutting/cosmos/policy_sensitivity.py run --out <폴더> --fronts cosmos=<결과.mp4> ...
  report (cutsim 환경, 관절 동작 → 칼 자세 정기구학(retarget.Kin) → mm):
    ~/miniconda3/envs/cutsim/bin/python scripts/cutting/cosmos/policy_sensitivity.py report --out <폴더>
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RENAME = '{"observation.images.front": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}'


def fit_to_sim(frame, W, H):
    """check_outputs.fit_to_sim 과 같다(비율이 다르면 가운데 자르기를 거꾸로). lerobot 환경에서 따로 부르려고 복사."""
    import cv2
    fh, fw = frame.shape[:2]
    if abs(fw / fh - W / H) < 0.002:
        return cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)
    s = max(fw / W, fh / H)
    rw, rh = min(W, round(fw / s)), min(H, round(fh / s))
    small = cv2.resize(frame, (rw, rh), interpolation=cv2.INTER_AREA)
    top, left = (H - rh) // 2, (W - rw) // 2
    return cv2.copyMakeBorder(small, top, H - rh - top, left, W - rw - left, cv2.BORDER_REPLICATE)


def read_front(path, W, H, tile=None):
    import cv2
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        f = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        if tile is not None:
            f = f[:H, tile * W:(tile + 1) * W]
        elif f.shape[:2] != (H, W):
            f = fit_to_sim(f, W, H)
        out.append(f)
    cap.release()
    return np.stack(out)


def cmd_run(a):
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    from torchvision.transforms import v2

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = np.load(ROOT / a.npz)
    info = json.loads(str(d["info"]))
    T, H, W = d["front"].shape[:3]
    fronts = {"sim": d["front"]}
    builtins = set(filter(None, a.builtins.split(",")))
    if "train_av1" in builtins:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        src = json.loads((Path(a.train_root) / "source_episodes.json").read_text())["episodes"]
        ds = LeRobotDataset(a.train_repo, root=a.train_root, episodes=[src.index(info["episode"])])
        items = [ds[i] for i in range(len(ds))]
        st = np.stack([it["observation.state"].numpy() for it in items])
        assert len(items) == T and np.allclose(st, d["state"], atol=1e-5), "데이터셋 에피소드가 npz 와 다름"
        fronts["train_av1"] = np.stack([(it["observation.images.front"].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
                                        for it in items])
    for spec in a.fronts:
        name, path = spec.split("=", 1)
        tile = None
        if "@" in path:
            path, tile = path.rsplit("@", 1)
            tile = int(tile)
        fronts[name] = read_front(ROOT / path, W, H, tile)
        assert len(fronts[name]) >= T, f"{name}: 프레임 {len(fronts[name])} < {T}"
    if "jitter" in builtins:
        jit = v2.ColorJitter(brightness=(0.8, 1.2), contrast=(0.8, 1.2), saturation=(0.5, 1.5), hue=(-0.05, 0.05))
        J = []
        for t in range(T):
            torch.manual_seed(10_000 + t)
            J.append(jit(torch.from_numpy(d["front"][t]).permute(2, 0, 1)).permute(1, 2, 0).numpy())
        fronts["jitter"] = np.stack(J)
    if "other" in builtins:
        o = np.load(ROOT / a.other)["front"]
        fronts["other"] = o[np.minimum(np.arange(T), len(o) - 1)]
    if "gray" in builtins:
        fronts["gray"] = np.full_like(d["front"], 128)
    img_diff = {n: round(float(np.abs(v[:T].astype(np.float32) - d["front"].astype(np.float32)).mean()), 2) for n, v in fronts.items()}
    print("화면 차이(시연 원본 대비, 0~255 평균):", img_diff, flush=True)

    cfg = PreTrainedConfig.from_pretrained(a.ckpt)
    cfg.device = "cuda"
    policy = get_policy_class(cfg.type).from_pretrained(a.ckpt, config=cfg).to("cuda").eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=a.ckpt, preprocessor_overrides={
        "device_processor": {"device": "cuda"}, "rename_observations_processor": {"rename_map": json.loads(a.rename)}})
    policy.reset()
    names, seeds = list(fronts), [int(s) for s in a.seeds.split(",")]
    frames = list(range(0, T - a.k + 1, a.stride))
    F = {n: torch.from_numpy(np.ascontiguousarray(v[:T])).permute(0, 3, 1, 2).float().div(255) for n, v in fronts.items()}
    wrist = torch.from_numpy(d["wrist"]).permute(0, 3, 1, 2).float().div(255)
    state = torch.from_numpy(d["state"]).float()
    A = np.zeros((len(names), len(seeds), len(frames), cfg.chunk_size, d["action"].shape[1]), np.float32)
    t0 = time.time()
    for fi, t in enumerate(frames):
        for si, s in enumerate(seeds):
            noise = torch.randn((1, cfg.chunk_size, cfg.max_action_dim), generator=torch.Generator().manual_seed(s * 100_003 + t)).to("cuda")
            for ci, n in enumerate(names):
                batch = {"observation.images.front": F[n][t][None], "observation.images.wrist": wrist[t][None],
                         "observation.state": state[t][None], "task": [info["task"]]}
                with torch.no_grad():
                    A[ci, si, fi] = post(policy.predict_action_chunk(pre(batch), noise=noise.clone()))[0].float().cpu().numpy()
        if fi % 20 == 0 or fi == len(frames) - 1:
            print(f"프레임 {t} ({fi + 1}/{len(frames)}), {time.time() - t0:.0f}초", flush=True)
    np.savez_compressed(out / "actions.npz", A=A, names=np.array(names), seeds=np.array(seeds), frames=np.array(frames),
                        gt=d["action"], state=d["state"], phase=d["phase"], info=str(d["info"]), ckpt=a.ckpt,
                        img_diff=json.dumps(img_diff), k=a.k)
    print(f"저장: {out / 'actions.npz'} ({time.time() - t0:.0f}초)")


LABEL = {"sim": "시뮬 원본(기준)", "train_av1": "학습 때 본 화면(AV1 압축)", "sim720": "Cosmos 입력(960×720 → 줄임)",
         "look0": "14번 기본 겉모습(재인코딩)", "jitter": "색 흔들기(LeRobot 기본 범위)", "other": "다른 시연의 같은 프레임(틀린 장면)",
         "gray": "회색(front 정보 없음)", "res_c3_480": "Cosmos 3 480 크기로만 줄임(736×544 가운데 자름, 생성 없음)",
         "res_t25_480": "2.5 480 크기로만 줄임(640×480, 생성 없음)", "res_t25_256": "256 크기로만 줄임(320×256, 생성 없음)"}


def label(n):
    if n.startswith("look") and n != "look0":
        return f"14번 무작위 겉모습 {n[4:]}"
    if n.startswith("cosmos_"):
        return f"Cosmos `{n[7:]}`"
    return LABEL.get(n, n)


def cmd_report(a):
    sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "scripts/twin"), str(ROOT / "scripts/vla")]
    import retarget as RT

    out = Path(a.out)
    z = np.load(out / "actions.npz")
    A, names, frames, gt, state = z["A"], list(z["names"]), z["frames"], z["gt"], z["state"]
    K, info, img_diff = int(z["k"]), json.loads(str(z["info"])), json.loads(str(z["img_diff"]))
    psi, center, side, alpha, s, roll = RT.load_placement()
    kin = RT.Kin(alpha, s, roll)
    kin.rb.T_base = RT.rig_T(info["rig"], center) @ RT.T_BASE
    axis = RT.food_pose(psi, center)[:3, 0]                         # 오이 축(몸통 → 끝) = 조각 두께 방향

    def knife_mm(q):                                               # (..., 8) 관절 → (..., 4) 칼 x,y,z(mm)·yaw(rad)
        flat = q.reshape(-1, q.shape[-1])
        r = np.array([kin.knife_q4(x[:7])[0] for x in flat])
        r[:, :3] *= 1000
        return r.reshape(*q.shape[:-1], 4)

    P = knife_mm(A[..., :K, :])                                    # (조건, 씨드, 프레임, K, 4)
    G = knife_mm(np.stack([gt[t:t + K] for t in frames]))          # (프레임, K, 4)
    S0 = knife_mm(state[frames])                                   # 지금 칼 자리(가만히 있기 기준선)
    ref = names.index("sim")
    low = G[:, 0, 2] < a.low_mm                                    # 칼이 오이 안·근처까지 내려간 프레임(정답 기준)
    fi = {int(t): i for i, t in enumerate(frames)}
    cut_check = {"marks_xy_mm": [[round(m["x"] * 1000, 1), round(m["y"] * 1000, 1)] for m in info["marks"]],
                 "gt_knife_xyz_at_cuts_mm": [np.round(G[fi[int(c)], 0, :3], 1).tolist() for c in a.cuts if int(c) in fi],
                 "low_frames": int(low.sum()), "gt_z_min_mm": round(float(G[:, 0, 2].min()), 2)}

    def dist(x, y):
        return np.linalg.norm(x[..., :3] - y[..., :3], axis=-1)

    rows = {}
    for ci, n in enumerate(names):
        dp = P[ci] - P[ref]                                       # 같은 씨드끼리
        rows[n] = {
            "img_diff": img_diff.get(n),
            "joint_rad": float(np.abs(A[ci, :, :, :K, :7] - A[ref, :, :, :K, :7]).mean()),
            "knife_mm": float(dist(P[ci], P[ref]).mean()),
            "knife_mm_median": float(np.median(dist(P[ci], P[ref]).mean(-1))),
            "flip_frac": float((dist(P[ci], P[ref]).mean(-1) > a.flip_mm).mean()),
            "axis_mm_low": float(np.abs(dp[:, low, :, :3] @ axis).mean()),
            "z_mm_low": float(np.abs(dp[:, low, :, 2]).mean()),
            "err_gt_mm": float(dist(P[ci], G[None]).mean()),
            "err_gt_axis_low": float(np.abs((P[ci][:, low, :, :3] - G[None, low, :, :3]) @ axis).mean()),
        }
    dn = dist(P[ref, 0], P[ref, 1]).mean(-1)
    noise = {"knife_mm": float(dn.mean()), "knife_mm_median": float(np.median(dn)), "flip_frac": float((dn > a.flip_mm).mean()),
             "joint_rad": float(np.abs(A[ref, 0, :, :K, :7] - A[ref, 1, :, :K, :7]).mean()),
             "axis_mm_low": float(np.abs((P[ref, 0, low] - P[ref, 1, low])[..., :3] @ axis).mean()),
             "z_mm_low": float(np.abs(P[ref, 0, low, :, 2] - P[ref, 1, low, :, 2]).mean())}
    stay = {"err_gt_mm": float(dist(S0[:, None], G).mean()),
            "err_gt_axis_low": float(np.abs((S0[low, None, :3] - G[low, :, :3]) @ axis).mean())}
    res = {"episode": info["episode"], "task": info["task"], "ckpt": str(z["ckpt"]), "k": K, "frames": len(frames),
           "seeds": z["seeds"].tolist(), "low_mm": a.low_mm, "cut_check": cut_check, "noise_floor": noise, "stay_still": stay, "conds": rows}
    (out / "metrics.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))

    f2 = lambda v: "—" if v is None else f"{v:.2f}"
    ck = Path(str(z["ckpt"]))
    ck_name = f"{ck.parts[-4]} {(ROOT / ck).resolve().parent.name if not ck.is_absolute() else ck.resolve().parent.name}"
    lines = [f"# 정책 민감도: ep{info['episode']:03d} \"{info['task']}\", 체크포인트 `{ck_name}`",
             "",
             f"앞 {K}개 동작(0.4초)을 칼 위치로 바꿔 비교. 프레임 {len(frames)}개 × 씨드 {len(z['seeds'])}개, 같은 씨드끼리 같은 잡음.",
             f"'칼질 순간' = 정답 칼 높이 {a.low_mm:.0f}mm 아래 프레임 {int(low.sum())}개(오이 지름 45mm).",
             "",
             f"'크게 바뀐 프레임' = 앞 {K}개 동작의 칼 위치가 평균 {a.flip_mm:.0f}mm 넘게 달라진 프레임 비율(칼을 더 내릴지·들지 같은 결정이 갈린 순간).",
             "",
             "| front 화면 | 화면 차이(0~255) | 칼 위치 변화 평균(mm) | 중앙값(mm) | 크게 바뀐 프레임 | 칼질 순간 두께 방향(mm) | 칼질 순간 높이(mm) | 관절(rad) | 정답과 거리(mm) | 칼질 순간 두께 방향 정답과(mm) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    lines.append(f"| (잡음만 바꿈, 같은 시뮬 화면) | 0 | {noise['knife_mm']:.2f} | {noise['knife_mm_median']:.2f} | {noise['flip_frac']:.0%} | "
                 f"{noise['axis_mm_low']:.2f} | {noise['z_mm_low']:.2f} | {noise['joint_rad']:.4f} | — | — |")
    for n, r in rows.items():
        lines.append(f"| {label(n)} | {f2(r['img_diff'])} | {r['knife_mm']:.2f} | {r['knife_mm_median']:.2f} | {r['flip_frac']:.0%} | "
                     f"{r['axis_mm_low']:.2f} | {r['z_mm_low']:.2f} | {r['joint_rad']:.4f} | {r['err_gt_mm']:.2f} | {r['err_gt_axis_low']:.2f} |")
    lines.append(f"| (가만히 있기 = 지금 칼 자리 그대로) | — | — | — | — | — | — | — | {stay['err_gt_mm']:.2f} | {stay['err_gt_axis_low']:.2f} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["NanumGothic", "Noto Sans CJK KR", "DejaVu Sans"]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(frames, dist(P[ref, 0], P[ref, 1]).mean(-1), color="0.6", lw=1.2, label="잡음만 바꿈")
    looks = [i for i, n in enumerate(names) if n.startswith("look") and n != "look0"]
    if looks:
        ax.plot(frames, np.mean([dist(P[i], P[ref]).mean((0, 2)) for i in looks], 0), color="tab:green", lw=1.2, label="14번 무작위 겉모습(평균)")
    for n, c in (("jitter", "tab:olive"), ("other", "tab:purple"), ("gray", "k")):
        if n in names:
            ax.plot(frames, dist(P[names.index(n)], P[ref]).mean((0, 2)), color=c, lw=1, ls="--", label=label(n))
    for i, n in enumerate(names):
        if n.startswith("cosmos_"):
            ax.plot(frames, dist(P[i], P[ref]).mean((0, 2)), lw=1.8, label=label(n))
    for c in a.cuts:
        ax.axvline(c, color="r", lw=0.8, ls=":")
    ax.set_xlabel("프레임(25fps), 빨간 점선 = 칼질 순간")
    ax.set_ylabel("기준(시뮬 화면) 대비 칼 위치 변화(mm)")
    ax.legend(fontsize=8, ncol=3)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "sensitivity.png", dpi=120)
    print(f"→ {out}/summary.md, metrics.json, sensitivity.png")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--ckpt", default="outputs/smolvla_cucumber_v2/checkpoints/last/pretrained_model")
    r.add_argument("--npz", default="data/sim_demos/elrobot_cucumber_v2/ep011.npz")
    r.add_argument("--builtins", default="train_av1,jitter,other,gray", help="넣을 기본 비교 조건(쉼표). 비우면 sim + --fronts 만(같은 잡음이라 따로 돌려도 숫자가 이어진다)")
    r.add_argument("--train_root", default="data/lerobot/elrobot_cucumber_v2")
    r.add_argument("--train_repo", default="local/elrobot_cucumber_v2")
    r.add_argument("--fronts", nargs="*", default=[], help="이름=경로[@칸]")
    r.add_argument("--other", default="data/sim_demos/elrobot_cucumber_v2/ep013.npz")
    r.add_argument("--rename", default=RENAME)
    r.add_argument("--seeds", default="0,1")
    r.add_argument("--k", type=int, default=10)
    r.add_argument("--stride", type=int, default=1)
    p = sub.add_parser("report")
    p.add_argument("--out", required=True)
    p.add_argument("--low_mm", type=float, default=30.0)
    p.add_argument("--flip_mm", type=float, default=10.0)
    p.add_argument("--cuts", type=float, nargs="*", default=[44, 76, 117])
    a = ap.parse_args()
    cmd_run(a) if a.cmd == "run" else cmd_report(a)


if __name__ == "__main__":
    main()
