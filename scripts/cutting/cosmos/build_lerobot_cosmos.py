"""Cosmos front 영상 → LeRobot 데이터셋(10-15, 로컬 lerobot 환경). npz_to_lerobot.py(2판 데이터셋을 만든 스크립트)와 같은 모양:
front·wrist 240×320(AV1 영상), 관절 8(observation.state), 다음 프레임 관절 8(action), 지시문(task).
front 만 Cosmos 판으로 바꾸고 wrist·관절·동작·지시문은 시뮬 시연(data/sim_demos/elrobot_cucumber_v2/epNNN.npz) 그대로 짝짓는다.

- --mode mix(권장): 시연마다 시뮬판 + Cosmos 판(K 개). 시뮬 닫힌 고리 평가는 여전히 시뮬 화면이라 시뮬판도 계속 배우게 한다.
  --mode cosmos: Cosmos 판만(시뮬판 없이 — 비교 시험용).
- --split train(학습용 108) / held(시험용 12, check_policy 열린 고리 채점용 '실사 같은 시험 화면'). 나눔은 2판 LeRobot 의 source_episodes.json.
  10-24 손 없음 판은 --subset data/cosmos_nh/subset.json(학습 72·시험 12) + --src data/sim_demos/elrobot_cucumber_v2nh(front 가 손 없는 화면).
- 화면 바꾸기: 생성 영상(Cosmos 3 = 736×544 가운데 자른 판, 2.5 = 960×720) → cosmos_dataset.to_sim 으로 960×720 시뮬 좌표 →
  LANCZOS 로 320×240(시뮬 화면을 만든 방식 = mesh_render 960×720 → Image.resize LANCZOS). 앞 N 프레임만(Cosmos 3 는 4k+1 로 늘려 냄).
- 넣는 작업: 배정표(looks.assign_table, 마지막 full 실행의 겉모습·K — config.json runs)에 있는 (시연, 겉모습)만. 시험 묶음에서 ep011 에
  더 만든 겉모습 5개처럼 배정 밖의 결과는 빼고 알린다(--extra 면 넣음 — 넣으면 ep011 만 여러 벌이 된다).
- --look_set extra(10-24): 배정표 대신 '학습에 없는 겉모습'(마지막 full 실행의 held_extra, 기본 brick) 결과만 넣는다 —
  `--split held --mode cosmos --look_set extra` = 처음 보는 주방 시험 화면(..._held_cosmos_new).
- 점검 결과(<gen>/qc/qc.json, qc_dataset.py)가 있으면 fail 은 뺀다(--exclude). 없으면 알리고 다 넣는다.
- 짝 확인: 시연마다 시뮬 front(320×240) 윤곽 가운데 Cosmos front 윤곽이 1화소 안에 있는 비율(align_r1)을 적는다. 10-15 ep011 실측:
  제대로 된 짝 0.82~0.85(Nano 윤곽만 0.851·조건 4개 0.815·2.5 480p 0.845), 3화소 옮김 0.52~0.56, 10화소 0.33~0.38,
  다른 시연 영상 0.27~0.30, 5프레임 밀림 0.62~0.69, 깨진 256 판 0.75(깨짐은 qc_dataset 이 잡는다).
  → --min_align(기본 0.6) 미만인 영상은 뺀다. 전체 중앙값이 0.75 미만이면 프레임 밀림 같은 공통 문제를 의심하라고 알린다.

  ~/miniconda3/envs/lerobot/bin/python scripts/cutting/cosmos/build_lerobot_cosmos.py --gen data/cosmos_dataset/v2_nano_edge480_s35 \
      --split train --mode mix --root data/lerobot/elrobot_cucumber_v2_cosmos_mix
결과(--root): LeRobot 데이터셋 + source_episodes.json(npz_to_lerobot 과 같은 형식) + cosmos_episodes.json(데이터셋 에피소드 번호 →
원래 시연·겉모습·씨앗·시뮬/Cosmos·align_r1)
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cosmos_dataset as DS  # noqa: E402

SPLITS = {"train": ROOT / "data/lerobot/elrobot_cucumber_v2/source_episodes.json",
          "held": ROOT / "data/lerobot/elrobot_cucumber_v2_held/source_episodes.json"}
JOINTS = [f"rev_motor_0{i}" for i in range(1, 8)] + ["gripper"]
H, W = 240, 320


def cosmos_front(video, n, sim_wh=(960, 720)):
    """생성 영상 → 정책 화면 320×240 프레임 n 장(uint8 RGB)."""
    frames, total = DS.read_frames(video, 1, n)
    if len(frames) < n:
        raise ValueError(f"{video}: 프레임 {len(frames)} < {n}")
    return np.stack([np.asarray(Image.fromarray(DS.to_sim(f, sim_wh)).resize((W, H), Image.LANCZOS)) for f in frames])


def edges(rgb):
    return cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (3, 3), 0), 50, 150) > 0


def align_r1(sim, gen, every=3):
    """시뮬 front 윤곽 화소 가운데 생성 front 윤곽이 1화소(320 폭) 안에 있는 비율."""
    hit = tot = 0
    for s, g in zip(sim[::every], gen[::every]):
        e = edges(s)
        d = cv2.distanceTransform((~edges(g)).astype(np.uint8), cv2.DIST_L2, 3)
        tot, hit = tot + int(e.sum()), hit + int((d[e] <= 1).sum())
    return round(hit / max(tot, 1), 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True, help="Colab 세트 폴더(videos/, jobs/)")
    ap.add_argument("--src", default=str(ROOT / "data/sim_demos/elrobot_cucumber_v2"))
    ap.add_argument("--split", choices=list(SPLITS), default="train")
    ap.add_argument("--mode", choices=("mix", "cosmos"), default="mix")
    ap.add_argument("--root", required=True)
    ap.add_argument("--repo_id", default=None)
    ap.add_argument("--looks", default="", help="배정표의 겉모습 목록(쉼표, 순서 중요). 비우면 config.json 의 마지막 full 실행 값")
    ap.add_argument("--k", type=int, default=0, help="배정표의 K. 0 이면 config.json 의 마지막 full 실행 값")
    ap.add_argument("--look_set", choices=("assigned", "extra"), default="assigned",
                    help="assigned = 배정표의 겉모습(기본), extra = 학습에 없는 겉모습(held_extra)만")
    ap.add_argument("--held_extra", default="", help="학습에 없는 겉모습 목록(쉼표). 비우면 config.json 의 마지막 full 실행 값")
    ap.add_argument("--extra", action="store_true", help="배정 밖의 결과(시험 묶음의 ep011 다른 겉모습 등)도 넣기")
    ap.add_argument("--subset", default="", help="나눔을 이 json 의 train/held 목록으로(10-24 손 없음 판: data/cosmos_nh/subset.json). 비우면 2판 나눔")
    ap.add_argument("--exclude", default="fail", help="qc.json 판정 가운데 뺄 것(쉼표). 'none' 이면 안 뺌")
    ap.add_argument("--min_align", type=float, default=0.6)
    ap.add_argument("--eps", default="", help="이 시연만(시험용, 쉼표)")
    ap.add_argument("--fps", type=int, default=25)
    args = ap.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    gen, src, root = Path(args.gen), Path(args.src), Path(args.root)
    split_eps = json.loads(Path(args.subset).read_text())[args.split] if args.subset else json.loads(SPLITS[args.split].read_text())["episodes"]
    eps = list(split_eps)
    if args.eps:
        eps = [e for e in eps if e in {int(x) for x in args.eps.split(",")}]
    recs = [r for r in DS.load_records(gen).values() if r["status"] == "success" and (gen / "videos" / f"{r['name']}.mp4").exists()]
    runs = json.loads((gen / "config.json").read_text()).get("runs", [])
    last = next((r for r in reversed(runs) if r.get("stage") == "full"), runs[-1] if runs else {})
    looks = args.looks.split(",") if args.looks else last.get("looks", DS.LK.TRAIN_LOOKS)
    k = args.k or last.get("k", 1)
    table = DS.LK.assign_table(looks, split_eps, k)        # Colab make_jobs 와 같은 목록(나눔 전체) → 같은 배정표
    held_extra = args.held_extra.split(",") if args.held_extra else last.get("held_extra", DS.LK.HELD_EXTRA)
    if args.look_set == "extra":
        recs = [r for r in recs if r["ep"] in table and r["look"] in held_extra]
        print(f"학습에 없는 겉모습 {held_extra} 결과만: {len(recs)}개")
    elif not args.extra:
        out_of = [r["name"] for r in recs if r["ep"] in table and r["look"] not in table[r["ep"]]]
        recs = [r for r in recs if r["ep"] in table and r["look"] in table[r["ep"]]]
        if out_of:
            print(f"배정 밖이라 뺌({len(out_of)}개, 겉모습 {looks} K={k}): {out_of[:10]}{' …' if len(out_of) > 10 else ''} — 넣으려면 --extra")
    qc_f = gen / "qc" / "qc.json"
    qc = json.loads(qc_f.read_text()) if qc_f.exists() else {}
    drop = set() if args.exclude == "none" else set(args.exclude.split(","))
    if not qc:
        print(f"⚠️ {qc_f} 가 없습니다 — 자세한 점검(qc_dataset.py) 없이 다 넣습니다")
    by_ep = {}
    for r in sorted(recs, key=lambda r: r["name"]):
        if qc.get(r["name"], {}).get("label") in drop:
            print(f"뺌(점검 {qc[r['name']]['label']}): {r['name']} {qc[r['name']].get('why', '')}")
            continue
        by_ep.setdefault(r["ep"], []).append(r)
    feats = {
        "observation.images.front": {"dtype": "video", "shape": (H, W, 3), "names": ["height", "width", "channels"]},
        "observation.images.wrist": {"dtype": "video", "shape": (H, W, 3), "names": ["height", "width", "channels"]},
        "observation.state": {"dtype": "float32", "shape": (8,), "names": JOINTS},
        "action": {"dtype": "float32", "shape": (8,), "names": JOINTS},
    }
    if root.exists():
        shutil.rmtree(root)
    ds = LeRobotDataset.create(repo_id=args.repo_id or f"local/{root.name}", fps=args.fps, features=feats, root=root,
                               robot_type="elrobot_follower", use_videos=True)
    rows, used, missing = [], [], []

    def add(d, front, task):
        for t in range(len(d["state"])):
            ds.add_frame({"observation.images.front": front[t], "observation.images.wrist": d["wrist"][t],
                          "observation.state": d["state"][t], "action": d["action"][t], "task": task})
        ds.save_episode()

    for ep in eps:
        d = np.load(src / f"ep{ep:03d}.npz")
        info = json.loads(str(d["info"]))
        n = len(d["state"])
        if args.mode == "mix":
            add(d, d["front"], info["task"])
            rows.append({"index": len(rows), "src_ep": ep, "kind": "sim"})
        gens = by_ep.get(ep, [])
        if not gens:
            missing.append(ep)
        for r in gens:
            front = cosmos_front(gen / "videos" / f"{r['name']}.mp4", n)
            al = align_r1(d["front"], front)
            if al < args.min_align:
                print(f"⚠️ {r['name']}: 짝 확인 align_r1 {al} < {args.min_align} → 뺌(엉뚱한 영상·프레임 밀림 의심)")
                continue
            add(d, front, info["task"])
            rows.append({"index": len(rows), "src_ep": ep, "kind": "cosmos", "name": r["name"], "look": r["look"], "seed": r["seed"],
                          "cfg": r["cfg"], "align_r1": al, "qc": qc.get(r["name"], {}).get("label")})
        used.append(ep)
        print(f"ep{ep:03d}: {info['task']} ({n}프레임) 시뮬 {'1' if args.mode == 'mix' else '0'} + Cosmos "
              f"{[(x['look'], x['align_r1']) for x in rows if x['src_ep'] == ep and x['kind'] == 'cosmos']}", flush=True)
    ds.finalize()
    (root / "source_episodes.json").write_text(json.dumps({"src": str(src), "episodes": used, "excluded": [],
                                                           "cosmos_gen": str(gen), "mode": args.mode, "split": args.split}))
    (root / "cosmos_episodes.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    nc = sum(x["kind"] == "cosmos" for x in rows)
    als = [x["align_r1"] for x in rows if x["kind"] == "cosmos"]
    if als and float(np.median(als)) < 0.75:
        print(f"⚠️ 짝 확인 중앙값 {np.median(als):.3f} < 0.75 — 프레임 밀림·좌표 되돌리기 같은 공통 문제를 의심(10-15 정상 0.82~0.85)")
    print(f"저장: {root} (에피소드 {ds.meta.total_episodes} = 시뮬 {len(rows) - nc} + Cosmos {nc}, 프레임 {ds.meta.total_frames})"
          + (f"\n⚠️ Cosmos 판이 없는 시연 {len(missing)}개: {missing[:20]}" if missing else ""))


if __name__ == "__main__":
    main()
